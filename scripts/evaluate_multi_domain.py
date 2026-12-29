#!/usr/bin/env python3
"""Evaluate the multi-domain workspace RAG pipeline against Milestone 5 cases.

Supports either:
- In-process isolated workspace (default): uses a TemporaryDirectory with
  Settings(retrieval_mode="demo", llm_provider="none", ...) and FastAPI TestClient.
- Live server mode (--base-url): runs against an already-running local backend.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS_DIR = REPO_ROOT / "data" / "evaluation" / "multi_domain" / "files"
DEFAULT_QUESTIONS_PATH = REPO_ROOT / "data" / "evaluation" / "multi_domain" / "questions.jsonl"
DEFAULT_DEMO_DATA_DIR = REPO_ROOT / "data" / "public"

_INLINE_CITE_RE = re.compile(r"\[(\d+)\]")
_RAW_INTERNAL_ID_RE = re.compile(r"\[(?:doc|tbl|calc)-\d+\]")
_DISCREPANCY_RE = re.compile(
    r"\b(?:disagree|discrepancy|conflict(?:s|ing)?|contradict(?:s|ion|ory)?|"
    r"whereas|differs?|inconsistent|override(?:s)?)\b",
    re.IGNORECASE,
)
_ABSTENTION_RE = re.compile(
    r"\b(?:could not find|cannot answer|can't answer|no (?:relevant |supporting )?evidence"
    r"|insufficient evidence|not (?:available|found|enough evidence))\b",
    re.IGNORECASE,
)


@dataclass
class CaseResult:
    id: str
    category: str
    question: str
    document_scope: list[str] | None
    answerable: bool
    expects_contradiction: bool
    passed: bool
    answer: str
    citation_count: int
    cited_files: list[str]
    tool_names: list[str]
    sources_cited_ok: bool
    source_issues: list[str] = field(default_factory=list)
    facts_matched: int = 0
    facts_total: int = 0
    missing_facts: list[str] = field(default_factory=list)
    citation_support_ok: bool = True
    citation_issues: list[str] = field(default_factory=list)
    contradiction_ok: bool = True
    contradiction_issues: list[str] = field(default_factory=list)
    abstention_ok: bool = True
    abstention_issue: str | None = None
    forbidden_hits: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


def _parse_sse_events(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    event_name = "message"
    data_lines: list[str] = []
    for raw_line in body.splitlines():
        line = raw_line.rstrip("\r")
        if not line:
            if data_lines:
                payload = json.loads("\n".join(data_lines))
                events.append((event_name, payload))
            event_name = "message"
            data_lines = []
            continue
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].lstrip())
    if data_lines:
        events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def _upload_and_wait(
    client: TestClient | httpx.Client,
    workspace_id: str,
    corpus_dir: Path,
    timeout_s: float = 60.0,
) -> dict[str, str]:
    files = sorted(p for p in corpus_dir.iterdir() if p.is_file())
    if not files:
        raise RuntimeError(f"No corpus files found in {corpus_dir}")

    filename_to_id: dict[str, str] = {}
    for path in files:
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        with path.open("rb") as fh:
            resp = client.post(
                f"/api/workspaces/{workspace_id}/documents",
                files={"file": (path.name, fh, media_type)},
            )
        if resp.status_code not in {200, 202}:
            raise RuntimeError(
                f"Upload failed for {path.name}: HTTP {resp.status_code} {resp.text}"
            )
        doc = resp.json()["document"]
        filename_to_id[path.name] = doc["id"]

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(f"/api/workspaces/{workspace_id}/documents")
        resp.raise_for_status()
        docs = {d["id"]: d for d in resp.json()["documents"]}
        statuses = {
            fname: docs.get(doc_id, {}).get("status") for fname, doc_id in filename_to_id.items()
        }
        failed = [
            f"{fname}: {docs.get(filename_to_id[fname], {}).get('error_message')}"
            for fname, status in statuses.items()
            if status == "failed"
        ]
        if failed:
            raise RuntimeError(f"Indexing failed for documents: {'; '.join(failed)}")
        if all(status == "ready" for status in statuses.values()):
            return filename_to_id
        time.sleep(0.1)

    raise TimeoutError(
        f"Timed out waiting for documents to become ready in workspace {workspace_id}"
    )


def _section_matches(expected_section: str, citation: dict[str, Any]) -> bool:
    cite_section = str(citation.get("section") or "").lower()
    cite_location = str(citation.get("location") or "").lower()
    cite_text = f"{cite_section} {cite_location}"
    parts = [p.strip().lower() for p in re.split(r"\s*/\s*|\s*>\s*", expected_section) if p.strip()]
    if not parts:
        return True
    if expected_section.lower() in cite_text:
        return True
    # Allow leaf section match (e.g. "Equipment Stipend" inside "Remote Work > Equipment Stipend")
    # or any slash-separated option (e.g. "Badge Pickup / Buddy Pairing").
    if " / " in expected_section:
        return any(p in cite_text for p in parts)
    leaf = parts[-1]
    return leaf in cite_text


def _check_expected_sources(
    expected_sources: list[dict[str, Any]],
    citations: list[dict[str, Any]],
) -> tuple[bool, list[str]]:
    if not expected_sources:
        return True, []
    details: list[str] = []
    all_ok = True
    for exp in expected_sources:
        exp_file = exp["filename"]
        file_cites = [c for c in citations if c.get("filename") == exp_file]
        if not file_cites:
            all_ok = False
            details.append(f"missing source {exp_file}")
            continue
        matched_any = False
        mismatch_reasons: list[str] = []
        for cite in file_cites:
            ok = True
            reasons: list[str] = []
            if "page" in exp and exp["page"] is not None:
                if cite.get("page") != exp["page"]:
                    ok = False
                    reasons.append(f"page={cite.get('page')} != {exp['page']}")
            if "section" in exp and exp["section"]:
                if not _section_matches(exp["section"], cite):
                    ok = False
                    reasons.append(
                        f"section={cite.get('section') or cite.get('location')!r} != {exp['section']!r}"
                    )
            if "row_start" in exp and exp["row_start"] is not None:
                rs = cite.get("row_start")
                re_ = cite.get("row_end")
                target = int(exp["row_start"])
                # CSV data rows are numbered starting at 2 (header=1). Accept if target
                # falls within [row_start, row_end] directly or as 1-indexed data row (target+1).
                if rs is None:
                    ok = False
                    reasons.append(f"row_start missing (expected {target})")
                else:
                    end_val = int(re_) if re_ is not None else int(rs)
                    in_direct = int(rs) <= target <= end_val
                    in_data_idx = int(rs) <= (target + 1) <= end_val
                    if not (in_direct or in_data_idx):
                        ok = False
                        reasons.append(f"rows={rs}-{end_val} do not cover row {target}")
            if ok:
                matched_any = True
                break
            mismatch_reasons.extend(reasons)
        if not matched_any:
            all_ok = False
            unique_reasons = list(dict.fromkeys(mismatch_reasons))
            details.append(f"{exp_file}: {', '.join(unique_reasons)}")
    return all_ok, details


def _check_citation_support(
    answer: str,
    citations: list[dict[str, Any]],
    *,
    answerable: bool,
) -> tuple[bool, list[str]]:
    issues: list[str] = []
    if _RAW_INTERNAL_ID_RE.search(answer):
        issues.append("answer contains raw internal evidence ID")

    inline_nums = [int(n) for n in _INLINE_CITE_RE.findall(answer)]
    max_valid = len(citations)
    for num in inline_nums:
        if num < 1 or num > max_valid:
            issues.append(f"dangling inline citation [{num}] (only {max_valid} citation(s))")

    for idx, cite in enumerate(citations, start=1):
        if not cite.get("filename"):
            issues.append(f"citation [{idx}] missing filename")
        if not (
            cite.get("location")
            or cite.get("page") is not None
            or cite.get("section")
            or cite.get("row_start") is not None
        ):
            issues.append(f"citation [{idx}] missing source location")
        if not str(cite.get("excerpt") or "").strip():
            issues.append(f"citation [{idx}] missing excerpt")

    if answerable and not citations:
        issues.append("answerable question returned zero citations")
    elif answerable and citations and not inline_nums:
        issues.append("answerable question returned citations without inline [N] markers")

    return len(issues) == 0, issues


def _evaluate_case(
    client: TestClient | httpx.Client,
    workspace_id: str,
    filename_to_id: dict[str, str],
    case: dict[str, Any],
) -> CaseResult:
    doc_scope = case.get("document_scope")
    document_ids: list[str] | None = None
    if doc_scope is not None:
        document_ids = [filename_to_id[fname] for fname in doc_scope]

    payload: dict[str, Any] = {
        "question": case["question"],
        "workspace_id": workspace_id,
    }
    if document_ids is not None:
        payload["document_ids"] = document_ids

    t0 = time.perf_counter()
    resp = client.post("/api/chat", json=payload)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    if resp.status_code != 200:
        raise RuntimeError(f"Chat failed for {case['id']}: HTTP {resp.status_code} {resp.text}")

    events = _parse_sse_events(resp.text)
    answer_payload: dict[str, Any] | None = None
    error_payload: dict[str, Any] | None = None
    for event_name, data in events:
        if event_name == "answer":
            answer_payload = data
        elif event_name == "error":
            error_payload = data
    if answer_payload is None:
        raise RuntimeError(f"No answer SSE event for {case['id']} (error={error_payload!r})")

    answer = str(answer_payload.get("answer") or "")
    citations = list(answer_payload.get("citations") or [])
    tools = list(answer_payload.get("tools") or [])
    cited_files = list(
        dict.fromkeys(str(c.get("filename")) for c in citations if c.get("filename"))
    )
    tool_names = [str(t.get("name") or "") for t in tools]

    answerable = bool(case.get("answerable", True))
    expects_contradiction = bool(case.get("expects_contradiction", False))
    expected_sources = list(case.get("expected_sources") or [])
    facts = list(case.get("facts") or [])
    forbidden = list(case.get("forbidden_patterns") or [])

    sources_cited_ok, source_issues = _check_expected_sources(expected_sources, citations)

    missing_facts: list[str] = []
    for fact in facts:
        if not re.search(fact["pattern"], answer, re.IGNORECASE):
            missing_facts.append(fact["description"])
    facts_matched = len(facts) - len(missing_facts)

    citation_support_ok, citation_issues = _check_citation_support(
        answer, citations, answerable=answerable
    )

    contradiction_ok = True
    contradiction_issues: list[str] = []
    if expects_contradiction:
        expected_files = list(dict.fromkeys(s["filename"] for s in expected_sources))
        for ef in expected_files:
            if ef not in cited_files:
                contradiction_ok = False
                contradiction_issues.append(f"conflicting file not cited: {ef}")
        if not _DISCREPANCY_RE.search(answer):
            contradiction_ok = False
            contradiction_issues.append("answer does not note discrepancy/conflict")

    abstention_ok = True
    abstention_issue: str | None = None
    if not answerable and citations:
        abstention_ok = False
        abstention_issue = (
            f"unanswerable/isolated case returned {len(citations)} citation(s): {cited_files}"
        )
    elif not answerable and not _ABSTENTION_RE.search(answer):
        abstention_ok = False
        abstention_issue = "answer did not acknowledge missing evidence"

    forbidden_hits = [pat for pat in forbidden if re.search(pat, answer, re.IGNORECASE)]

    passed = (
        sources_cited_ok
        and facts_matched == len(facts)
        and citation_support_ok
        and contradiction_ok
        and abstention_ok
        and not forbidden_hits
    )

    return CaseResult(
        id=case["id"],
        category=case["category"],
        question=case["question"],
        document_scope=doc_scope,
        answerable=answerable,
        expects_contradiction=expects_contradiction,
        passed=passed,
        answer=answer,
        citation_count=len(citations),
        cited_files=cited_files,
        tool_names=tool_names,
        sources_cited_ok=sources_cited_ok,
        source_issues=source_issues,
        facts_matched=facts_matched,
        facts_total=len(facts),
        missing_facts=missing_facts,
        citation_support_ok=citation_support_ok,
        citation_issues=citation_issues,
        contradiction_ok=contradiction_ok,
        contradiction_issues=contradiction_issues,
        abstention_ok=abstention_ok,
        abstention_issue=abstention_issue,
        forbidden_hits=forbidden_hits,
        latency_ms=latency_ms,
    )


def _format_markdown_summary(results: list[CaseResult]) -> str:
    by_cat: dict[str, list[CaseResult]] = defaultdict(list)
    for r in results:
        by_cat[r.category].append(r)

    headers = [
        "Category",
        "Cases",
        "Pass",
        "Sources cited",
        "Fact Cov",
        "Cite OK",
        "Contra OK",
        "Abstain OK",
        "Forbidden",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(headers) - 1)) + " |",
    ]

    def _row(label: str, group: list[CaseResult]) -> str:
        n = len(group)
        passed = sum(1 for r in group if r.passed)
        src_cases = [r for r in group if r.answerable]
        src_ok = sum(1 for r in src_cases if r.sources_cited_ok)
        src_str = f"{src_ok}/{len(src_cases)}" if src_cases else "n/a"
        f_matched = sum(r.facts_matched for r in group)
        f_total = sum(r.facts_total for r in group)
        fact_str = f"{f_matched}/{f_total}" if f_total else "n/a"
        cite_ok = sum(1 for r in group if r.citation_support_ok)
        contra_cases = [r for r in group if r.expects_contradiction]
        contra_ok = sum(1 for r in contra_cases if r.contradiction_ok)
        contra_str = f"{contra_ok}/{len(contra_cases)}" if contra_cases else "n/a"
        abs_cases = [r for r in group if not r.answerable]
        abs_ok = sum(1 for r in abs_cases if r.abstention_ok)
        abs_str = f"{abs_ok}/{len(abs_cases)}" if abs_cases else "n/a"
        forb = sum(1 for r in group if r.forbidden_hits)
        return (
            f"| {label} | {n} | {passed}/{n} | {src_str} | {fact_str} | "
            f"{cite_ok}/{n} | {contra_str} | {abs_str} | {forb} |"
        )

    for cat in sorted(by_cat):
        lines.append(_row(cat, by_cat[cat]))
    lines.append(_row("**TOTAL**", results))
    return "\n".join(lines)


def _run_suite(
    client: TestClient | httpx.Client,
    *,
    corpus_dir: Path,
    questions_path: Path,
    workspace_id: str | None = None,
) -> dict[str, Any]:
    if workspace_id is None:
        ws_resp = client.post("/api/workspaces", json={"name": "Multi-Domain Eval"})
        if ws_resp.status_code != 201:
            raise RuntimeError(
                f"Workspace creation failed: HTTP {ws_resp.status_code} {ws_resp.text}"
            )
        workspace_id = ws_resp.json()["workspace"]["id"]
        filename_to_id = _upload_and_wait(client, workspace_id, corpus_dir)
    else:
        response = client.get(f"/api/workspaces/{workspace_id}/documents")
        response.raise_for_status()
        docs = response.json()["documents"]
        filename_to_id = {doc["filename"]: doc["id"] for doc in docs if doc["status"] == "ready"}
        expected_files = {path.name for path in corpus_dir.iterdir() if path.is_file()}
        if set(filename_to_id) != expected_files or len(docs) != len(expected_files):
            raise RuntimeError(f"Ready documents in {workspace_id} differ from {corpus_dir}")
    cases = [
        json.loads(line)
        for line in questions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    results = [_evaluate_case(client, workspace_id, filename_to_id, case) for case in cases]

    total = len(results)
    passed = sum(1 for r in results if r.passed)
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]
    contra = [r for r in results if r.expects_contradiction]
    total_facts = sum(r.facts_total for r in results)
    matched_facts = sum(r.facts_matched for r in results)

    summary = {
        "total_cases": total,
        "passed_cases": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "source_citation_accuracy": (
            round(sum(1 for r in answerable if r.sources_cited_ok) / len(answerable), 4)
            if answerable
            else 1.0
        ),
        "fact_coverage": round(matched_facts / total_facts, 4) if total_facts else 1.0,
        "facts_matched": matched_facts,
        "facts_total": total_facts,
        "citation_support_rate": (
            round(sum(1 for r in results if r.citation_support_ok) / total, 4) if total else 1.0
        ),
        "contradiction_detection_rate": (
            round(sum(1 for r in contra if r.contradiction_ok) / len(contra), 4) if contra else 1.0
        ),
        "false_answer_count": sum(1 for r in unanswerable if not r.abstention_ok),
        "unanswerable_total": len(unanswerable),
        "forbidden_violations": sum(1 for r in results if r.forbidden_hits),
        "workspace_id": workspace_id,
        "uploaded_files": filename_to_id,
    }
    return {
        "summary": summary,
        "results": [asdict(r) for r in results],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Milestone 5 multi-domain RAG evaluation.")
    parser.add_argument(
        "--base-url",
        default=None,
        help="Optional live backend base URL (e.g. http://127.0.0.1:8000). "
        "If omitted, uses an isolated in-process TestClient.",
    )
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument(
        "--workspace-id", help="Evaluate an existing workspace containing exactly the corpus files."
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()
    if not args.base_url and args.workspace_id not in (None, "sample"):
        parser.error("--workspace-id requires --base-url except for the bundled sample")

    if args.base_url:
        with httpx.Client(base_url=args.base_url.rstrip("/"), timeout=60.0) as client:
            report = _run_suite(
                client,
                corpus_dir=args.corpus_dir,
                questions_path=args.questions,
                workspace_id=args.workspace_id,
            )
    else:
        from agentic_rag.api import create_app
        from agentic_rag.config import Settings

        with tempfile.TemporaryDirectory(prefix="multi_domain_eval_") as tmp:
            settings = Settings(
                _env_file=None,
                retrieval_mode="demo",
                llm_provider="none",
                storage_dir=Path(tmp),
                demo_data_dir=DEFAULT_DEMO_DATA_DIR,
                uploads_enabled=args.workspace_id is None,
                sandbox_mode=False,
            )
            app = create_app(settings=settings, provider=None)  # Explicit offline fixture.
            with TestClient(app) as client:
                report = _run_suite(
                    client,
                    corpus_dir=args.corpus_dir,
                    questions_path=args.questions,
                    workspace_id=args.workspace_id,
                )

    results = [CaseResult(**item) for item in report["results"]]
    print(_format_markdown_summary(results))
    print()

    failures = [r for r in results if not r.passed]
    if failures:
        print(f"Failures ({len(failures)}/{len(results)}):")
        for r in failures:
            reasons: list[str] = []
            if not r.sources_cited_ok:
                reasons.append(f"sources={r.source_issues}")
            if r.missing_facts:
                reasons.append(f"missing_facts={r.missing_facts}")
            if not r.citation_support_ok:
                reasons.append(f"citations={r.citation_issues}")
            if not r.contradiction_ok:
                reasons.append(f"contradiction={r.contradiction_issues}")
            if not r.abstention_ok:
                reasons.append(f"abstention={r.abstention_issue}")
            if r.forbidden_hits:
                reasons.append(f"forbidden={r.forbidden_hits}")
            print(f"- {r.id} ({r.category}): " + "; ".join(reasons))
            print(f"  tools={r.tool_names} cited={r.cited_files}")
            preview = r.answer.replace("\n", " | ")
            if len(preview) > 260:
                preview = preview[:260] + "..."
            print(f"  answer={preview}")
    else:
        print(f"All {len(results)} cases passed.")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved JSON report to {args.output}")

    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
