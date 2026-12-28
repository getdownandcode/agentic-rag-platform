#!/usr/bin/env python3
"""Evaluate /api/chat SSE answers against a JSONL benchmark dataset."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

_INLINE_CITATION_RE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]|\[((?:doc|fin|calc)-\d+)\]")
_ABSTENTION_RE = re.compile(
    r"\b(?:"
    r"cannot answer|"
    r"can't answer|"
    r"unable to answer|"
    r"cannot compute|"
    r"cannot determine|"
    r"cannot verify|"
    r"could not find (?:supporting |sufficient |relevant )?evidence|"
    r"could not verify|"
    r"not available|"
    r"not provided|"
    r"not disclosed|"
    r"not reported|"
    r"not found in|"
    r"no supporting evidence|"
    r"insufficient (?:evidence|information|data)|"
    r"is missing|"
    r"are missing|"
    r"missing from|"
    r"outside (?:the )?(?:available |indexed )?(?:scope|filings|period|years)|"
    r"abstain(?:ing)?"
    r")\b",
    re.IGNORECASE,
)


def resolve_chat_endpoint(base_url: str) -> str:
    """Resolve the POST /api/chat endpoint from a base HTTP(S) URL."""
    cleaned = base_url.strip()
    parts = urlsplit(cleaned)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError(f"--base-url must be an http:// or https:// URL: {base_url!r}")
    path = parts.path.rstrip("/")
    if not path.endswith("/api/chat"):
        path = f"{path}/api/chat"
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def _coerce_year(raw: Any) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.isdigit():
            return int(stripped)
    return None


def _coerce_page(raw: Any) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if raw > 0 else None
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.isdigit():
            value = int(stripped)
            return value if value > 0 else None
    return None


def load_dataset(path: Path) -> list[dict[str, Any]]:
    """Load and validate JSONL evaluation cases."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    cases: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            item = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"{path}:{line_no}: expected a JSON object")

        for key in ("id", "category", "question"):
            value = item.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{path}:{line_no}: {key!r} must be a non-empty string")

        company = item.get("company")
        if company is not None and not isinstance(company, str):
            raise ValueError(f"{path}:{line_no}: 'company' must be a string or null")

        year = item.get("year")
        if year is not None and (isinstance(year, bool) or not isinstance(year, int)):
            raise ValueError(f"{path}:{line_no}: 'year' must be an integer or null")

        answerable = item.get("answerable")
        if not isinstance(answerable, bool):
            raise ValueError(f"{path}:{line_no}: 'answerable' must be a boolean")

        expected_answer = item.get("expected_answer")
        if expected_answer is not None and not isinstance(expected_answer, str):
            raise ValueError(f"{path}:{line_no}: 'expected_answer' must be a string or null")

        raw_facts = item.get("facts")
        if raw_facts is None:
            raw_facts = []
        if not isinstance(raw_facts, list):
            raise ValueError(f"{path}:{line_no}: 'facts' must be a list")
        facts: list[dict[str, str]] = []
        for fact in raw_facts:
            if (
                not isinstance(fact, dict)
                or not isinstance(fact.get("description"), str)
                or not isinstance(fact.get("pattern"), str)
            ):
                raise ValueError(
                    f"{path}:{line_no}: each fact must have string 'description' and 'pattern'"
                )
            try:
                re.compile(fact["pattern"], re.IGNORECASE)
            except re.error as exc:
                raise ValueError(
                    f"{path}:{line_no}: invalid regex for fact {fact['description']!r}: {exc}"
                ) from exc
            facts.append({"description": fact["description"], "pattern": fact["pattern"]})

        raw_evidence = item.get("evidence")
        if raw_evidence is None:
            raw_evidence = []
        if not isinstance(raw_evidence, list):
            raise ValueError(f"{path}:{line_no}: 'evidence' must be a list")
        evidence: list[dict[str, Any]] = []
        for entry in raw_evidence:
            if not isinstance(entry, dict):
                raise ValueError(f"{path}:{line_no}: each evidence item must be an object")
            ev_year = entry.get("year")
            if ev_year is not None and (isinstance(ev_year, bool) or not isinstance(ev_year, int)):
                raise ValueError(f"{path}:{line_no}: evidence 'year' must be an integer or null")
            raw_pages = entry.get("pages")
            if not isinstance(raw_pages, list) or any(
                isinstance(p, bool) or not isinstance(p, int) or p <= 0 for p in raw_pages
            ):
                raise ValueError(
                    f"{path}:{line_no}: evidence 'pages' must be a list of positive integers"
                )
            evidence.append({"year": ev_year, "pages": list(raw_pages)})

        cases.append(
            {
                "id": item["id"].strip(),
                "category": item["category"].strip(),
                "question": item["question"].strip(),
                "company": company.strip() if company and company.strip() else None,
                "year": year,
                "expected_answer": expected_answer,
                "facts": facts,
                "evidence": evidence,
                "answerable": answerable,
            }
        )
    return cases


def parse_sse_events(raw_body: str) -> list[tuple[str, str]]:
    """Parse SSE frames into (event_name, data_text) tuples."""
    normalized = raw_body.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    events: list[tuple[str, str]] = []
    event_name = ""
    data_lines: list[str] = []
    has_data = False

    for line in normalized.split("\n"):
        if line == "":
            if has_data:
                events.append((event_name or "message", "\n".join(data_lines)))
            event_name = ""
            data_lines = []
            has_data = False
            continue
        if line.startswith(":"):
            continue
        field, sep, value = line.partition(":")
        if sep and value.startswith(" "):
            value = value[1:]
        if field == "event":
            event_name = value.strip()
        elif field == "data":
            data_lines.append(value)
            has_data = True

    if has_data:
        events.append((event_name or "message", "\n".join(data_lines)))
    return events


def parse_chat_sse_payload(raw_body: str) -> dict[str, Any]:
    """Extract the answer payload {answer, citations, tools} from an SSE response."""
    answer_payload: dict[str, Any] | None = None
    error_message: str | None = None

    for event_name, data in parse_sse_events(raw_body):
        kind = event_name.lower()
        if kind == "answer":
            try:
                parsed = json.loads(data)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed answer SSE JSON: {exc}") from exc
            if not isinstance(parsed, dict) or not isinstance(parsed.get("answer"), str):
                raise ValueError("SSE answer payload must be an object with string 'answer'")
            citations = parsed.get("citations", [])
            if not isinstance(citations, list) or any(
                not isinstance(entry, dict) for entry in citations
            ):
                raise ValueError("SSE answer payload 'citations' must be a list of objects")
            tools = parsed.get("tools", [])
            if not isinstance(tools, list):
                raise ValueError("SSE answer payload 'tools' must be a list")
            answer_payload = {
                "answer": parsed["answer"],
                "citations": citations,
                "tools": tools,
            }
        elif kind == "error":
            try:
                parsed_err = json.loads(data)
                if isinstance(parsed_err, dict) and isinstance(parsed_err.get("message"), str):
                    error_message = parsed_err["message"].strip() or data.strip()
                else:
                    error_message = data.strip()
            except json.JSONDecodeError:
                error_message = data.strip()

    if answer_payload is not None:
        return answer_payload
    if error_message:
        raise RuntimeError(f"SSE error event: {error_message}")
    raise ValueError("SSE stream ended without an answer event")


def post_chat(
    endpoint: str,
    payload: dict[str, Any],
    *,
    timeout: float,
) -> tuple[dict[str, Any] | None, int | None, str | None, float]:
    """Send a synchronous POST request to /api/chat and parse the SSE answer payload."""
    body = json.dumps(payload).encode("utf-8")
    request = Request(
        endpoint,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
    )
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            content_type = (response.headers.get("Content-Type") or "").lower()
            raw = response.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        try:
            err_body = exc.read(300).decode("utf-8", errors="replace").strip()
        finally:
            exc.close()
        detail = f"HTTP {exc.code}: {err_body}" if err_body else f"HTTP {exc.code}"
        return None, exc.code, detail, latency_ms
    except (URLError, TimeoutError, OSError) as exc:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return None, None, f"{type(exc).__name__}: {exc}", latency_ms

    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    if status < 200 or status >= 300:
        detail = f"HTTP {status}: {raw[:300].strip()}" if raw.strip() else f"HTTP {status}"
        return None, status, detail, latency_ms
    if "application/json" in content_type or "text/html" in content_type:
        return (
            None,
            status,
            f"Expected text/event-stream response, got {content_type}",
            latency_ms,
        )
    try:
        parsed = parse_chat_sse_payload(raw)
    except (ValueError, RuntimeError) as exc:
        return None, status, str(exc), latency_ms
    return parsed, status, None, latency_ms


def extract_inline_citation_refs(answer: str) -> list[str]:
    """Extract unique inline citation IDs preserving first-seen order."""
    refs: list[str] = []
    seen: set[str] = set()
    for match in _INLINE_CITATION_RE.finditer(answer):
        numeric_list, legacy_id = match.groups()
        candidates = (
            [part.strip() for part in re.split(r"[,;]", numeric_list) if part.strip()]
            if numeric_list is not None
            else [legacy_id]
        )
        for ref in candidates:
            if ref not in seen:
                seen.add(ref)
                refs.append(ref)
    return refs


def score_case(case: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """Score a single /api/chat answer payload against its JSONL label."""
    answer = payload["answer"]
    citations = payload["citations"]
    answerable = bool(case["answerable"])

    inline_refs = extract_inline_citation_refs(answer)
    citation_ids_ordered: list[str] = []
    for entry in citations:
        raw_id = entry.get("id")
        if raw_id is not None:
            cid = str(raw_id).strip()
            if cid:
                citation_ids_ordered.append(cid)
    citation_id_set = set(citation_ids_ordered)
    inline_ref_set = set(inline_refs)

    unknown_inline_refs = [ref for ref in inline_refs if ref not in citation_id_set]
    uncited_citation_ids = [
        cid for cid in dict.fromkeys(citation_ids_ordered) if cid not in inline_ref_set
    ]
    all_citations_referenced = len(uncited_citation_ids) == 0

    abstained = bool(answer.strip()) and len(citations) == 0 and bool(_ABSTENTION_RE.search(answer))
    false_answer = (not answerable) and (not abstained)

    fact_results: list[dict[str, Any]] = []
    if answerable:
        for fact in case.get("facts", []):
            match = re.search(fact["pattern"], answer, flags=re.IGNORECASE)
            fact_results.append(
                {
                    "description": fact["description"],
                    "pattern": fact["pattern"],
                    "matched": bool(match),
                    "match": match.group(0) if match else None,
                }
            )
    facts_total = len(fact_results)
    facts_matched = sum(1 for entry in fact_results if entry["matched"])
    fact_coverage = round(facts_matched / facts_total, 4) if facts_total else None
    all_facts_matched = (facts_matched == facts_total) if facts_total else None

    required_pairs: list[tuple[int | None, int]] = []
    seen_required: set[tuple[int | None, int]] = set()
    if answerable:
        for ev in case.get("evidence", []):
            ev_year = ev.get("year")
            for page in ev.get("pages", []):
                pair = (ev_year, page)
                if pair not in seen_required:
                    seen_required.add(pair)
                    required_pairs.append(pair)

    cited_pairs: set[tuple[int | None, int]] = set()
    cited_pages_only: set[int] = set()
    for entry in citations:
        page = _coerce_page(entry.get("page"))
        if page is None:
            continue
        cited_pages_only.add(page)
        cited_pairs.add((_coerce_year(entry.get("year")), page))

    matched_pages: list[dict[str, Any]] = []
    missing_pages: list[dict[str, Any]] = []
    for req_year, req_page in required_pairs:
        is_hit = (
            req_page in cited_pages_only
            if req_year is None
            else (req_year, req_page) in cited_pairs
        )
        record = {"year": req_year, "page": req_page}
        if is_hit:
            matched_pages.append(record)
        else:
            missing_pages.append(record)

    required_pages_total = len(required_pairs)
    required_pages_matched = len(matched_pages)
    page_coverage = (
        round(required_pages_matched / required_pages_total, 4) if required_pages_total else None
    )
    all_pages_covered = len(missing_pages) == 0 if required_pages_total else None

    if unknown_inline_refs:
        inline_citation_ok = False
    elif answerable and not abstained:
        inline_citation_ok = bool(citation_id_set) and bool(inline_refs)
    else:
        inline_citation_ok = True

    if not answerable:
        passed = abstained and not unknown_inline_refs
    else:
        passed = (
            not abstained
            and inline_citation_ok
            and (all_facts_matched is not False)
            and (all_pages_covered is not False)
        )

    return {
        "abstained": abstained,
        "false_answer": false_answer,
        "facts_matched": facts_matched,
        "facts_total": facts_total,
        "fact_coverage": fact_coverage,
        "all_facts_matched": all_facts_matched,
        "fact_results": fact_results,
        "required_pages_matched": required_pages_matched,
        "required_pages_total": required_pages_total,
        "page_coverage": page_coverage,
        "all_pages_covered": all_pages_covered,
        "matched_pages": matched_pages,
        "missing_pages": missing_pages,
        "inline_refs": inline_refs,
        "unknown_inline_refs": unknown_inline_refs,
        "uncited_citation_ids": uncited_citation_ids,
        "all_citations_referenced": all_citations_referenced,
        "inline_citation_ok": inline_citation_ok,
        "passed": passed,
    }


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(0, math.ceil((pct / 100.0) * len(ordered)) - 1)
    return round(ordered[rank], 2)


def compute_aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate evaluation counts, coverage rates, and latency summary."""
    total_cases = len(results)
    evaluated = [r for r in results if r["status"] == "ok" and r["scores"] is not None]
    transport_errors = total_cases - len(evaluated)

    answerable_cases = sum(1 for r in results if r["answerable"])
    unanswerable_cases = total_cases - answerable_cases

    ans_eval = [r for r in evaluated if r["answerable"]]
    unans_eval = [r for r in evaluated if not r["answerable"]]

    answerable_passed = sum(1 for r in ans_eval if r["scores"]["passed"])
    unanswerable_abstained = sum(1 for r in unans_eval if r["scores"]["abstained"])
    false_answers = sum(1 for r in unans_eval if r["scores"]["false_answer"])

    facts_matched = sum(r["scores"]["facts_matched"] for r in ans_eval)
    facts_total = sum(r["scores"]["facts_total"] for r in ans_eval)
    pages_matched = sum(r["scores"]["required_pages_matched"] for r in ans_eval)
    pages_total = sum(r["scores"]["required_pages_total"] for r in ans_eval)

    inline_ok = sum(1 for r in evaluated if r["scores"]["inline_citation_ok"])
    inline_errors = len(evaluated) - inline_ok
    uncited_cases = sum(1 for r in evaluated if not r["scores"]["all_citations_referenced"])

    latencies = [float(r["latency_ms"]) for r in evaluated]
    by_category: dict[str, dict[str, int]] = {}
    for entry in results:
        cat = entry["category"]
        bucket = by_category.setdefault(
            cat,
            {
                "total": 0,
                "transport_errors": 0,
                "answerable_passed": 0,
                "unanswerable_abstained": 0,
                "false_answers": 0,
            },
        )
        bucket["total"] += 1
        if entry["status"] != "ok" or entry["scores"] is None:
            bucket["transport_errors"] += 1
        elif entry["answerable"]:
            if entry["scores"]["passed"]:
                bucket["answerable_passed"] += 1
        else:
            if entry["scores"]["abstained"]:
                bucket["unanswerable_abstained"] += 1
            if entry["scores"]["false_answer"]:
                bucket["false_answers"] += 1

    return {
        "total_cases": total_cases,
        "evaluated_cases": len(evaluated),
        "transport_errors": transport_errors,
        "answerable_cases": answerable_cases,
        "answerable_evaluated": len(ans_eval),
        "answerable_passed": answerable_passed,
        "unanswerable_cases": unanswerable_cases,
        "unanswerable_evaluated": len(unans_eval),
        "unanswerable_abstained": unanswerable_abstained,
        "false_answers": false_answers,
        "facts_matched": facts_matched,
        "facts_total": facts_total,
        "fact_coverage": round(facts_matched / facts_total, 4) if facts_total else None,
        "required_pages_matched": pages_matched,
        "required_pages_total": pages_total,
        "page_coverage": round(pages_matched / pages_total, 4) if pages_total else None,
        "inline_citation_ok_cases": inline_ok,
        "inline_citation_total_cases": len(evaluated),
        "inline_citation_errors": inline_errors,
        "uncited_citation_cases": uncited_cases,
        "latency_ms": {
            "min": round(min(latencies), 2) if latencies else None,
            "max": round(max(latencies), 2) if latencies else None,
            "mean": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "p50": _percentile(latencies, 50.0),
            "p95": _percentile(latencies, 95.0),
        },
        "by_category": by_category,
    }


def evaluate_dataset(
    *,
    base_url: str,
    dataset_path: Path,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Run all JSONL cases against /api/chat and return the evaluation report."""
    endpoint = resolve_chat_endpoint(base_url)
    cases = load_dataset(dataset_path)
    results: list[dict[str, Any]] = []

    for case in cases:
        request_body: dict[str, Any] = {"question": case["question"]}
        if case["company"] is not None:
            request_body["company"] = case["company"]
        if case["year"] is not None:
            request_body["year"] = case["year"]

        payload, http_status, error, latency_ms = post_chat(
            endpoint,
            request_body,
            timeout=timeout,
        )
        if error is not None or payload is None:
            results.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "question": case["question"],
                    "company": case["company"],
                    "year": case["year"],
                    "expected_answer": case["expected_answer"],
                    "answerable": case["answerable"],
                    "status": "transport_error",
                    "error": error or "Unknown transport error",
                    "http_status": http_status,
                    "latency_ms": latency_ms,
                    "answer": None,
                    "citations": [],
                    "tools": [],
                    "scores": None,
                }
            )
            continue

        scores = score_case(case, payload)
        results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "question": case["question"],
                "company": case["company"],
                "year": case["year"],
                "expected_answer": case["expected_answer"],
                "answerable": case["answerable"],
                "status": "ok",
                "error": None,
                "http_status": http_status,
                "latency_ms": latency_ms,
                "answer": payload["answer"],
                "citations": payload["citations"],
                "tools": payload["tools"],
                "scores": scores,
            }
        )

    return {
        "base_url": base_url.rstrip("/"),
        "endpoint": endpoint,
        "dataset": str(dataset_path),
        "aggregate": compute_aggregate(results),
        "cases": results,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate FastAPI /api/chat SSE answers against JSONL labels."
    )
    parser.add_argument(
        "--base-url", required=True, help="API base URL (e.g. http://127.0.0.1:8000)"
    )
    parser.add_argument("--dataset", required=True, type=Path, help="Path to JSONL label file")
    parser.add_argument("--output", required=True, type=Path, help="Path to output JSON report")
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Per-request HTTP timeout in seconds (default: 60)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    report = evaluate_dataset(
        base_url=args.base_url,
        dataset_path=args.dataset,
        timeout=args.timeout,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    agg = report["aggregate"]
    print(
        f"Evaluated {agg['evaluated_cases']}/{agg['total_cases']} cases "
        f"(transport_errors={agg['transport_errors']}, "
        f"answerable_passed={agg['answerable_passed']}/{agg['answerable_evaluated']}, "
        f"false_answers={agg['false_answers']}/{agg['unanswerable_evaluated']}, "
        f"facts={agg['facts_matched']}/{agg['facts_total']}, "
        f"pages={agg['required_pages_matched']}/{agg['required_pages_total']}, "
        f"inline_errors={agg['inline_citation_errors']})"
    )
    if agg["total_cases"] > 0 and agg["transport_errors"] == agg["total_cases"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
