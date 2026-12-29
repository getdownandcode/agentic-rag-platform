"""End-to-end API tests for Milestone 3 workspace routes, previews, samples, and demo mode."""

from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agentic_rag.api import create_app
from agentic_rag.config import Settings


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_line = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_line = line.split(":", 1)[1].strip()
        if event_name and data_line:
            events.append((event_name, json.loads(data_line)))
    return events


def _seed_sample_dir(base: Path) -> Path:
    demo_dir = base / "public"
    demo_dir.mkdir(parents=True, exist_ok=True)
    (demo_dir / "financials.csv").write_text(
        (
            "company,year,revenue,operating_profit,currency,unit,source_url,source_page\n"
            "Microsoft Corporation,2024,245122,109433,USD,million,"
            "https://annualreports.ai/wp-content/uploads/10k-form-microsoft-2024.pdf#page=56,56\n"
            "Microsoft Corporation,2025,281724,128528,USD,million,"
            "https://annualreports.ai/wp-content/uploads/10k-form-microsoft-2025.pdf#page=49,49\n"
        ),
        encoding="utf-8",
    )
    chunks = [
        {
            "company": "Microsoft Corporation",
            "year": 2024,
            "page": 56,
            "title": "Microsoft FY24 Form 10-K | Consolidated income statement",
            "text": (
                "Microsoft reported FY24 revenue of $245,122 million and operating income of "
                "$109,433 million."
            ),
            "url": "https://annualreports.ai/wp-content/uploads/10k-form-microsoft-2024.pdf#page=56",
        },
        {
            "company": "Microsoft Corporation",
            "year": 2025,
            "page": 49,
            "title": "Microsoft FY25 Form 10-K | Consolidated income statement",
            "text": (
                "Microsoft reported FY25 revenue of $281,724 million and operating income of "
                "$128,528 million."
            ),
            "url": "https://annualreports.ai/wp-content/uploads/10k-form-microsoft-2025.pdf#page=49",
        },
    ]
    (demo_dir / "chunks.jsonl").write_text(
        "\n".join(json.dumps(item) for item in chunks) + "\n",
        encoding="utf-8",
    )
    return demo_dir


def _make_minimal_docx_bytes(heading: str, paragraph: str) -> bytes:
    buf = io.BytesIO()
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr>'
        f"<w:r><w:t>{heading}</w:t></w:r></w:p>"
        f"<w:p><w:r><w:t>{paragraph}</w:t></w:r></w:p>"
        "</w:body></w:document>"
    )
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


def _wait_until_ready(
    client: TestClient, workspace_id: str, document_id: str, *, timeout: float = 10.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/api/workspaces/{workspace_id}/documents/{document_id}")
        assert resp.status_code == 200
        doc = resp.json()["document"]
        if doc["status"] == "ready":
            return doc
        if doc["status"] == "failed":
            raise AssertionError(f"Indexing failed: {doc['error_message']}")
        time.sleep(0.05)
    raise AssertionError(f"Document {document_id} did not become ready within {timeout}s")


def _make_local_settings(tmp_path: Path, demo_dir: Path, **overrides: Any) -> Settings:
    return Settings(
        _env_file=None,
        demo_data_dir=demo_dir,
        storage_dir=tmp_path / "storage",
        retrieval_mode="demo",
        llm_provider="none",
        uploads_enabled=True,
        **overrides,
    )


def test_config_and_empty_workspace_lifecycle(tmp_path: Path) -> None:
    demo_dir = _seed_sample_dir(tmp_path)
    app = create_app(settings=_make_local_settings(tmp_path, demo_dir), provider=None)
    with TestClient(app) as client:
        cfg_resp = client.get("/api/config")
        assert cfg_resp.status_code == 200
        cfg = cfg_resp.json()
        assert cfg["uploads_enabled"] is True
        assert cfg["workspace_retrieval_mode"] == "hybrid"
        assert cfg["bundled_embedding_model"] == "minishlab/potion-base-2M"
        assert cfg["sample_enabled"] is True
        assert cfg["accepted_formats"] == [".pdf", ".docx", ".md", ".markdown", ".txt", ".csv"]
        assert cfg["max_upload_bytes"] > 0

        ws_resp = client.get("/api/workspaces")
        assert ws_resp.status_code == 200
        ws_data = ws_resp.json()
        assert ws_data["default_workspace_id"] == "default"
        assert ws_data["workspaces"][0]["id"] == "default"
        assert ws_data["workspaces"][0]["document_count"] == 0

        docs_resp = client.get("/api/workspaces/default/documents")
        assert docs_resp.status_code == 200
        assert docs_resp.json() == {"documents": []}

        create_resp = client.post("/api/workspaces", json={"name": "Legal Research"})
        assert create_resp.status_code == 201
        created = create_resp.json()["workspace"]
        assert created["id"] == "legal-research"
        assert created["name"] == "Legal Research"
        assert created["document_count"] == 0

        list_after = client.get("/api/workspaces").json()["workspaces"]
        assert {w["id"] for w in list_after} == {"default", "legal-research"}


def test_upload_validation_dedup_retry_preview_chat_and_delete(tmp_path: Path) -> None:
    demo_dir = _seed_sample_dir(tmp_path)
    settings = _make_local_settings(tmp_path, demo_dir, max_upload_bytes=1024 * 64)
    app = create_app(settings=settings, provider=None)

    md_bytes = (
        "# Support SLA\n\n"
        "Enterprise customers receive a 4 hour incident response SLA.\n\n"
        "## Escalation Policy\n\n"
        "Severity 1 outages escalate to the on-call director within 30 minutes.\n"
    ).encode("utf-8")
    csv_bytes = ("region,quarter,revenue\nNorth,Q1,120\nSouth,Q1,80\nNorth,Q2,150\n").encode(
        "utf-8"
    )
    docx_bytes = _make_minimal_docx_bytes(
        "Warranty Coverage",
        "Standard hardware warranty coverage lasts 24 months from delivery date.",
    )

    with TestClient(app) as client:
        # Invalid workspace ID returns 400
        assert client.get("/api/workspaces/bad%20id!/documents").status_code == 400

        # Unsupported extension returns 415
        bad_ext = client.post(
            "/api/workspaces/default/documents",
            files={"file": ("script.exe", b"MZ1234", "application/octet-stream")},
        )
        assert bad_ext.status_code == 415

        # Oversized file returns 413
        too_big = client.post(
            "/api/workspaces/default/documents",
            files={"file": ("huge.txt", b"a" * (1024 * 64 + 10), "text/plain")},
        )
        assert too_big.status_code == 413

        # Invalid metadata JSON returns 400
        bad_meta = client.post(
            "/api/workspaces/default/documents",
            files={"file": ("note.txt", b"hello world", "text/plain")},
            data={"metadata": "{not-json"},
        )
        assert bad_meta.status_code == 400

        # Upload MD, CSV, DOCX
        md_up = client.post(
            "/api/workspaces/default/documents",
            files={"file": ("sla.md", md_bytes, "text/markdown")},
            data={"metadata": json.dumps({"team": "support"})},
        )
        assert md_up.status_code == 202
        md_payload = md_up.json()
        assert md_payload["duplicate"] is False
        assert "storage_path" not in md_payload["document"]
        md_id = md_payload["document"]["id"]

        # Duplicate upload returns 200 and duplicate=True
        dup_up = client.post(
            "/api/workspaces/default/documents",
            files={"file": ("sla-copy.md", md_bytes, "text/markdown")},
        )
        assert dup_up.status_code == 200
        assert dup_up.json()["duplicate"] is True
        assert dup_up.json()["document"]["id"] == md_id

        csv_up = client.post(
            "/api/workspaces/default/documents",
            files={"file": ("sales.csv", csv_bytes, "text/csv")},
        )
        assert csv_up.status_code == 202
        csv_id = csv_up.json()["document"]["id"]

        docx_up = client.post(
            "/api/workspaces/default/documents",
            files={
                "file": (
                    "warranty.docx",
                    docx_bytes,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert docx_up.status_code == 202
        docx_id = docx_up.json()["document"]["id"]

        # Wait until all three are indexed
        md_ready = _wait_until_ready(client, "default", md_id)
        csv_ready = _wait_until_ready(client, "default", csv_id)
        docx_ready = _wait_until_ready(client, "default", docx_id)
        assert "storage_path" not in md_ready
        assert csv_ready["table_row_count"] == 3
        assert docx_ready["chunk_count"] >= 1

        # Verify list strips storage_path
        listed = client.get("/api/workspaces/default/documents").json()["documents"]
        assert len(listed) == 3
        assert all("storage_path" not in d for d in listed)

        # Verify /content headers (inline for MD/CSV, attachment for DOCX, nosniff always)
        md_content = client.get(f"/api/workspaces/default/documents/{md_id}/content")
        assert md_content.status_code == 200
        assert md_content.headers["x-content-type-options"] == "nosniff"
        assert "inline" in md_content.headers["content-disposition"]
        assert "4 hour incident response SLA" in md_content.text

        docx_content = client.get(f"/api/workspaces/default/documents/{docx_id}/content")
        assert docx_content.status_code == 200
        assert docx_content.headers["x-content-type-options"] == "nosniff"
        assert "attachment" in docx_content.headers["content-disposition"]

        # Verify /preview highlights section for Markdown
        md_prev = client.get(
            f"/api/workspaces/default/documents/{md_id}/preview",
            params={"section": "Escalation Policy", "excerpt": "on-call director"},
        )
        assert md_prev.status_code == 200
        prev_data = md_prev.json()
        assert "storage_path" not in prev_data["document"]
        assert prev_data["table"] is None
        assert "Escalation Policy" in prev_data["location_label"]
        assert any(
            b["highlighted"] and "on-call director" in b["text"] for b in prev_data["blocks"]
        )

        # Verify /preview highlights row for CSV
        csv_prev = client.get(
            f"/api/workspaces/default/documents/{csv_id}/preview",
            params={"row": 3},
        )
        assert csv_prev.status_code == 200
        cp = csv_prev.json()
        assert cp["blocks"] == []
        assert cp["table"]["columns"] == ["region", "quarter", "revenue"]
        assert cp["location_label"] == "Row 3"
        highlighted_rows = [r for r in cp["table"]["rows"] if r["highlighted"]]
        assert len(highlighted_rows) == 1
        assert highlighted_rows[0]["row_number"] == 3
        assert highlighted_rows[0]["data"]["region"] == "South"

        # Single-doc chat
        chat_md = client.post(
            "/api/chat",
            json={
                "question": "How quickly do Severity 1 outages escalate to the on-call director?",
                "workspace_id": "default",
                "document_ids": [md_id],
            },
        )
        assert chat_md.status_code == 200
        md_events = _parse_sse(chat_md.text)
        assert md_events[-1][0] == "answer"
        md_ans = md_events[-1][1]
        assert "30 minutes" in md_ans["answer"]
        assert all(c["document_id"] == md_id for c in md_ans["citations"])

        # Document isolation: asking warranty question scoped only to sla.md yields no warranty citation
        isolated = client.post(
            "/api/chat",
            json={
                "question": "How long is hardware warranty coverage?",
                "workspace_id": "default",
                "document_ids": [md_id],
            },
        )
        iso_ans = _parse_sse(isolated.text)[-1][1]
        assert iso_ans["citations"] == []

        # Cross-doc chat spanning MD + DOCX
        cross = client.post(
            "/api/chat",
            json={
                "question": "What is the incident response SLA and hardware warranty coverage?",
                "workspace_id": "default",
                "document_ids": [md_id, docx_id],
            },
        )
        cross_ans = _parse_sse(cross.text)[-1][1]
        cited_docs = {c["document_id"] for c in cross_ans["citations"]}
        assert {md_id, docx_id}.issubset(cited_docs)

        # CSV calculation chat
        calc = client.post(
            "/api/chat",
            json={
                "question": "What is the total revenue in sales.csv?",
                "workspace_id": "default",
                "document_ids": [csv_id],
            },
        )
        calc_ans = _parse_sse(calc.text)[-1][1]
        assert "350" in calc_ans["answer"]
        assert any(
            c["kind"] == "calculation" and c["document_id"] == csv_id for c in calc_ans["citations"]
        )

        # Retry endpoint works
        retry_resp = client.post(f"/api/workspaces/default/documents/{md_id}/retry")
        assert retry_resp.status_code == 202
        assert "storage_path" not in retry_resp.json()["document"]
        _wait_until_ready(client, "default", md_id)

        # Delete removes file and evidence
        del_resp = client.delete(f"/api/workspaces/default/documents/{docx_id}")
        assert del_resp.status_code == 200
        assert del_resp.json() == {"deleted": True, "document_id": docx_id}
        assert client.get(f"/api/workspaces/default/documents/{docx_id}").status_code == 404

        after_del = client.post(
            "/api/chat",
            json={
                "question": "How long is hardware warranty coverage?",
                "workspace_id": "default",
            },
        )
        after_ans = _parse_sse(after_del.text)[-1][1]
        assert after_ans["citations"] == []

        # Deleting missing document returns 404
        assert client.delete(f"/api/workspaces/default/documents/{docx_id}").status_code == 404

        # Invalid workspace ID on /api/chat returns 400
        bad_chat = client.post(
            "/api/chat",
            json={"question": "Hi", "workspace_id": "../escape"},
        )
        assert bad_chat.status_code == 400


def test_microsoft_sample_loader_is_idempotent(tmp_path: Path) -> None:
    demo_dir = _seed_sample_dir(tmp_path)
    app = create_app(settings=_make_local_settings(tmp_path, demo_dir), provider=None)
    with TestClient(app) as client:
        first = client.post("/api/workspaces/default/samples/microsoft")
        assert first.status_code == 200
        first_data = first.json()
        assert first_data["workspace_id"] == "default"
        assert first_data["loaded"] == 3
        first_ids = sorted(d["id"] for d in first_data["documents"])
        assert all("storage_path" not in d for d in first_data["documents"])
        assert {d["filename"] for d in first_data["documents"]} == {
            "microsoft-fy24-10k-summary.md",
            "microsoft-fy25-10k-summary.md",
            "microsoft-financials.csv",
        }

        # Second call is idempotent
        second = client.post("/api/workspaces/default/samples/microsoft")
        assert second.status_code == 200
        second_data = second.json()
        assert second_data["loaded"] == 3
        assert sorted(d["id"] for d in second_data["documents"]) == first_ids

        # Total docs in workspace stays 3
        docs = client.get("/api/workspaces/default/documents").json()["documents"]
        assert len(docs) == 3

        # Preview for sample MD keeps real HTTPS #page=N source URL
        fy25_doc = next(d for d in docs if d["filename"] == "microsoft-fy25-10k-summary.md")
        prev = client.get(
            f"/api/workspaces/default/documents/{fy25_doc['id']}/preview",
            params={"page": 49},
        )
        assert prev.status_code == 200
        assert (
            prev.json()["content_url"]
            == "https://annualreports.ai/wp-content/uploads/10k-form-microsoft-2025.pdf#page=49"
        )

        # Sample MD content endpoint also works without storage_path on disk
        content_resp = client.get(f"/api/workspaces/default/documents/{fy25_doc['id']}/content")
        assert content_resp.status_code == 200
        assert content_resp.headers["x-content-type-options"] == "nosniff"
        assert "281,724" in content_resp.text

        # Workspace chat queries loaded sample docs
        chat_resp = client.post(
            "/api/chat",
            json={
                "question": "What was Microsoft FY25 revenue?",
                "workspace_id": "default",
            },
        )
        ans = _parse_sse(chat_resp.text)[-1][1]
        assert "281,724" in ans["answer"]
        assert any("#page=49" in (c.get("url") or "") for c in ans["citations"])


def test_local_harbordesk_sample_loader_is_idempotent(tmp_path: Path) -> None:
    settings = _make_local_settings(tmp_path, _seed_sample_dir(tmp_path))
    with TestClient(create_app(settings=settings, provider=None)) as client:
        url = "/api/workspaces/default/samples/harbordesk"
        first = client.post(url)
        assert first.status_code == 200
        docs = first.json()["documents"]
        assert first.json()["loaded"] == 5
        assert {doc["format"] for doc in docs} == {"csv", "docx", "md", "pdf", "txt"}
        assert all(doc["status"] == "ready" for doc in docs)
        assert all(doc["metadata"]["sample_collection"] == "harbordesk" for doc in docs)
        second = client.post(url)
        assert second.status_code == 200
        assert second.json() == first.json()


def test_readonly_hosted_demo_mode_never_writes_to_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shared_objects
) -> None:
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("RAG_UPLOADS_ENABLED", raising=False)

    synthesis_prompts = []

    class ServingProvider:
        name, model = "groq", "fixture-answer-model"

        async def generate_json(
            self, *, system_prompt: str, user_prompt: str, **_: Any
        ) -> dict[str, Any]:
            if "citations" not in system_prompt:
                return {"action": "answer"}
            synthesis_prompts.append(user_prompt)
            marker = "<untrusted_source_data>"
            evidence = json.loads(
                user_prompt.split(marker, 1)[1].split("</untrusted_source_data>", 1)[0]
            )
            for item in evidence:
                if item["filename"].endswith(".pdf") and "99.99%" in item["text"]:
                    return {
                        "answer": "The guarantee is 99.99%.",
                        "citations": [{"evidence_id": item["evidence_id"], "quote": "99.99%"}],
                        "abstained": False,
                    }
            return {
                "answer": "The selected documents do not give the guarantee.",
                "citations": [],
                "abstained": True,
            }

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr("agentic_rag.api.build_provider", lambda _: ServingProvider())
    storage_dir = tmp_path / "never-created-storage"
    settings = Settings(
        _env_file=None,
        storage_dir=storage_dir,
        uploads_enabled=False,
        sandbox_mode=False,
    )
    with TestClient(create_app(settings=settings, sandbox_objects=shared_objects)) as client:
        cfg = client.get("/api/config").json()
        assert cfg["uploads_enabled"] is False
        assert cfg["sample_enabled"] is True

        ws_resp = client.get("/api/workspaces")
        assert ws_resp.status_code == 200
        ws_data = ws_resp.json()
        assert ws_data["default_workspace_id"] == "sample"
        sample = ws_data["workspaces"][0]
        assert sample["id"] == "sample"
        assert sample["is_sample"] is True
        assert sample["name"] == "HarborDesk Sample"
        assert sample["document_count"] == 5

        docs_url = "/api/workspaces/sample/documents"
        docs_resp = client.get(docs_url)
        assert docs_resp.status_code == 200
        sample_docs = docs_resp.json()["documents"]
        assert {d["format"] for d in sample_docs} == {"csv", "docx", "md", "pdf", "txt"}
        for doc in sample_docs:
            assert doc["id"] == Path(doc["filename"]).stem
            assert "storage_path" not in doc
            assert doc["status"] == "ready"
            url = f"{docs_url}/{doc['id']}"
            assert client.get(url).json()["document"] == doc
            content = client.get(f"{url}/content")
            assert content.status_code == 200
            assert content.content == (settings.sample_data_dir / doc["filename"]).read_bytes()

        pdf_url = f"{docs_url}/harbordesk-pricing-sla-2026"
        pdf_preview = client.get(f"{pdf_url}/preview", params={"page": 3})
        assert pdf_preview.status_code == 200
        assert pdf_preview.json()["content_url"] == f"{pdf_url}/content#page=3"
        assert any(block["highlighted"] for block in pdf_preview.json()["blocks"])

        csv_preview = client.get(
            f"{docs_url}/harbordesk-q3-cloud-spend/preview", params={"row": 2, "row_end": 3}
        )
        assert csv_preview.status_code == 200
        assert [
            row["row_number"] for row in csv_preview.json()["table"]["rows"] if row["highlighted"]
        ] == [2, 3]

        assert client.post("/api/workspaces", json={"name": "Nope"}).status_code == 403
        assert client.post("/api/workspaces/sample/samples/harbordesk").status_code == 403
        assert client.post("/api/workspaces/sample/samples/microsoft").status_code == 403
        assert (
            client.post(docs_url, files={"file": ("a.txt", b"hello", "text/plain")}).status_code
            == 403
        )
        assert client.post(f"{pdf_url}/retry").status_code == 403
        assert client.delete(pdf_url).status_code == 403

        question = "What is the Enterprise Plan monthly uptime guarantee?"
        for body in ({"question": question}, {"question": question, "workspace_id": "sample"}):
            chat_resp = client.post("/api/chat", json=body)
            assert chat_resp.status_code == 200
            events = _parse_sse(chat_resp.text)
            progress = [
                payload
                for name, payload in events
                if name == "status" and payload.get("kind") == "provider"
            ]
            assert progress
            assert progress[0]["phase"] == "trying"
            assert progress[-1]["phase"] == "responded"
            assert all(
                p["provider"] == "groq" and p["model"] == "fixture-answer-model" for p in progress
            )
            event, answer = events[-1]
            assert event == "answer"
            assert (answer["answer_provider"], answer["answer_model"]) == (
                "groq",
                "fixture-answer-model",
            )
            assert "99.99%" in answer["answer"]
            pdf_cite = next(
                citation
                for citation in answer["citations"]
                if citation["document_id"] == "harbordesk-pricing-sla-2026"
            )
            assert client.get(pdf_cite["url"]).status_code == 200

        scoped = client.post(
            "/api/chat",
            json={
                "question": question,
                "workspace_id": "sample",
                "document_ids": ["harbordesk-incident-runbook"],
            },
        )
        assert scoped.status_code == 200
        scoped_answer = _parse_sse(scoped.text)[-1][1]
        assert "99.99%" not in scoped_answer["answer"]
        assert scoped_answer["citations"] == []
        assert (
            client.post("/api/chat", json={"question": "Test", "workspace_id": "other"}).status_code
            == 404
        )
        previous = {
            "question": "What does the Enterprise Plan promise?",
            "workspace_id": "sample",
            "document_ids": ["harbordesk-pricing-sla-2026"],
        }
        for context, expected in (
            (previous, True),
            ({**previous, "workspace_id": "other"}, False),
            ({**previous, "document_ids": ["harbordesk-incident-runbook"]}, False),
        ):
            response = client.post(
                "/api/chat",
                json={
                    "question": question,
                    "workspace_id": "sample",
                    "document_ids": previous["document_ids"],
                    "previous_context": context,
                },
            )
            assert response.status_code == 200
            assert _parse_sse(response.text)[-1][0] == "answer"
            assert ("<untrusted_previous_question>" in synthesis_prompts[-1]) is expected

        assert not storage_dir.exists()


def test_csv_preview_range_highlighting_and_window_centering(tmp_path: Path) -> None:
    demo_dir = _seed_sample_dir(tmp_path)
    app = create_app(settings=_make_local_settings(tmp_path, demo_dir), provider=None)
    lines = ["idx,region,value"] + [f"{i},R{i % 4},{i * 10}" for i in range(1, 101)]
    csv_bytes = ("\n".join(lines) + "\n").encode("utf-8")

    with TestClient(app) as client:
        up = client.post(
            "/api/workspaces/default/documents",
            files={"file": ("big.csv", csv_bytes, "text/csv")},
        )
        assert up.status_code == 202
        csv_id = up.json()["document"]["id"]
        _wait_until_ready(client, "default", csv_id)

        # Range spanning rows 50..60 is highlighted and centered in a 60-row window
        resp = client.get(
            f"/api/workspaces/default/documents/{csv_id}/preview",
            params={"row": 50, "row_end": 60},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["row_start"] == 50
        assert data["row_end"] == 60
        assert data["location_label"] == "Rows 50-60"
        rows = data["table"]["rows"]
        assert len(rows) == 60
        hl_numbers = [r["row_number"] for r in rows if r["highlighted"]]
        assert hl_numbers == list(range(50, 61))
        assert rows[0]["row_number"] <= 30 and rows[-1]["row_number"] >= 80

        # Equal row and row_end uses singular "Row N"
        single_resp = client.get(
            f"/api/workspaces/default/documents/{csv_id}/preview",
            params={"row": 12, "row_end": 12},
        )
        assert single_resp.status_code == 200
        single_data = single_resp.json()
        assert single_data["location_label"] == "Row 12"
        assert single_data["row_start"] == 12
        assert single_data["row_end"] == 12
        assert [r["row_number"] for r in single_data["table"]["rows"] if r["highlighted"]] == [12]


def test_config_exposes_model_and_run_sync_indexes_immediately(tmp_path: Path) -> None:
    from agentic_rag.indexer import WorkspaceIndexer
    from agentic_rag.workspace_store import WorkspaceStore

    demo_dir = _seed_sample_dir(tmp_path)
    settings = _make_local_settings(tmp_path, demo_dir)
    app = create_app(settings=settings, provider=None)
    with TestClient(app) as client:
        cfg = client.get("/api/config").json()
        assert (cfg["provider"], cfg["model"]) == ("disabled", "")

    gemini_settings = Settings(
        _env_file=None,
        demo_data_dir=demo_dir,
        storage_dir=tmp_path / "storage",
        retrieval_mode="demo",
        uploads_enabled=True,
        llm_provider="gemini",
        gemini_api_key="test-key",
        gemini_model="gemini-3.5-flash-lite",
    )
    with TestClient(create_app(settings=gemini_settings, provider=None)) as client:
        cfg = client.get("/api/config").json()
        assert cfg["provider"] == "gemini"
        assert cfg["provider_mode"] == "gemini"
        assert cfg["model"] == "gemini-3.5-flash-lite"

    store = WorkspaceStore(settings.resolved_workspace_db_path)
    indexer = WorkspaceIndexer(settings=settings, store=store)
    doc, is_dup = indexer.save_and_enqueue(
        workspace_id="default",
        filename="sync-note.md",
        content=b"# Sync Test\nIndexed synchronously for serverless safety.\n",
        start_worker=False,
        run_sync=True,
    )
    assert is_dup is False
    assert doc["status"] == "ready"
    assert doc["chunk_count"] >= 1
    assert len(store.search_chunks_fts("default", "serverless safety")) == 1
