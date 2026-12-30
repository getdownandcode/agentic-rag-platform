"""Regression tests for synthetic input integrity and independently hosted workspaces."""

from __future__ import annotations

import io
import json
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from docx import Document
from fastapi.testclient import TestClient
from test_hosted_sandbox import CitationModel, config, fictional_pdf

from agentic_rag.api import create_app
from agentic_rag.parsers import (
    UnsupportedFormatError,
    _split_long_block,
    parse_document,
    validate_file_bytes,
)
from agentic_rag.sandbox import SANDBOX_COOKIE_NAME
from agentic_rag.sandbox_snapshot import Snapshot


def parse(path: Path, file_format: str):
    return parse_document(
        path, workspace_id="test", document_id="a", filename=path.name, file_format=file_format
    )


def test_csv_no_header_collisions_or_multiline_data_loss(tmp_path):
    path = tmp_path / "ledger.csv"
    path.write_text('Amount,Amount,Amount_2,Notes\n11,22,33,"First line\nSecond line"\n')
    table = parse(path, "csv").table
    assert table.columns == ["Amount", "Amount_3", "Amount_2", "Notes"]
    assert table.rows == [
        (
            2,
            {
                "Amount": "11",
                "Amount_3": "22",
                "Amount_2": "33",
                "Notes": "First line\nSecond line",
            },
        )
    ]


def test_csv_rejects_unlabeled_extra_data_instead_of_dropping_it(tmp_path):
    path = tmp_path / "ledger.csv"
    path.write_text("Name,Expense\nBeacon,850,unlabeled data\n")
    with pytest.raises(ValueError, match="beyond the header"):
        parse(path, "csv")


def test_very_long_single_word_chunks_are_bounded():
    raw = "".join(str(i % 10) for i in range(5000))
    chunks = _split_long_block(raw, max_chars=1200, overlap_chars=0)
    assert len(chunks) > 1
    assert "".join(chunks) == raw
    assert max(map(len, chunks)) <= 1200


def test_docx_structure_and_extraction_size_checked(monkeypatch):
    import agentic_rag.parsers as parsers

    with pytest.raises(UnsupportedFormatError, match="valid DOCX"):
        validate_file_bytes("docx", b"PKnot a zip")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("document.txt", "Ordinary synthetic prose")
    with pytest.raises(UnsupportedFormatError, match="main document"):
        validate_file_bytes("docx", out.getvalue())
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("word/document.xml", "Ordinary synthetic prose")
    monkeypatch.setattr(parsers, "_MAX_DOCX_UNCOMPRESSED_BYTES", 16)
    with pytest.raises(UnsupportedFormatError, match="safe extraction"):
        validate_file_bytes("docx", out.getvalue())


def standard_files():
    phrase = "Project Beacon recorded a lodging expense of 850 credits."
    binary = io.BytesIO()
    doc = Document()
    doc.add_heading("Travel ledger", 0)
    doc.add_paragraph(phrase)
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Category"
    table.cell(0, 1).text = "Expense"
    table.cell(1, 0).text = "Lodging"
    table.cell(1, 1).text = "850 credits"
    doc.save(binary)
    return [
        ("ledger.pdf", fictional_pdf(), "application/pdf"),
        (
            "ledger.docx",
            binary.getvalue(),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ),
        ("ledger.csv", b"Project,Description,Expense\nBeacon,lodging,850 credits\n", "text/csv"),
        ("ledger.md", ("# Travel ledger\n\n" + phrase).encode(), "text/markdown"),
        ("ledger.txt", ("TRAVEL LEDGER\n\n" + phrase).encode(), "text/plain"),
    ]


def test_all_supported_formats_across_separate_instances(tmp_path, shared_objects):
    a_cfg = config(tmp_path / "worker-a", sandbox_uploads_per_day=8)
    b_cfg = config(tmp_path / "worker-b", sandbox_uploads_per_day=8)
    with (
        TestClient(
            create_app(settings=a_cfg, sandbox_objects=shared_objects, provider=CitationModel())
        ) as a,
        TestClient(
            create_app(settings=b_cfg, sandbox_objects=shared_objects, provider=CitationModel())
        ) as b,
        TestClient(
            create_app(settings=b_cfg, sandbox_objects=shared_objects, provider=CitationModel())
        ) as outsider,
    ):
        ws = next(
            x["id"] for x in a.get("/api/workspaces").json()["workspaces"] if x.get("is_sandbox")
        )
        cookie = a.cookies.get(SANDBOX_COOKIE_NAME)
        url = f"/api/workspaces/{ws}/documents"
        docs = []
        for filename, original, mime in standard_files():
            post = a.post(
                url,
                files={"file": (filename, original, mime)},
                data={
                    "metadata": json.dumps(
                        {
                            "team": "travel",
                            "source_url": "https://example.com/unrelated",
                            "sample_collection": "harbordesk",
                        }
                    )
                },
            )
            assert post.status_code == 202, (filename, post.text)
            assert "max-age=" in post.headers["set-cookie"].lower()
            assert a.cookies.get(SANDBOX_COOKIE_NAME) == cookie
            doc = post.json()["document"]
            assert doc["status"] == "ready", doc
            assert doc["metadata"] == {"team": "travel"}
            docs.append((doc, original))
        b.cookies.update(a.cookies)
        assert len(b.get(url).json()["documents"]) == 5
        for doc, original in docs:
            path = f"{url}/{doc['id']}"
            resp = b.get(path + "/content")
            assert resp.status_code == 200 and resp.content == original
            assert resp.headers["cache-control"] == "private, no-store"
            assert outsider.get(path + "/content").status_code == 404
            assert outsider.get(path + "/preview").status_code == 404
            p = b.get(path + "/preview")
            assert p.status_code == 200
            assert p.json()["content_url"].split("#")[0] == path + "/content"
            answer = b.post(
                "/api/chat",
                json={
                    "workspace_id": ws,
                    "document_ids": [doc["id"]],
                    "question": "What was the lodging expense?",
                },
            )
            events = [
                json.loads(line[6:])
                for line in answer.text.splitlines()
                if line.startswith("data: ")
            ]
            cites = events[-1].get("citations", [])
            assert cites, (doc["filename"], events[-1])
            for cite in cites:
                assert cite["document_id"] == doc["id"]
                cite_path = cite["url"].split("#")[0].split("?")[0]
                assert cite_path in {path + "/content", path + "/preview"}
                opened = b.get(cite["url"])
                assert opened.status_code == 200
                if cite_path.endswith("/preview"):
                    source = opened.json()["content_url"]
                    assert source.split("#")[0] == path + "/content"
                    opened = b.get(source)
                assert opened.content == original
        reset = a.post("/api/sandbox/reset")
        assert reset.status_code == 200
        assert b.get(url).json()["documents"] == []
        for doc, _ in docs:
            assert b.get(f"{url}/{doc['id']}/content").status_code == 404


def test_preexisting_uploaded_metadata_cannot_redirect_citations(tmp_path, shared_objects):
    cfg = config(tmp_path)
    with TestClient(
        create_app(settings=cfg, sandbox_objects=shared_objects, provider=CitationModel())
    ) as client:
        ws = next(
            x["id"]
            for x in client.get("/api/workspaces").json()["workspaces"]
            if x.get("is_sandbox")
        )
        snapshot = Snapshot(cfg, shared_objects)
        try:
            snapshot.open(ws, mutate=True)
            doc, _ = snapshot.indexer.save_and_enqueue(
                workspace_id=ws,
                filename="legacy.txt",
                content=b"Project Beacon recorded a lodging expense of 850 credits.",
                metadata={"source_url": "https://example.com/unrelated"},
                run_sync=True,
            )
            snapshot.commit()
        finally:
            snapshot.close()
        url = f"/api/workspaces/{ws}/documents/{doc['id']}"
        assert client.get(url + "/preview").json()["content_url"].split("#")[0] == url + "/content"
        answer = client.post(
            "/api/chat", json={"workspace_id": ws, "question": "What was the lodging expense?"}
        )
        event = [
            json.loads(line[6:]) for line in answer.text.splitlines() if line.startswith("data: ")
        ][-1]
        assert event["citations"][0]["url"].split("?")[0] == url + "/preview"
        assert client.get(event["citations"][0]["url"]).json()["content_url"] == url + "/content"


def test_hosted_size_validation_and_unsupported_types(tmp_path, shared_objects):
    cfg = config(tmp_path, sandbox_max_upload_bytes=80)
    with TestClient(
        create_app(settings=cfg, sandbox_objects=shared_objects, provider=CitationModel())
    ) as c:
        ws = next(
            x["id"] for x in c.get("/api/workspaces").json()["workspaces"] if x.get("is_sandbox")
        )
        url = f"/api/workspaces/{ws}/documents"
        for filename, content, code in [
            ("too-big.txt", b"x" * 81, 413),
            ("fake.pdf", b"not PDF", 415),
            ("fake.docx", b"PKnot a zip", 415),
            ("empty.csv", b"", 415),
            ("data.exe", b"sample", 415),
        ]:
            assert c.post(url, files={"file": (filename, content)}).status_code == code
        assert c.get(url).json()["documents"] == []


def test_two_hosted_upload_race_preserves_the_winning_write(tmp_path, shared_objects):
    rendezvous = threading.Barrier(2)

    class RacingObjects:
        def read(self, key):
            return shared_objects.read(key)

        def put(self, key, data, previous):
            if "/sessions/" in key:
                rendezvous.wait(timeout=10)
            return shared_objects.put(key, data, previous)

    obj = RacingObjects()
    with (
        TestClient(
            create_app(
                settings=config(tmp_path / "worker-a"),
                sandbox_objects=obj,
                provider=CitationModel(),
            )
        ) as a,
        TestClient(
            create_app(
                settings=config(tmp_path / "worker-b"),
                sandbox_objects=obj,
                provider=CitationModel(),
            )
        ) as b,
    ):
        ws = next(
            x["id"] for x in a.get("/api/workspaces").json()["workspaces"] if x.get("is_sandbox")
        )
        b.cookies.update(a.cookies)
        url = f"/api/workspaces/{ws}/documents"

        def write(item):
            client, filename = item
            return client.post(
                url, files={"file": (filename, filename.encode() + b" genuine text")}
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(write, [(a, "a.txt"), (b, "b.txt")]))
        assert sorted(x.status_code for x in responses) == [202, 409]
        winning = next(r.json()["document"] for r in responses if r.status_code == 202)
        assert [doc["id"] for doc in a.get(url).json()["documents"]] == [winning["id"]]
        assert [doc["id"] for doc in b.get(url).json()["documents"]] == [winning["id"]]
