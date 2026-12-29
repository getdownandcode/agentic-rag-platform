"""Milestone 1 tests for WorkspaceStore, parsers, WorkspaceIndexer, and config."""

from __future__ import annotations

import hashlib
import shutil
import sqlite3
from pathlib import Path

import pytest

from agentic_rag.config import Settings
from agentic_rag.indexer import WorkspaceIndexer
from agentic_rag.parsers import (
    UnsupportedFormatError,
    detect_format,
    parse_document,
    sanitize_filename,
    validate_file_bytes,
)
from agentic_rag.workspace_store import (
    StoredChunkInput,
    StoredTableInput,
    WorkspaceStore,
    build_fts_match_query,
    validate_workspace_id,
)


def _build_minimal_pdf(pages: list[str]) -> bytes:
    """Build a valid minimal multi-page PDF 1.4 document with Helvetica text."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")  # placeholder 1
    pages_id = add_obj(b"")  # placeholder 2
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for text in pages:
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        content_id = add_obj(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream"
        )
        page_id = add_obj(
            (
                f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
                f"/Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    objects[pages_id - 1] = (f"<< /Type /Pages /Kids [ {kids} ] /Count {len(page_ids)} >>").encode(
        "ascii"
    )

    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{idx} 0 obj\n".encode("ascii"))
        buf.extend(body)
        buf.extend(b"\nendobj\n")

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        buf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))

    buf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(buf)


def _make_docx(path: Path) -> None:
    from docx import Document

    doc = Document()
    doc.add_heading("Platform Architecture", level=1)
    doc.add_paragraph("All services run inside isolated workspaces with strict RBAC.")
    doc.add_heading("Service Tiers", level=2)
    doc.add_paragraph("Latency targets are enforced per regional deployment.")
    table = doc.add_table(rows=3, cols=3)
    headers = ["Tier", "Region", "SLA"]
    rows = [
        ("Standard", "EU", "99.5%"),
        ("Enterprise", "US", "99.99%"),
    ]
    for col_idx, header in enumerate(headers):
        table.cell(0, col_idx).text = header
    for row_idx, values in enumerate(rows, start=1):
        for col_idx, val in enumerate(values):
            table.cell(row_idx, col_idx).text = val
    doc.save(str(path))


def _make_settings(tmp_path: Path, **overrides: object) -> Settings:
    storage_dir = tmp_path / "storage"
    kwargs: dict[str, object] = {
        "_env_file": None,
        "storage_dir": storage_dir,
        "workspace_db_path": storage_dir / "platform.db",
        "retrieval_mode": "demo",
        "pdf_parser": "pdftotext",
    }
    kwargs.update(overrides)
    return Settings(**kwargs)  # type: ignore[arg-type]


def _seed_doc(
    store: WorkspaceStore,
    workspace_id: str,
    filename: str,
    sha_seed: str,
    *,
    status: str = "ready",
) -> dict[str, object]:
    digest = hashlib.sha256(sha_seed.encode("utf-8")).hexdigest()
    return store.create_document(
        workspace_id=workspace_id,
        filename=filename,
        file_format="md",
        media_type="text/markdown; charset=utf-8",
        sha256=digest,
        size_bytes=len(sha_seed),
        storage_path=None,
        status=status,  # type: ignore[arg-type]
    )


def _count_rows(db_path: Path, sql: str, params: tuple[object, ...]) -> int:
    with sqlite3.connect(str(db_path)) as conn:
        row = conn.execute(sql, params).fetchone()
    assert row is not None
    return int(row[0])


# ---------------------------------------------------------------------------
# WorkspaceStore tests
# ---------------------------------------------------------------------------


class TestWorkspaceStore:
    def test_workspace_ensure_create_list_and_validation(self, tmp_path: Path) -> None:
        store = WorkspaceStore(tmp_path / "platform.db")

        ws_default = store.ensure_workspace("default", "Default Space")
        ws_again = store.ensure_workspace("default", "Should Not Overwrite")
        assert ws_default["id"] == "default"
        assert ws_again["name"] == "Default Space"

        ws_a = store.create_workspace("Legal Team")
        ws_b = store.create_workspace("Legal Team")
        assert ws_a["id"] == "legal-team"
        assert ws_b["id"] == "legal-team-2"

        listed = store.list_workspaces()
        ids = {item["id"] for item in listed}
        assert {"default", "legal-team", "legal-team-2"}.issubset(ids)
        assert all(item["document_count"] == 0 for item in listed)

        with pytest.raises(ValueError, match="workspace_id"):
            validate_workspace_id("../escape")

    def test_duplicate_sha256_per_workspace_only(self, tmp_path: Path) -> None:
        store = WorkspaceStore(tmp_path / "platform.db")
        store.ensure_workspace("ws-a")
        store.ensure_workspace("ws-b")

        doc_a = _seed_doc(store, "ws-a", "policy.md", "same-content")
        assert store.find_document_by_hash("ws-a", str(doc_a["sha256"])) is not None
        assert store.find_document_by_hash("ws-b", str(doc_a["sha256"])) is None

        # Duplicate hash inside same workspace violates UNIQUE(workspace_id, sha256).
        with pytest.raises(sqlite3.IntegrityError):
            _seed_doc(store, "ws-a", "policy-copy.md", "same-content")

        # Same hash in a different workspace is allowed.
        doc_b = _seed_doc(store, "ws-b", "policy.md", "same-content")
        assert doc_b["id"] != doc_a["id"]
        assert doc_b["workspace_id"] == "ws-b"

    def test_fts5_bm25_safety_isolation_and_document_filter(self, tmp_path: Path) -> None:
        store = WorkspaceStore(tmp_path / "platform.db")
        store.ensure_workspace("ws-eu")
        store.ensure_workspace("ws-us")

        d1 = _seed_doc(store, "ws-eu", "sla.md", "eu-sla")
        d2 = _seed_doc(store, "ws-eu", "handbook.md", "eu-handbook")
        d3 = _seed_doc(store, "ws-us", "sla.md", "us-sla")

        store.replace_document_content(
            "ws-eu",
            str(d1["id"]),
            [
                StoredChunkInput(
                    id="c-eu-1",
                    text="Our EU SLA guarantees 99.95% uptime for regional gateways.",
                    section="SLA",
                    heading_path="Operations > SLA",
                    location_label="Section: Operations > SLA (lines 1-3)",
                )
            ],
        )
        store.replace_document_content(
            "ws-eu",
            str(d2["id"]),
            [
                StoredChunkInput(
                    id="c-eu-2",
                    text="EU escalation SLA runbook for incident commanders.",
                    section="Runbook",
                    heading_path="Incidents > Runbook",
                    location_label="Section: Incidents > Runbook (lines 1-2)",
                )
            ],
        )
        store.replace_document_content(
            "ws-us",
            str(d3["id"]),
            [
                StoredChunkInput(
                    id="c-us-1",
                    text="US SLA targets 99.9% uptime exclusively in us-east.",
                    section="SLA",
                    heading_path="Operations > SLA",
                    location_label="Section: Operations > SLA (lines 1-2)",
                )
            ],
        )

        # Punctuation and FTS5 boolean operators must never raise OperationalError.
        tricky = "what's the SLA (EU) AND OR NOT?"
        fts_expr = build_fts_match_query(tricky)
        assert fts_expr is not None
        assert "AND" not in fts_expr
        assert "NOT" not in fts_expr

        hits = store.search_chunks_fts("ws-eu", tricky)
        assert {h.chunk_id for h in hits} == {"c-eu-1", "c-eu-2"}
        assert all(h.workspace_id == "ws-eu" for h in hits)
        assert all(h.score >= 0.0 for h in hits)

        # Strict document_ids filter.
        filtered = store.search_chunks_fts("ws-eu", tricky, document_ids=[str(d1["id"])])
        assert [h.chunk_id for h in filtered] == ["c-eu-1"]
        assert store.search_chunks_fts("ws-eu", tricky, document_ids=[]) == []

        # Cross-workspace isolation.
        us_hits = store.search_chunks_fts("ws-us", tricky)
        assert [h.chunk_id for h in us_hits] == ["c-us-1"]

    def test_replace_document_content_is_atomic(self, tmp_path: Path) -> None:
        db_path = tmp_path / "platform.db"
        store = WorkspaceStore(db_path)
        store.ensure_workspace("ws-atomic")
        doc = _seed_doc(store, "ws-atomic", "metrics.csv", "metrics-v1", status="queued")

        initial_chunks = [
            StoredChunkInput(
                id="c-old",
                text="legacy alpha metric value 10",
                location_label="Row 2",
            )
        ]
        initial_table = StoredTableInput(
            columns=["name", "value"],
            numeric_columns=["value"],
            rows=[(2, {"name": "alpha", "value": "10"})],
        )
        updated = store.replace_document_content(
            "ws-atomic", str(doc["id"]), initial_chunks, initial_table
        )
        assert updated is not None
        assert updated["status"] == "ready"
        assert updated["chunk_count"] == 1
        assert updated["table_row_count"] == 1

        new_chunks = [
            StoredChunkInput(
                id="c-new-1", text="revised beta metric 42", location_label="Rows 2-3"
            ),
            StoredChunkInput(
                id="c-new-2", text="revised gamma metric 84", location_label="Rows 2-3"
            ),
        ]
        new_table = StoredTableInput(
            columns=["name", "value"],
            numeric_columns=["value"],
            rows=[
                (2, {"name": "beta", "value": "42"}),
                (3, {"name": "gamma", "value": "84"}),
            ],
        )
        replaced = store.replace_document_content(
            "ws-atomic", str(doc["id"]), new_chunks, new_table
        )
        assert replaced is not None
        assert replaced["chunk_count"] == 2
        assert replaced["table_row_count"] == 2

        assert store.search_chunks_fts("ws-atomic", "legacy alpha") == []
        assert len(store.search_chunks_fts("ws-atomic", "revised")) == 2
        rows = store.get_table_rows("ws-atomic", str(doc["id"]))
        assert [r["data"]["name"] for r in rows] == ["beta", "gamma"]

        # Non-existent document returns None without disturbing existing rows.
        assert store.replace_document_content("ws-atomic", "missing-id", new_chunks) is None
        assert _count_rows(db_path, "SELECT COUNT(*) FROM chunks", ()) == 2

    def test_recover_stuck_jobs(self, tmp_path: Path) -> None:
        store = WorkspaceStore(tmp_path / "platform.db")
        store.ensure_workspace("ws-rec")
        doc = _seed_doc(store, "ws-rec", "stuck.md", "stuck", status="queued")
        job = store.enqueue_job("ws-rec", str(doc["id"]))
        store.mark_job_started(str(job["id"]), "ws-rec", str(doc["id"]))

        assert store.get_document("ws-rec", str(doc["id"]))["status"] == "indexing"  # type: ignore[index]

        recovered = store.recover_stuck_jobs()
        assert (str(job["id"]), "ws-rec", str(doc["id"])) in recovered
        assert store.get_document("ws-rec", str(doc["id"]))["status"] == "queued"  # type: ignore[index]

    def test_cascade_delete_removes_all_related_records(self, tmp_path: Path) -> None:
        db_path = tmp_path / "platform.db"
        store = WorkspaceStore(db_path)
        store.ensure_workspace("ws-del")
        doc = _seed_doc(store, "ws-del", "report.csv", "del-content", status="queued")
        doc_id = str(doc["id"])

        store.enqueue_job("ws-del", doc_id)
        store.replace_document_content(
            "ws-del",
            doc_id,
            [
                StoredChunkInput(
                    id="c-del", text="unique cascade token xyzzy", location_label="Row 2"
                )
            ],
            StoredTableInput(
                columns=["item", "qty"],
                numeric_columns=["qty"],
                rows=[(2, {"item": "widget", "qty": "7"})],
            ),
        )

        deleted = store.delete_document("ws-del", doc_id)
        assert deleted is not None
        assert store.get_document("ws-del", doc_id) is None
        assert store.search_chunks_fts("ws-del", "xyzzy") == []

        for table in (
            "documents",
            "chunks",
            "chunks_fts",
            "table_schemas",
            "table_rows",
            "indexing_jobs",
        ):
            assert (
                _count_rows(
                    db_path, f"SELECT COUNT(*) FROM {table} WHERE workspace_id = ?", ("ws-del",)
                )
                == 0
            )


# ---------------------------------------------------------------------------
# parsers.py tests
# ---------------------------------------------------------------------------


class TestParsers:
    def test_markdown_atx_headings_and_line_ranges(self, tmp_path: Path) -> None:
        md_path = tmp_path / "guide.md"
        md_path.write_text(
            "\n".join(
                [
                    "# Overview",
                    "Intro paragraph.",
                    "",
                    "## Security",
                    "Encrypt data at rest.",
                    "Rotate keys every 90 days.",
                    "",
                    "## Billing",
                    "Invoices are issued monthly.",
                ]
            ),
            encoding="utf-8",
        )
        result = parse_document(
            md_path,
            workspace_id="ws-1",
            document_id="doc-md",
            filename="guide.md",
            file_format="md",
        )
        assert len(result.chunks) == 3
        c0, c1, c2 = result.chunks
        assert c0.heading_path == "Overview"
        assert c0.metadata == {"line_start": 1, "line_end": 3}
        assert c1.section == "Security"
        assert c1.heading_path == "Overview > Security"
        assert c1.metadata == {"line_start": 4, "line_end": 7}
        assert c1.location_label == "Section: Overview > Security (lines 4-7)"
        assert c2.heading_path == "Overview > Billing"
        assert c2.metadata == {"line_start": 8, "line_end": 9}

    def test_txt_headings_and_line_ranges(self, tmp_path: Path) -> None:
        txt_path = tmp_path / "notes.txt"
        txt_path.write_text(
            "\n".join(
                [
                    "INTRODUCTION",
                    "",
                    "Welcome to the workspace guide.",
                    "",
                    "1.1 Deployment Steps",
                    "",
                    "Run migrations before restarting workers.",
                ]
            ),
            encoding="utf-8",
        )
        result = parse_document(
            txt_path,
            workspace_id="ws-1",
            document_id="doc-txt",
            filename="notes.txt",
            file_format="txt",
        )
        assert len(result.chunks) == 2
        assert result.chunks[0].section == "INTRODUCTION"
        assert result.chunks[0].metadata == {"line_start": 1, "line_end": 4}
        assert result.chunks[1].section == "1.1 Deployment Steps"
        assert result.chunks[1].metadata == {"line_start": 5, "line_end": 7}
        assert "lines 5-7" in result.chunks[1].location_label

    def test_docx_headings_and_table(self, tmp_path: Path) -> None:
        docx_path = tmp_path / "arch.docx"
        _make_docx(docx_path)

        result = parse_document(
            docx_path,
            workspace_id="ws-1",
            document_id="doc-docx",
            filename="arch.docx",
            file_format="docx",
        )
        assert len(result.chunks) == 2
        assert result.chunks[0].heading_path == "Platform Architecture"
        assert "isolated workspaces" in result.chunks[0].text
        assert result.chunks[1].heading_path == "Platform Architecture > Service Tiers"
        assert "| Tier | Region | SLA |" in result.chunks[1].text
        assert "| Enterprise | US | 99.99% |" in result.chunks[1].text

    def test_csv_bom_numeric_detection_row_numbers_and_grouped_chunks(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "sales.csv"
        lines = ["region,amount,margin,note"]
        for i in range(1, 16):
            lines.append(f'EU-{i},"${i * 100:,}.50",{i}.5%,ok')
        csv_bytes = ("\ufeff" + "\n".join(lines) + "\n").encode("utf-8")
        csv_path.write_bytes(csv_bytes)

        result = parse_document(
            csv_path,
            workspace_id="ws-1",
            document_id="doc-csv",
            filename="sales.csv",
            file_format="csv",
        )
        assert result.table is not None
        assert result.table.columns == ["region", "amount", "margin", "note"]
        assert result.table.numeric_columns == ["amount", "margin"]
        assert len(result.table.rows) == 15
        assert result.table.rows[0][0] == 2
        assert result.table.rows[-1][0] == 16

        # Default rows_per_chunk=12 splits 15 rows into [2..13] and [14..16].
        assert len(result.chunks) == 2
        assert (result.chunks[0].row_start, result.chunks[0].row_end) == (2, 13)
        assert result.chunks[0].location_label == "Rows 2-13"
        assert (result.chunks[1].row_start, result.chunks[1].row_end) == (14, 16)
        assert result.chunks[1].location_label == "Rows 14-16"

    def test_multipage_pdf_via_pdftotext(self, tmp_path: Path) -> None:
        if shutil.which("pdftotext") is None:
            pytest.skip("pdftotext binary is not available on this host")

        pdf_path = tmp_path / "manual.pdf"
        pdf_path.write_bytes(
            _build_minimal_pdf(
                [
                    "Page one overview of retrieval pipeline.",
                    "Page two appendix with SLA commitments.",
                ]
            )
        )
        result = parse_document(
            pdf_path,
            workspace_id="ws-1",
            document_id="doc-pdf",
            filename="manual.pdf",
            file_format="pdf",
            pdf_parser="pdftotext",
        )
        assert len(result.chunks) == 2
        assert result.chunks[0].page == 1
        assert "retrieval pipeline" in result.chunks[0].text
        assert result.chunks[1].page == 2
        assert "SLA commitments" in result.chunks[1].text

    def test_multipage_pdf_falls_back_to_pypdf_without_pdftotext(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(shutil, "which", lambda _name: None)
        pdf_path = tmp_path / "manual.pdf"
        pdf_path.write_bytes(
            _build_minimal_pdf(
                [
                    "Page one overview of retrieval pipeline.",
                    "Page two appendix with SLA commitments.",
                ]
            )
        )
        result = parse_document(
            pdf_path,
            workspace_id="ws-1",
            document_id="doc-pdf-pypdf",
            filename="manual.pdf",
            file_format="pdf",
            pdf_parser="auto",
        )
        assert len(result.chunks) == 2
        assert result.chunks[0].page == 1
        assert "retrieval pipeline" in result.chunks[0].text
        assert result.chunks[1].page == 2
        assert "SLA commitments" in result.chunks[1].text

    def test_sanitize_filename_and_rejections(self) -> None:
        assert sanitize_filename("../../etc/passwd") == "passwd"
        assert sanitize_filename("dir\\sub\\my report:v1\x00.pdf") == "my report_v1.pdf"
        assert sanitize_filename("   ...   ") == "document.txt"

        with pytest.raises(UnsupportedFormatError, match="Unsupported file extension"):
            detect_format("malware.exe")

        with pytest.raises(UnsupportedFormatError, match="empty"):
            validate_file_bytes("txt", b"")

        with pytest.raises(UnsupportedFormatError, match="%PDF-"):
            validate_file_bytes("pdf", b"NOT_A_PDF")

        with pytest.raises(UnsupportedFormatError, match="DOCX"):
            validate_file_bytes("docx", b"NOT_A_ZIP")

        with pytest.raises(UnsupportedFormatError, match="NUL bytes"):
            validate_file_bytes("md", b"hello\x00world")


# ---------------------------------------------------------------------------
# WorkspaceIndexer tests
# ---------------------------------------------------------------------------


class TestWorkspaceIndexer:
    def test_save_and_enqueue_indexes_md_csv_docx_and_deduplicates(self, tmp_path: Path) -> None:
        settings = _make_settings(tmp_path)
        store = WorkspaceStore(settings.resolved_workspace_db_path)
        indexer = WorkspaceIndexer(settings=settings, store=store)
        try:
            docx_file = tmp_path / "source.docx"
            _make_docx(docx_file)
            md_bytes = b"# Runbook\nRestart the worker cleanly during maintenance windows.\n"
            csv_bytes = b"service,latency_ms\napi,42\nsearch,18\n"

            doc_md, dup_md = indexer.save_and_enqueue(
                workspace_id="alpha",
                filename="runbook.md",
                content=md_bytes,
            )
            doc_csv, dup_csv = indexer.save_and_enqueue(
                workspace_id="alpha",
                filename="metrics.csv",
                content=csv_bytes,
            )
            doc_docx, dup_docx = indexer.save_and_enqueue(
                workspace_id="alpha",
                filename="arch.docx",
                content=docx_file.read_bytes(),
            )
            assert (dup_md, dup_csv, dup_docx) == (False, False, False)

            dup_doc, is_dup = indexer.save_and_enqueue(
                workspace_id="alpha",
                filename="runbook-copy.md",
                content=md_bytes,
            )
            assert is_dup is True
            assert dup_doc["id"] == doc_md["id"]

            indexer.wait_until_idle(timeout=15.0)

            for doc in (doc_md, doc_csv, doc_docx):
                stored = store.get_document("alpha", str(doc["id"]))
                assert stored is not None
                assert stored["status"] == "ready"
                assert stored["chunk_count"] >= 1

            assert store.get_table_schema("alpha", str(doc_csv["id"])) is not None
            assert len(store.search_chunks_fts("alpha", "maintenance windows")) == 1
            assert len(store.search_chunks_fts("alpha", "isolated workspaces")) == 1
        finally:
            indexer.stop()

    def test_retry_after_failure_recovers_document(self, tmp_path: Path) -> None:
        settings = _make_settings(tmp_path)
        store = WorkspaceStore(settings.resolved_workspace_db_path)
        indexer = WorkspaceIndexer(settings=settings, store=store)
        try:
            doc, _ = indexer.save_and_enqueue(
                workspace_id="alpha",
                filename="broken.md",
                content=b"# Initial\nTemporary content before removal.\n",
                start_worker=False,
            )
            storage_path = Path(str(doc["storage_path"]))
            # Remove file on disk before starting worker so indexing fails cleanly.
            storage_path.unlink()

            indexer.start()
            indexer.wait_until_idle(timeout=15.0)

            failed = store.get_document("alpha", str(doc["id"]))
            assert failed is not None
            assert failed["status"] == "failed"
            assert failed["error_message"]

            # Restore file and enqueue retry.
            storage_path.parent.mkdir(parents=True, exist_ok=True)
            storage_path.write_text(
                "# Recovered\nRetry succeeded with fresh text.\n", encoding="utf-8"
            )

            retried = indexer.enqueue_retry("alpha", str(doc["id"]))
            assert retried is not None
            indexer.wait_until_idle(timeout=15.0)

            ready = store.get_document("alpha", str(doc["id"]))
            assert ready is not None
            assert ready["status"] == "ready"
            assert ready["error_message"] is None
            assert len(store.search_chunks_fts("alpha", "fresh text")) == 1
        finally:
            indexer.stop()

    def test_delete_document_cleans_db_fts_tables_and_disk(self, tmp_path: Path) -> None:
        settings = _make_settings(tmp_path)
        store = WorkspaceStore(settings.resolved_workspace_db_path)
        indexer = WorkspaceIndexer(settings=settings, store=store)
        try:
            doc, _ = indexer.save_and_enqueue(
                workspace_id="alpha",
                filename="ephemeral.csv",
                content=b"token,count\nquasar,9\n",
            )
            indexer.wait_until_idle(timeout=15.0)

            storage_path = Path(str(doc["storage_path"]))
            assert storage_path.is_file()
            assert len(store.search_chunks_fts("alpha", "quasar")) == 1

            removed = indexer.delete_document("alpha", str(doc["id"]))
            assert removed is not None
            assert not storage_path.exists()
            assert store.get_document("alpha", str(doc["id"])) is None
            assert store.search_chunks_fts("alpha", "quasar") == []
            assert store.get_table_rows("alpha", str(doc["id"])) == []
            assert store.list_document_chunks("alpha", str(doc["id"])) == []
        finally:
            indexer.stop()


# ---------------------------------------------------------------------------
# config.py tests
# ---------------------------------------------------------------------------


class TestConfigUploadsEnabled:
    def test_effective_uploads_enabled_defaults_and_vercel_override(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("VERCEL", raising=False)
        monkeypatch.delenv("RAG_UPLOADS_ENABLED", raising=False)

        local_cfg = Settings(_env_file=None)  # type: ignore[call-arg]
        assert local_cfg.effective_uploads_enabled is True
        assert local_cfg.effective_storage_dir == Path("data/storage")

        monkeypatch.setenv("VERCEL", "1")
        vercel_cfg = Settings(_env_file=None)  # type: ignore[call-arg]
        assert vercel_cfg.effective_uploads_enabled is False
        assert vercel_cfg.effective_storage_dir == Path("/tmp/agentic-rag-storage")
        assert vercel_cfg.resolved_workspace_db_path == Path("/tmp/agentic-rag-storage/platform.db")

        custom_storage = Path("/custom/storage")
        custom_cfg = Settings(_env_file=None, storage_dir=custom_storage)  # type: ignore[call-arg]
        assert custom_cfg.effective_storage_dir == custom_storage

        assert Settings(_env_file=None, uploads_enabled=True).effective_uploads_enabled is False  # type: ignore[call-arg]
        assert Settings(_env_file=None, uploads_enabled=False).effective_uploads_enabled is False  # type: ignore[call-arg]
