"""Tests for agentic_rag.ingest: URL validation, IDs, JSONL, Docling, Qdrant, CLI."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import types
import unittest
import uuid
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

from agentic_rag.embeddings import SparseVectorData
from agentic_rag.ingest import (
    DocumentChunk,
    ensure_collection,
    extract_chunks_from_pdf,
    load_chunks_jsonl,
    stable_chunk_id,
    upsert_chunks,
    validate_source_url,
    write_chunks_jsonl,
)
from agentic_rag.ingest import main as ingest_main


class _FakeDenseEmbedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(len(t)), 1.0, 0.5] for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return [float(len(query)), 1.0, 0.5]


class _FakeSparseEmbedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[SparseVectorData]:
        self.calls.append(list(texts))
        return [SparseVectorData(indices=[1, 7], values=[1.0, 0.25]) for _ in texts]

    def embed_query(self, query: str) -> SparseVectorData:
        return SparseVectorData(indices=[1], values=[1.0])


def _install_fake_qdrant(client: object) -> tuple[types.ModuleType, types.ModuleType]:
    qdrant_mod = types.ModuleType("qdrant_client")
    models_mod = types.ModuleType("qdrant_client.models")

    @dataclass
    class VectorParams:
        size: int
        distance: str

    @dataclass
    class SparseVectorParams:
        modifier: str

    @dataclass
    class SparseVector:
        indices: list[int]
        values: list[float]

    @dataclass
    class PointStruct:
        id: str
        vector: dict[str, object]
        payload: dict[str, object]

    class Distance:
        COSINE = "Cosine"

    class Modifier:
        IDF = "idf"

    class PayloadSchemaType:
        KEYWORD = "keyword"
        INTEGER = "integer"

    models_mod.VectorParams = VectorParams
    models_mod.SparseVectorParams = SparseVectorParams
    models_mod.SparseVector = SparseVector
    models_mod.PointStruct = PointStruct
    models_mod.Distance = Distance
    models_mod.Modifier = Modifier
    models_mod.PayloadSchemaType = PayloadSchemaType

    qdrant_mod.QdrantClient = lambda **kwargs: client
    qdrant_mod.models = models_mod
    return qdrant_mod, models_mod


class _FakeQdrantClient:
    def __init__(self, *, exists: bool = False) -> None:
        self.exists = exists
        self.created_collections: list[dict[str, object]] = []
        self.payload_indexes: list[dict[str, object]] = []
        self.upserts: list[dict[str, object]] = []

    def collection_exists(self, collection_name: str) -> bool:
        return self.exists

    def create_collection(self, **kwargs: object) -> None:
        self.created_collections.append(kwargs)

    def create_payload_index(self, **kwargs: object) -> None:
        self.payload_indexes.append(kwargs)

    def upsert(self, **kwargs: object) -> None:
        self.upserts.append(kwargs)


class TestUrlValidation(unittest.TestCase):
    def test_accepts_safe_relative_paths(self) -> None:
        cases = [
            ("/reports/acme-2024.pdf", "/reports/acme-2024.pdf"),
            ("/reports/acme-2024.pdf#page=12", "/reports/acme-2024.pdf#page=12"),
            ("reports/acme-2024.pdf", "reports/acme-2024.pdf"),
            ("docs/fy24/annual.pdf?v=2#page=3", "docs/fy24/annual.pdf?v=2#page=3"),
            ("  /reports/clean.pdf  ", "/reports/clean.pdf"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(validate_source_url(raw), expected)

    def test_accepts_and_normalizes_https_urls(self) -> None:
        self.assertEqual(
            validate_source_url("HTTPS://IR.Acme.Com/Reports/FY24.pdf#page=5"),
            "https://ir.acme.com/Reports/FY24.pdf#page=5",
        )
        self.assertEqual(
            validate_source_url("https://ir.acme.com:8443/FY24.pdf?dl=1"),
            "https://ir.acme.com:8443/FY24.pdf?dl=1",
        )

    def test_rejects_unsafe_urls_and_traversal(self) -> None:
        bad_urls = [
            "",
            "   ",
            "http://example.com/annual.pdf",
            "javascript:alert(1)",
            "data:text/html,<script>alert(1)</script>",
            "file:///etc/passwd",
            "ftp://example.com/annual.pdf",
            "vbscript:msgbox(1)",
            "//evil.com/annual.pdf",
            "///evil.com/annual.pdf",
            "/\\evil.com/annual.pdf",
            "reports\\secret.pdf",
            "../secret.pdf",
            "/reports/../../etc/passwd",
            "/reports/%2e%2e/secret.pdf",
            "/reports/%252e%252e/secret.pdf",
            "https://example.com/a/../b.pdf",
            "/%2f/evil.com/a.pdf",
            "https://user:pass@example.com/a.pdf",
            "https:///no-host.pdf",
            "/bad\x00.pdf",
            "/bad\n.pdf",
            "#page=2",
            "?v=1",
            "C:/Windows/win.ini",
        ]
        for raw in bad_urls:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                validate_source_url(raw)


class TestStableChunkId(unittest.TestCase):
    def test_returns_deterministic_valid_uuid(self) -> None:
        first = stable_chunk_id(
            company="Acme Corp",
            year=2024,
            page=12,
            title="MD&A Overview",
            text="Operating margin expanded to 18.4%.",
            url="/reports/acme-2024.pdf#page=12",
        )
        second = stable_chunk_id(
            company="  acme   corp ",
            year=2024,
            page=12,
            title="  MD&A   Overview ",
            text="Operating   margin expanded\nto 18.4%.",
            url="/reports/acme-2024.pdf#page=12",
        )
        self.assertEqual(first, second)
        parsed = uuid.UUID(first)
        self.assertEqual(str(parsed), first)

    def test_changes_when_any_field_changes(self) -> None:
        base = dict(
            company="Acme Corp",
            year=2024,
            page=12,
            title="MD&A",
            text="Revenue was $100M.",
            url="/reports/acme-2024.pdf#page=12",
        )
        base_id = stable_chunk_id(**base)
        variants = [
            {"company": "Beta Inc"},
            {"year": 2023},
            {"page": 13},
            {"title": "Risk Factors"},
            {"text": "Revenue was $101M."},
            {"url": "/reports/acme-2024.pdf#page=13"},
        ]
        for override in variants:
            with self.subTest(override=override):
                candidate = {**base, **override}
                self.assertNotEqual(stable_chunk_id(**candidate), base_id)

    def test_rejects_unsafe_url(self) -> None:
        with self.assertRaises(ValueError):
            stable_chunk_id(
                company="Acme Corp",
                year=2024,
                page=1,
                title="Title",
                text="Text",
                url="http://insecure.example.com/a.pdf",
            )


class TestJsonlIO(unittest.TestCase):
    def test_round_trips_exact_schema_keys(self) -> None:
        chunk = DocumentChunk(
            company="Acme Corp",
            year=2024,
            page=7,
            title="Revenue Summary",
            text="Total revenue reached $4.2 billion.",
            url="/reports/acme-2024.pdf#page=7",
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "chunks.jsonl"
            write_chunks_jsonl([chunk], path)
            raw_line = path.read_text(encoding="utf-8").strip()
            self.assertEqual(
                set(json.loads(raw_line).keys()),
                {"company", "year", "page", "title", "text", "url"},
            )
            loaded = load_chunks_jsonl(path)
            self.assertEqual(loaded, [chunk])

    def test_rejects_malformed_jsonl_with_line_number(self) -> None:
        bad_lines = [
            "{not json",
            json.dumps(
                {
                    "company": "Acme",
                    "year": True,
                    "page": 1,
                    "title": "T",
                    "text": "X",
                    "url": "/a.pdf",
                }
            ),
            json.dumps(
                {
                    "company": "Acme",
                    "year": 2024,
                    "page": 0,
                    "title": "T",
                    "text": "X",
                    "url": "/a.pdf",
                }
            ),
            json.dumps(
                {
                    "company": "Acme",
                    "year": 2024,
                    "page": 1,
                    "title": "T",
                    "text": "X",
                    "url": "javascript:alert(1)",
                }
            ),
            json.dumps({"company": "Acme", "year": 2024}),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for line in bad_lines:
                with self.subTest(line=line):
                    path = Path(tmp) / "chunks.jsonl"
                    path.write_text(
                        json.dumps(
                            {
                                "company": "Acme",
                                "year": 2024,
                                "page": 1,
                                "title": "Valid",
                                "text": "Good row",
                                "url": "/a.pdf",
                            }
                        )
                        + "\n"
                        + line
                        + "\n",
                        encoding="utf-8",
                    )
                    with self.assertRaisesRegex(ValueError, r":2:"):
                        load_chunks_jsonl(path)


class TestDoclingExtraction(unittest.TestCase):
    def test_raises_helpful_error_when_docling_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "report.pdf"
            pdf_path.write_bytes(b"%PDF-1.4")
            with (
                mock.patch.dict(
                    sys.modules,
                    {"docling": None, "docling.document_converter": None},
                ),
                self.assertRaisesRegex(ImportError, r"docling"),
            ):
                extract_chunks_from_pdf(
                    pdf_path,
                    company="Acme Corp",
                    year=2024,
                    source_url="/reports/acme-2024.pdf",
                )

    def test_extracts_provenance_layout_titles_tables_and_dedups(self) -> None:
        @dataclass
        class Prov:
            page_no: int

        @dataclass
        class FakeItem:
            label: str
            text: str
            prov: list[Prov]
            markdown: str | None = None

            def export_to_markdown(self, doc: object = None) -> str:
                assert self.markdown is not None
                return self.markdown

        long_prose = " ".join(f"word{i}" for i in range(60))
        items = [
            FakeItem(label="section_header", text="Financial Highlights", prov=[Prov(3)]),
            FakeItem(label="text", text=long_prose, prov=[Prov(3)]),
            FakeItem(label="text", text="Repeated footer.", prov=[Prov(3)]),
            FakeItem(label="text", text="Repeated footer.", prov=[Prov(3)]),
            FakeItem(
                label="table",
                text="",
                prov=[Prov(4)],
                markdown="| Metric | FY24 |\n| --- | --- |\n| Revenue | $4.2B |",
            ),
        ]

        class FakeDoc:
            def iterate_items(self) -> list[tuple[FakeItem, int]]:
                return [(item, 1) for item in items]

        class FakeResult:
            document = FakeDoc()

        class FakeConverter:
            def convert(self, path: str | Path) -> FakeResult:
                return FakeResult()

        docling_mod = types.ModuleType("docling")
        converter_mod = types.ModuleType("docling.document_converter")
        converter_mod.DocumentConverter = FakeConverter

        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "report.pdf"
            pdf_path.write_bytes(b"%PDF-1.4")
            with mock.patch.dict(
                sys.modules,
                {"docling": docling_mod, "docling.document_converter": converter_mod},
            ):
                chunks = extract_chunks_from_pdf(
                    pdf_path,
                    company="Acme Corp",
                    year=2024,
                    source_url="/reports/acme-2024.pdf",
                    max_chars=180,
                    overlap_chars=30,
                )

        # Long prose splits into >= 2 chunks, duplicate footer kept once, table kept intact.
        table_chunks = [c for c in chunks if "| Revenue | $4.2B |" in c.text]
        self.assertEqual(len(table_chunks), 1)
        self.assertEqual(table_chunks[0].page, 4)
        self.assertEqual(table_chunks[0].title, "Financial Highlights")
        self.assertEqual(table_chunks[0].url, "/reports/acme-2024.pdf#page=4")

        footer_chunks = [c for c in chunks if c.text == "Repeated footer."]
        self.assertEqual(len(footer_chunks), 1)

        prose_chunks = [c for c in chunks if "word0" in c.text or "word59" in c.text]
        self.assertGreaterEqual(len(prose_chunks), 2)
        self.assertTrue(all(c.page == 3 for c in prose_chunks))
        self.assertTrue(all(c.title == "Financial Highlights" for c in prose_chunks))
        self.assertTrue(all(c.url == "/reports/acme-2024.pdf#page=3" for c in prose_chunks))

    def test_prose_splitter_terminates_when_word_exceeds_overlap(self) -> None:
        from agentic_rag.ingest import _split_text

        long_token = "a" * 35
        pieces = _split_text(f"{long_token} bbbbbbbbbbbbbbbbbbbb", max_chars=50, overlap_chars=20)
        self.assertEqual(pieces, [long_token, "bbbbbbbbbbbbbbbbbbbb"])


class TestQdrantIngest(unittest.TestCase):
    def test_ensure_collection_creates_dense_sparse_and_indexes(self) -> None:
        client = _FakeQdrantClient(exists=False)
        qdrant_mod, models_mod = _install_fake_qdrant(client)
        with mock.patch.dict(
            sys.modules,
            {"qdrant_client": qdrant_mod, "qdrant_client.models": models_mod},
        ):
            ensure_collection(client, "annual_reports", vector_size=384)

        self.assertEqual(len(client.created_collections), 1)
        created = client.created_collections[0]
        self.assertEqual(created["collection_name"], "annual_reports")
        self.assertEqual(created["vectors_config"]["dense"].size, 384)
        self.assertEqual(created["sparse_vectors_config"]["sparse"].modifier, "idf")
        indexed_keys = {call["field_name"] for call in client.payload_indexes}
        self.assertEqual(indexed_keys, {"company", "year"})

    def test_ensure_collection_skips_when_existing(self) -> None:
        client = _FakeQdrantClient(exists=True)
        qdrant_mod, models_mod = _install_fake_qdrant(client)
        with mock.patch.dict(
            sys.modules,
            {"qdrant_client": qdrant_mod, "qdrant_client.models": models_mod},
        ):
            ensure_collection(client, "annual_reports", vector_size=384)
        self.assertEqual(client.created_collections, [])

    def test_upsert_chunks_deduplicates_batches_and_uses_stable_ids(self) -> None:
        client = _FakeQdrantClient(exists=False)
        qdrant_mod, models_mod = _install_fake_qdrant(client)
        dense = _FakeDenseEmbedder()
        sparse = _FakeSparseEmbedder()

        c1 = DocumentChunk("Acme", 2024, 1, "Intro", "Revenue rose.", "/a.pdf#page=1")
        c1_dup = DocumentChunk("acme", 2024, 1, "Intro", "Revenue  rose.", "/a.pdf#page=1")
        c2 = DocumentChunk("Acme", 2024, 2, "Costs", "CapEx fell.", "/a.pdf#page=2")
        c3 = DocumentChunk("Beta", 2023, 5, "Debt", "Net debt dropped.", "/b.pdf#page=5")

        with mock.patch.dict(
            sys.modules,
            {"qdrant_client": qdrant_mod, "qdrant_client.models": models_mod},
        ):
            count = upsert_chunks(
                client,
                "annual_reports",
                [c1, c1_dup, c2, c3],
                dense_embedder=dense,
                sparse_embedder=sparse,
                batch_size=2,
            )

        self.assertEqual(count, 3)
        self.assertEqual(len(client.upserts), 2)
        all_points = [p for call in client.upserts for p in call["points"]]
        self.assertEqual(len(all_points), 3)
        self.assertEqual(all_points[0].id, c1.chunk_id)
        self.assertEqual(set(all_points[0].vector.keys()), {"dense", "sparse"})
        self.assertEqual(
            all_points[0].payload,
            {
                "company": "Acme",
                "year": 2024,
                "page": 1,
                "title": "Intro",
                "text": "Revenue rose.",
                "url": "/a.pdf#page=1",
                "chunk_id": c1.chunk_id,
            },
        )
        self.assertEqual(len(client.created_collections), 1)

    def test_upsert_raises_helpful_error_when_qdrant_missing(self) -> None:
        c1 = DocumentChunk("Acme", 2024, 1, "Intro", "Revenue rose.", "/a.pdf#page=1")
        with (
            mock.patch.dict(
                sys.modules,
                {"qdrant_client": None, "qdrant_client.models": None},
            ),
            self.assertRaisesRegex(ImportError, r"qdrant-client"),
        ):
            upsert_chunks(
                object(),
                "annual_reports",
                [c1],
                dense_embedder=_FakeDenseEmbedder(),
                sparse_embedder=None,
            )


class TestIngestCLI(unittest.TestCase):
    def test_cli_validates_deduplicates_and_writes_jsonl_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_path = Path(tmp) / "raw.jsonl"
            out_path = Path(tmp) / "clean" / "chunks.jsonl"
            row = {
                "company": "Acme",
                "year": 2024,
                "page": 1,
                "title": "Overview",
                "text": "Margins expanded 200 bps.",
                "url": "/reports/acme-2024.pdf#page=1",
            }
            raw_path.write_text(
                json.dumps(row) + "\n" + json.dumps(row) + "\n",
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = ingest_main(["--input-jsonl", str(raw_path), "--output-jsonl", str(out_path)])
            self.assertEqual(rc, 0)
            summary = json.loads(buf.getvalue())
            self.assertEqual(summary["chunks"], 1)
            self.assertEqual(summary["deduplicated"], 1)
            loaded = load_chunks_jsonl(out_path)
            self.assertEqual(len(loaded), 1)

    def test_cli_rejects_missing_output_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_path = Path(tmp) / "raw.jsonl"
            raw_path.write_text("", encoding="utf-8")
            with self.assertRaises(SystemExit) as ctx:
                ingest_main(["--input-jsonl", str(raw_path)])
            self.assertNotEqual(ctx.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
