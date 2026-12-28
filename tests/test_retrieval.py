"""Tests for agentic_rag.embeddings, retrieval, and benchmark."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from dataclasses import dataclass, fields
from pathlib import Path
from unittest import mock

from agentic_rag.benchmark import (
    EvalCase,
    compare_modes,
    evaluate_searcher,
    format_benchmark_report,
    hit_at_k,
    load_eval_cases_jsonl,
    reciprocal_rank,
)
from agentic_rag.benchmark import main as benchmark_main
from agentic_rag.embeddings import (
    FastEmbedDenseEmbedder,
    FastEmbedReranker,
    FastEmbedSparseEmbedder,
    SparseVectorData,
)
from agentic_rag.ingest import DocumentChunk, write_chunks_jsonl
from agentic_rag.retrieval import (
    DemoSearcher,
    QdrantSearcher,
    SearchHit,
    build_searcher,
)


@dataclass
class _Settings:
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_collection: str = "annual_reports"
    retrieval_mode: str = "demo"
    rerank: bool = False
    demo_data_dir: Path = Path(".")
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "BAAI/bge-reranker-base"


def _sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            company="Acme Corp",
            year=2024,
            page=12,
            title="Operating Margin Expansion",
            text="Acme Corp operating margin expansion reached 18.4% in FY24.",
            url="/reports/acme-2024.pdf#page=12",
        ),
        DocumentChunk(
            company="Acme Corp",
            year=2024,
            page=19,
            title="Capital Allocation",
            text="Total revenue rose to $4.2 billion and dividend payouts increased.",
            url="/reports/acme-2024.pdf#page=19",
        ),
        DocumentChunk(
            company="Acme Corp",
            year=2023,
            page=8,
            title="FY23 Revenue Review",
            text="Revenue was $3.8 billion with stable supply chain operations.",
            url="/reports/acme-2023.pdf#page=8",
        ),
        DocumentChunk(
            company="Beta Inc",
            year=2024,
            page=5,
            title="Debt Reduction",
            text="Beta Inc reduced net debt by $500 million while growing revenue.",
            url="https://ir.beta.example/annual-2024.pdf#page=5",
        ),
    ]


def _install_fake_qdrant_models() -> tuple[types.ModuleType, types.ModuleType]:
    qdrant_mod = types.ModuleType("qdrant_client")
    models_mod = types.ModuleType("qdrant_client.models")

    @dataclass
    class MatchValue:
        value: object

    @dataclass
    class FieldCondition:
        key: str
        match: MatchValue

    @dataclass
    class Filter:
        must: list[FieldCondition]

    @dataclass
    class SparseVector:
        indices: list[int]
        values: list[float]

    @dataclass
    class Prefetch:
        query: object
        using: str
        filter: Filter | None = None
        limit: int = 10

    class Fusion:
        RRF = "rrf"

    @dataclass
    class FusionQuery:
        fusion: str

    models_mod.MatchValue = MatchValue
    models_mod.FieldCondition = FieldCondition
    models_mod.Filter = Filter
    models_mod.SparseVector = SparseVector
    models_mod.Prefetch = Prefetch
    models_mod.Fusion = Fusion
    models_mod.FusionQuery = FusionQuery
    qdrant_mod.models = models_mod
    qdrant_mod.QdrantClient = object
    return qdrant_mod, models_mod


@dataclass
class _FakePoint:
    score: float
    payload: dict[str, object]


@dataclass
class _FakeResponse:
    points: list[_FakePoint]


class _FakeQdrantClient:
    def __init__(self, points: list[_FakePoint]) -> None:
        self.points = points
        self.calls: list[dict[str, object]] = []

    def query_points(self, **kwargs: object) -> _FakeResponse:
        self.calls.append(kwargs)
        return _FakeResponse(points=self.points)


class _FakeDenseEmbedder:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return [0.25, 0.75]


class _FakeSparseEmbedder:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[SparseVectorData]:
        return [SparseVectorData(indices=[1], values=[1.0]) for _ in texts]

    def embed_query(self, query: str) -> SparseVectorData:
        self.queries.append(query)
        return SparseVectorData(indices=[3, 9], values=[1.5, 0.5])


class _FakeReranker:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.calls: list[tuple[str, list[str]]] = []

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        self.calls.append((query, list(documents)))
        return self.scores


class _StaticSearcher:
    def __init__(self, hits: list[SearchHit]) -> None:
        self._hits = hits

    def search(
        self,
        query: str,
        *,
        company: str | None = None,
        year: int | None = None,
        limit: int = 5,
    ) -> list[SearchHit]:
        return list(self._hits[:limit])


class TestLazyOptionalDependencies(unittest.TestCase):
    def test_optional_packages_not_imported_on_module_load(self) -> None:
        for mod_name in ("docling", "fastembed", "qdrant_client"):
            self.assertNotIn(mod_name, sys.modules)

    def test_fastembed_wrappers_fail_lazily_with_helpful_error(self) -> None:
        dense = FastEmbedDenseEmbedder("BAAI/bge-small-en-v1.5")
        sparse = FastEmbedSparseEmbedder("Qdrant/bm25")
        reranker = FastEmbedReranker("BAAI/bge-reranker-base")

        # Empty input must not attempt to import fastembed.
        self.assertEqual(dense.embed_documents([]), [])
        self.assertEqual(sparse.embed_documents([]), [])
        self.assertEqual(reranker.rerank("q", []), [])

        with mock.patch.dict(
            sys.modules,
            {"fastembed": None, "fastembed.rerank": None, "fastembed.rerank.cross_encoder": None},
        ):
            with self.assertRaisesRegex(ImportError, r"fastembed"):
                dense.embed_query("revenue")
            with self.assertRaisesRegex(ImportError, r"fastembed"):
                sparse.embed_query("revenue")
            with self.assertRaisesRegex(ImportError, r"fastembed"):
                reranker.rerank("revenue", ["doc"])


class TestSearchContractAndDemo(unittest.TestCase):
    def test_search_hit_has_exact_fields(self) -> None:
        self.assertEqual(
            [f.name for f in fields(SearchHit)],
            ["company", "year", "page", "title", "text", "url", "score"],
        )

    def test_build_searcher_validates_mode_and_qdrant_url(self) -> None:
        with self.assertRaisesRegex(ValueError, r"retrieval_mode"):
            build_searcher(_Settings(retrieval_mode="magic"))

        with self.assertRaisesRegex(ValueError, r"qdrant_url"):
            build_searcher(_Settings(retrieval_mode="dense", qdrant_url=None))

        with self.assertRaisesRegex(ValueError, r"qdrant_url"):
            build_searcher(_Settings(retrieval_mode="hybrid", qdrant_url="localhost:6333"))

        # Valid remote URL stays lazy and does not import qdrant_client / fastembed.
        searcher = build_searcher(
            _Settings(retrieval_mode="hybrid", qdrant_url="https://qdrant.example:6333")
        )
        self.assertIsInstance(searcher, QdrantSearcher)

    def test_demo_searcher_relevance_filters_determinism_and_abstention(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            demo_dir = Path(tmp)
            write_chunks_jsonl(_sample_chunks(), demo_dir / "chunks.jsonl")
            searcher = build_searcher(
                _Settings(retrieval_mode="demo", demo_data_dir=demo_dir, rerank=True)
            )
            self.assertIsInstance(searcher, DemoSearcher)

            hits_1 = searcher.search("operating margin expansion", limit=2)
            hits_2 = searcher.search("operating margin expansion", limit=2)
            self.assertEqual(hits_1, hits_2)
            self.assertEqual(len(hits_1), 1)
            self.assertEqual(hits_1[0].company, "Acme Corp")
            self.assertEqual(hits_1[0].page, 12)
            self.assertGreater(hits_1[0].score, 0.0)

            # Singular/plural match.
            plural_hits = searcher.search("revenues", limit=5)
            self.assertGreaterEqual(len(plural_hits), 2)

            # Single ubiquitous token still returns hits.
            revenue_hits = searcher.search("revenue", limit=5)
            self.assertEqual(len(revenue_hits), 3)

            # Metadata filters.
            filtered = searcher.search("revenue", company="acme corp", year=2023, limit=5)
            self.assertEqual(
                [(h.company, h.year, h.page) for h in filtered], [("Acme Corp", 2023, 8)]
            )

            # Abstention cases.
            for query in ("", "   ", "what is the of", "quantum teleportation unicorn"):
                with self.subTest(query=query):
                    self.assertEqual(searcher.search(query), [])

            # Query with only ubiquitous company token + unmatched terms abstains.
            # Write single-company corpus where "Acme" appears in every chunk.
            acme_only = [c for c in _sample_chunks() if c.company == "Acme Corp"]
            acme_dir = Path(tmp) / "acme"
            write_chunks_jsonl(acme_only, acme_dir / "chunks.jsonl")
            acme_searcher = DemoSearcher(acme_dir)
            self.assertEqual(acme_searcher.search("Acme banana spaceship"), [])

            # Limit validation.
            with self.assertRaises(ValueError):
                searcher.search("revenue", limit=0)


class TestQdrantSearcher(unittest.TestCase):
    def test_dense_mode_passes_metadata_filters_and_drops_unsafe_urls(self) -> None:
        qdrant_mod, models_mod = _install_fake_qdrant_models()
        points = [
            _FakePoint(
                score=0.91,
                payload={
                    "company": "Acme Corp",
                    "year": 2024,
                    "page": 12,
                    "title": "Operating Margin",
                    "text": "Margin expanded.",
                    "url": "/reports/acme-2024.pdf#page=12",
                },
            ),
            _FakePoint(
                score=0.99,
                payload={
                    "company": "Acme Corp",
                    "year": 2024,
                    "page": 1,
                    "title": "Poisoned",
                    "text": "Bad URL.",
                    "url": "javascript:alert(1)",
                },
            ),
        ]
        client = _FakeQdrantClient(points)
        dense = _FakeDenseEmbedder()
        searcher = QdrantSearcher(
            qdrant_url="https://qdrant.example:6333",
            qdrant_collection="annual_reports",
            mode="dense",
            rerank=False,
            client=client,
            dense_embedder=dense,
        )

        with mock.patch.dict(
            sys.modules,
            {"qdrant_client": qdrant_mod, "qdrant_client.models": models_mod},
        ):
            hits = searcher.search("margin", company="Acme Corp", year=2024, limit=3)

        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].page, 12)
        self.assertEqual(hits[0].score, 0.91)
        call = client.calls[0]
        self.assertEqual(call["using"], "dense")
        self.assertEqual(call["query"], [0.25, 0.75])
        self.assertEqual(call["limit"], 3)
        must = call["query_filter"].must
        self.assertEqual(
            [(c.key, c.match.value) for c in must], [("company", "Acme Corp"), ("year", 2024)]
        )

    def test_hybrid_mode_uses_rrf_prefetch_with_filters_and_reranking(self) -> None:
        qdrant_mod, models_mod = _install_fake_qdrant_models()
        points = [
            _FakePoint(
                score=0.40,
                payload={
                    "company": "Acme Corp",
                    "year": 2024,
                    "page": 2,
                    "title": "Low RRF",
                    "text": "Exact answer on page 2.",
                    "url": "/reports/acme-2024.pdf#page=2",
                },
            ),
            _FakePoint(
                score=0.80,
                payload={
                    "company": "Acme Corp",
                    "year": 2024,
                    "page": 1,
                    "title": "High RRF",
                    "text": "Generic intro on page 1.",
                    "url": "/reports/acme-2024.pdf#page=1",
                },
            ),
        ]
        client = _FakeQdrantClient(points)
        dense = _FakeDenseEmbedder()
        sparse = _FakeSparseEmbedder()
        reranker = _FakeReranker([0.95, 0.12])
        searcher = QdrantSearcher(
            qdrant_url="https://qdrant.example:6333",
            qdrant_collection="annual_reports",
            mode="hybrid",
            rerank=True,
            client=client,
            dense_embedder=dense,
            sparse_embedder=sparse,
            reranker=reranker,
        )

        with mock.patch.dict(
            sys.modules,
            {"qdrant_client": qdrant_mod, "qdrant_client.models": models_mod},
        ):
            hits = searcher.search("exact answer", company="Acme Corp", year=2024, limit=1)

        call = client.calls[0]
        self.assertEqual(call["query"].fusion, "rrf")
        self.assertEqual(call["limit"], 20)  # over-fetched for reranking
        prefetch = call["prefetch"]
        self.assertEqual([p.using for p in prefetch], ["dense", "sparse"])
        self.assertEqual(prefetch[1].query.indices, [3, 9])
        for p in prefetch:
            self.assertEqual(
                [(c.key, c.match.value) for c in p.filter.must],
                [("company", "Acme Corp"), ("year", 2024)],
            )

        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].page, 2)
        self.assertEqual(hits[0].score, 0.95)
        self.assertEqual(len(reranker.calls), 1)

    def test_empty_query_abstains_without_calling_backend_and_bool_year_rejected(self) -> None:
        client = _FakeQdrantClient([])
        dense = _FakeDenseEmbedder()
        searcher = QdrantSearcher(
            qdrant_url="https://qdrant.example:6333",
            qdrant_collection="annual_reports",
            mode="dense",
            client=client,
            dense_embedder=dense,
        )
        self.assertEqual(searcher.search("   "), [])
        self.assertEqual(client.calls, [])
        self.assertEqual(dense.queries, [])

        with self.assertRaises(ValueError):
            searcher.search("revenue", year=True)


class TestBenchmark(unittest.TestCase):
    def test_hit_at_k_mrr_and_compare_modes(self) -> None:
        chunks = _sample_chunks()
        h1 = SearchHit(
            chunks[0].company,
            chunks[0].year,
            chunks[0].page,
            chunks[0].title,
            chunks[0].text,
            chunks[0].url,
            0.9,
        )
        h2 = SearchHit(
            chunks[1].company,
            chunks[1].year,
            chunks[1].page,
            chunks[1].title,
            chunks[1].text,
            chunks[1].url,
            0.8,
        )
        h3 = SearchHit(
            chunks[2].company,
            chunks[2].year,
            chunks[2].page,
            chunks[2].title,
            chunks[2].text,
            chunks[2].url,
            0.7,
        )

        case = EvalCase(query="margin expansion", relevant_ids=(chunks[0].chunk_id,))
        self.assertEqual(hit_at_k([h2, h3, h1], case, 2), 0.0)
        self.assertEqual(hit_at_k([h2, h3, h1], case, 3), 1.0)
        self.assertAlmostEqual(reciprocal_rank([h2, h3, h1], case, 3), 1.0 / 3.0)
        self.assertEqual(reciprocal_rank([h2, h3, h1], case, 2), 0.0)

        results = compare_modes(
            {
                "dense": _StaticSearcher([h2, h3, h1]),
                "hybrid": _StaticSearcher([h2, h1, h3]),
                "hybrid_rerank": _StaticSearcher([h1, h2, h3]),
            },
            [case],
            k=2,
        )
        self.assertEqual(results["dense"].hit_at_k, 0.0)
        self.assertEqual(results["dense"].mrr, 0.0)
        self.assertEqual(results["hybrid"].hit_at_k, 1.0)
        self.assertAlmostEqual(results["hybrid"].mrr, 0.5)
        self.assertEqual(results["hybrid_rerank"].hit_at_k, 1.0)
        self.assertAlmostEqual(results["hybrid_rerank"].mrr, 1.0)

        report = format_benchmark_report(results)
        self.assertIn("hybrid_rerank", report)
        self.assertIn("hit@2", report)

        # Single-searcher direct check.
        single = evaluate_searcher(_StaticSearcher([h1]), [case], k=1)
        self.assertEqual(single.hit_at_k, 1.0)
        self.assertEqual(single.mrr, 1.0)

    def test_benchmark_cli_demo_mode_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            demo_dir = Path(tmp) / "demo"
            chunks = _sample_chunks()
            write_chunks_jsonl(chunks, demo_dir / "chunks.jsonl")
            eval_path = Path(tmp) / "eval.jsonl"
            eval_path.write_text(
                json.dumps(
                    {
                        "query": "operating margin expansion",
                        "expected_pages": [{"company": "Acme Corp", "year": 2024, "page": 12}],
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "query": "net debt reduced",
                        "expected_urls": ["https://ir.beta.example/annual-2024.pdf#page=5"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            loaded_cases = load_eval_cases_jsonl(eval_path)
            self.assertEqual(len(loaded_cases), 2)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = benchmark_main(
                    [
                        "--eval-file",
                        str(eval_path),
                        "--modes",
                        "demo",
                        "--demo-data-dir",
                        str(demo_dir),
                        "--k",
                        "2",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["demo"]["hit_at_k"], 1.0)
            self.assertEqual(payload["demo"]["mrr"], 1.0)

    def test_eval_case_rejects_bool_in_expected_pages_and_missing_targets(self) -> None:
        with self.assertRaises(ValueError):
            EvalCase(query="margin")
        with self.assertRaises(ValueError):
            EvalCase(query="margin", expected_pages=(("Acme", True, 1),))
        with self.assertRaises(ValueError):
            EvalCase(query="margin", expected_pages=(("Acme", 2024, 0),))


if __name__ == "__main__":
    unittest.main()
