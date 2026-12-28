"""Retrieval benchmarking (hit@k and MRR) across demo, dense, hybrid, and reranking modes."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agentic_rag.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANK_MODEL,
    DEFAULT_SPARSE_MODEL,
)
from agentic_rag.ingest import stable_chunk_id, validate_source_url
from agentic_rag.retrieval import Searcher, SearchHit, build_searcher

_MODE_SPECS: dict[str, tuple[str, bool]] = {
    "demo": ("demo", False),
    "dense": ("dense", False),
    "hybrid": ("hybrid", False),
    "dense_rerank": ("dense", True),
    "hybrid_rerank": ("hybrid", True),
    "rerank": ("hybrid", True),
}


@dataclass(frozen=True, slots=True)
class EvalCase:
    """Ground-truth evaluation query with one or more relevance targets."""

    query: str
    company: str | None = None
    year: int | None = None
    relevant_ids: tuple[str, ...] = ()
    expected_pages: tuple[tuple[str, int, int], ...] = ()
    expected_urls: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError("EvalCase.query must be a non-empty string.")
        if self.year is not None and (
            isinstance(self.year, bool) or not isinstance(self.year, int)
        ):
            raise ValueError("EvalCase.year must be an integer or None.")
        if not (self.relevant_ids or self.expected_pages or self.expected_urls):
            raise ValueError(
                "EvalCase requires at least one relevance target: "
                "relevant_ids, expected_pages, or expected_urls."
            )
        object.__setattr__(self, "query", self.query.strip())
        normalized_pages: list[tuple[str, int, int]] = []
        for company, year, page in self.expected_pages:
            if not isinstance(company, str) or not company.strip():
                raise ValueError("expected_pages company must be a non-empty string.")
            if isinstance(year, bool) or not isinstance(year, int):
                raise ValueError(f"expected_pages year must be an integer, got {year!r}.")
            if isinstance(page, bool) or not isinstance(page, int) or page < 1:
                raise ValueError(f"expected_pages page must be an integer >= 1, got {page!r}.")
            normalized_pages.append((company.strip().casefold(), year, page))
        object.__setattr__(self, "expected_pages", tuple(normalized_pages))
        normalized_urls = tuple(validate_source_url(u) for u in self.expected_urls)
        object.__setattr__(self, "expected_urls", normalized_urls)


@dataclass(frozen=True, slots=True)
class BenchmarkMetrics:
    """Aggregated retrieval quality and latency metrics for a single mode."""

    mode: str
    num_queries: int
    k: int
    hit_at_k: float
    mrr: float
    latency_ms_avg: float


@dataclass(frozen=True, slots=True)
class _BenchmarkSettings:
    qdrant_url: str | None
    qdrant_api_key: str | None
    qdrant_collection: str
    retrieval_mode: str
    rerank: bool
    demo_data_dir: Path
    embedding_model: str
    sparse_model: str
    rerank_model: str


def is_hit_relevant(hit: SearchHit, case: EvalCase) -> bool:
    """Return True if a SearchHit matches any relevance target in EvalCase."""
    if case.relevant_ids:
        hit_id = stable_chunk_id(
            company=hit.company,
            year=hit.year,
            page=hit.page,
            title=hit.title,
            text=hit.text,
            url=hit.url,
        )
        if hit_id in case.relevant_ids:
            return True
    if case.expected_pages:
        if (hit.company.strip().casefold(), hit.year, hit.page) in case.expected_pages:
            return True
    if case.expected_urls:
        if validate_source_url(hit.url) in case.expected_urls:
            return True
    return False


def first_relevant_rank(hits: Sequence[SearchHit], case: EvalCase) -> int | None:
    """Return the 1-based rank of the first relevant hit, or None on a miss."""
    for rank, hit in enumerate(hits, start=1):
        if is_hit_relevant(hit, case):
            return rank
    return None


def hit_at_k(hits: Sequence[SearchHit], case: EvalCase, k: int) -> float:
    """Return 1.0 if a relevant hit appears in the top k results, else 0.0."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}.")
    rank = first_relevant_rank(hits, case)
    return 1.0 if rank is not None and rank <= k else 0.0


def reciprocal_rank(hits: Sequence[SearchHit], case: EvalCase, k: int | None = None) -> float:
    """Return 1/rank for the first relevant hit (optionally capped at k), else 0.0."""
    if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k < 1):
        raise ValueError(f"k must be an integer >= 1 or None, got {k!r}.")
    rank = first_relevant_rank(hits, case)
    if rank is None or (k is not None and rank > k):
        return 0.0
    return 1.0 / rank


def evaluate_searcher(
    searcher: Searcher,
    cases: Sequence[EvalCase],
    *,
    k: int = 5,
    mode: str = "custom",
) -> BenchmarkMetrics:
    """Evaluate a searcher across cases using hit@k, MRR, and average latency."""
    if not cases:
        raise ValueError("cases must not be empty.")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}.")

    total_hit = 0.0
    total_rr = 0.0
    total_ms = 0.0

    for case in cases:
        start = time.perf_counter()
        hits = searcher.search(
            case.query,
            company=case.company,
            year=case.year,
            limit=k,
        )
        total_ms += (time.perf_counter() - start) * 1000.0
        total_hit += hit_at_k(hits, case, k)
        total_rr += reciprocal_rank(hits, case, k)

    n = len(cases)
    return BenchmarkMetrics(
        mode=mode,
        num_queries=n,
        k=k,
        hit_at_k=round(total_hit / n, 6),
        mrr=round(total_rr / n, 6),
        latency_ms_avg=round(total_ms / n, 3),
    )


def compare_modes(
    searchers: Mapping[str, Searcher],
    cases: Sequence[EvalCase],
    *,
    k: int = 5,
) -> dict[str, BenchmarkMetrics]:
    """Run benchmark evaluation across named searchers (e.g. dense, hybrid, hybrid_rerank)."""
    if not searchers:
        raise ValueError("searchers mapping must not be empty.")
    return {
        mode: evaluate_searcher(searcher, cases, k=k, mode=mode)
        for mode, searcher in searchers.items()
    }


def format_benchmark_report(results: Mapping[str, BenchmarkMetrics]) -> str:
    """Format benchmark results as a readable markdown comparison table."""
    if not results:
        return "No benchmark results."
    k = next(iter(results.values())).k
    lines = [
        f"| mode | queries | hit@{k} | mrr | avg_latency_ms |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for metrics in results.values():
        lines.append(
            f"| {metrics.mode} | {metrics.num_queries} | {metrics.hit_at_k:.4f} | "
            f"{metrics.mrr:.4f} | {metrics.latency_ms_avg:.2f} |"
        )
    return "\n".join(lines)


def load_eval_cases_jsonl(path: Path) -> list[EvalCase]:
    """Load evaluation cases from a JSONL file."""
    eval_path = Path(path)
    cases: list[EvalCase] = []
    with eval_path.open("r", encoding="utf-8") as handle:
        for lineno, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{eval_path}:{lineno}: invalid JSON ({exc.msg})") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{eval_path}:{lineno}: expected a JSON object.")
            try:
                raw_pages = record.get("expected_pages") or []
                expected_pages = tuple((p["company"], p["year"], p["page"]) for p in raw_pages)
                case = EvalCase(
                    query=record.get("query", ""),
                    company=record.get("company"),
                    year=record.get("year"),
                    relevant_ids=tuple(record.get("relevant_ids") or ()),
                    expected_pages=expected_pages,
                    expected_urls=tuple(record.get("expected_urls") or ()),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{eval_path}:{lineno}: {exc}") from exc
            cases.append(case)
    return cases


def build_parser() -> argparse.ArgumentParser:
    """Build the benchmark CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m agentic_rag.benchmark",
        description="Benchmark retrieval modes (dense vs hybrid vs reranking) using hit@k and MRR.",
    )
    parser.add_argument(
        "--eval-file", type=Path, required=True, help="JSONL file of evaluation cases."
    )
    parser.add_argument("--k", type=int, default=5, help="Top-k cutoff for hit@k and MRR.")
    parser.add_argument("--warmup", action="store_true", help="Load models before timing queries.")
    parser.add_argument(
        "--modes",
        type=str,
        default="dense,hybrid,hybrid_rerank",
        help="Comma-separated modes: demo, dense, hybrid, dense_rerank, hybrid_rerank, rerank.",
    )
    parser.add_argument("--demo-data-dir", type=Path, default=Path("data/demo"))
    parser.add_argument("--qdrant-url", type=str, default=None)
    parser.add_argument(
        "--qdrant-api-key-env",
        type=str,
        default="QDRANT_API_KEY",
        help="Environment variable name holding the optional Qdrant API key.",
    )
    parser.add_argument("--collection", type=str, default="annual_reports")
    parser.add_argument("--embedding-model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--sparse-model", type=str, default=DEFAULT_SPARSE_MODEL)
    parser.add_argument("--rerank-model", type=str, default=DEFAULT_RERANK_MODEL)
    parser.add_argument(
        "--json", action="store_true", help="Emit JSON output instead of markdown table."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for retrieval mode benchmarking."""
    parser = build_parser()
    args = parser.parse_args(argv)

    mode_names = [m.strip().lower() for m in args.modes.split(",") if m.strip()]
    if not mode_names:
        parser.error("--modes must specify at least one mode.")
    unknown = [m for m in mode_names if m not in _MODE_SPECS]
    if unknown:
        parser.error(
            f"Unknown mode(s): {', '.join(unknown)}. Valid modes: {', '.join(sorted(_MODE_SPECS))}."
        )

    cases = load_eval_cases_jsonl(args.eval_file)
    api_key = os.environ.get(args.qdrant_api_key_env) if args.qdrant_api_key_env else None
    searchers: dict[str, Searcher] = {}

    for mode_name in mode_names:
        retrieval_mode, rerank = _MODE_SPECS[mode_name]
        settings = _BenchmarkSettings(
            qdrant_url=args.qdrant_url,
            qdrant_api_key=api_key,
            qdrant_collection=args.collection,
            retrieval_mode=retrieval_mode,
            rerank=rerank,
            demo_data_dir=args.demo_data_dir,
            embedding_model=args.embedding_model,
            sparse_model=args.sparse_model,
            rerank_model=args.rerank_model,
        )
        searchers[mode_name] = build_searcher(settings)

    if args.warmup and cases:
        sample = cases[0]
        for searcher in searchers.values():
            searcher.search(sample.query, company=sample.company, year=sample.year, limit=args.k)

    results = compare_modes(searchers, cases, k=args.k)
    if args.json:
        payload: dict[str, Any] = {mode: asdict(metrics) for mode, metrics in results.items()}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(format_benchmark_report(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
