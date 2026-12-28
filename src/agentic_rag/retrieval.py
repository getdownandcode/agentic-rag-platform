"""Retrieval interfaces, deterministic zero-network demo searcher, and lazy Qdrant searcher."""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from agentic_rag.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANK_MODEL,
    DEFAULT_SPARSE_MODEL,
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    DenseEmbedder,
    Reranker,
    SparseEmbedder,
    build_dense_embedder,
    build_reranker,
    build_sparse_embedder,
)
from agentic_rag.ingest import (
    DocumentChunk,
    build_qdrant_client,
    load_chunks_jsonl,
    validate_qdrant_url,
    validate_source_url,
)

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
    }
)


@dataclass(frozen=True, slots=True)
class SearchHit:
    """Single retrieved passage with provenance and relevance score."""

    company: str
    year: int
    page: int
    title: str
    text: str
    url: str
    score: float


@runtime_checkable
class RetrievalSettings(Protocol):
    """Duck-typed settings contract accepted by build_searcher(settings)."""

    qdrant_url: str | None
    qdrant_api_key: str | None
    qdrant_collection: str
    retrieval_mode: str
    rerank: bool
    demo_data_dir: Path
    embedding_model: str
    sparse_model: str
    rerank_model: str


@runtime_checkable
class Searcher(Protocol):
    """Common search interface returned by build_searcher."""

    def search(
        self,
        query: str,
        *,
        company: str | None = None,
        year: int | None = None,
        limit: int = 5,
    ) -> list[SearchHit]: ...


def _validate_search_args(*, year: int | None, limit: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError(f"limit must be an integer >= 1, got {limit!r}.")
    if year is not None and (isinstance(year, bool) or not isinstance(year, int)):
        raise ValueError(f"year must be an integer or None, got {year!r}.")


def _normalize_token(token: str) -> str:
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _tokenize(text: str) -> list[str]:
    return [
        normalized
        for raw in _TOKEN_RE.findall(text.casefold())
        if raw not in _STOPWORDS and (normalized := _normalize_token(raw)) not in _STOPWORDS
    ]


def _sort_key(hit: SearchHit) -> tuple[Any, ...]:
    return (-hit.score, hit.company, hit.year, hit.page, hit.title, hit.url, hit.text)


class DemoSearcher:
    """Zero-network deterministic BM25-like searcher over demo_data_dir/chunks.jsonl."""

    def __init__(
        self,
        demo_data_dir: Path | str,
        *,
        k1: float = 1.2,
        b: float = 0.75,
        min_score: float = 0.05,
    ) -> None:
        self._chunks_path = Path(demo_data_dir) / "chunks.jsonl"
        self._chunks: list[DocumentChunk] = load_chunks_jsonl(self._chunks_path)
        self._k1 = k1
        self._b = b
        self._min_score = min_score

        self._term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._doc_freqs: Counter[str] = Counter()

        for chunk in self._chunks:
            title_tokens = _tokenize(chunk.title)
            body_tokens = _tokenize(chunk.text)
            company_tokens = _tokenize(chunk.company)
            counts: Counter[str] = Counter()
            counts.update(company_tokens)
            counts.update(body_tokens)
            for token in title_tokens:
                counts[token] += 2
            self._term_freqs.append(counts)
            self._doc_lengths.append(sum(counts.values()))
            for token in counts:
                self._doc_freqs[token] += 1

        self._num_docs = len(self._chunks)
        self._avgdl = (sum(self._doc_lengths) / self._num_docs) if self._num_docs else 1.0

    def _idf(self, token: str) -> float:
        df = self._doc_freqs.get(token, 0)
        return math.log(1.0 + (self._num_docs - df + 0.5) / (df + 0.5))

    def search(
        self,
        query: str,
        *,
        company: str | None = None,
        year: int | None = None,
        limit: int = 5,
    ) -> list[SearchHit]:
        _validate_search_args(year=year, limit=limit)
        if not isinstance(query, str) or not query.strip() or self._num_docs == 0:
            return []

        query_tokens = [
            token
            for token in dict.fromkeys(_tokenize(query))
            if not re.fullmatch(r"(?:fy)?\d{2,4}", token)
        ]
        if not query_tokens:
            return []

        company_filter = company.strip().casefold() if company and company.strip() else None
        hits: list[SearchHit] = []

        for idx, chunk in enumerate(self._chunks):
            if company_filter is not None and chunk.company.casefold() != company_filter:
                continue
            if year is not None and chunk.year != year:
                continue

            counts = self._term_freqs[idx]
            matched = [token for token in query_tokens if counts.get(token, 0) > 0]
            if not matched:
                continue

            # Abstain on multi-term queries when only ubiquitous terms (df == N) match.
            if (
                len(query_tokens) >= 2
                and self._num_docs > 1
                and all(self._doc_freqs.get(token, 0) == self._num_docs for token in matched)
            ):
                continue

            doc_len = self._doc_lengths[idx]
            denom_norm = self._k1 * (1.0 - self._b + self._b * (doc_len / self._avgdl))
            score = 0.0
            for token in matched:
                tf = counts[token]
                score += self._idf(token) * ((tf * (self._k1 + 1.0)) / (tf + denom_norm))

            rounded = round(score, 6)
            if rounded < self._min_score:
                continue

            hits.append(
                SearchHit(
                    company=chunk.company,
                    year=chunk.year,
                    page=chunk.page,
                    title=chunk.title,
                    text=chunk.text,
                    url=chunk.url,
                    score=rounded,
                )
            )

        hits.sort(key=_sort_key)
        return hits[:limit]


def _build_qdrant_filter(*, company: str | None, year: int | None) -> Any | None:
    company_clean = company.strip() if company and company.strip() else None
    if company_clean is None and year is None:
        return None
    from qdrant_client import models

    conditions = []
    if company_clean is not None:
        conditions.append(
            models.FieldCondition(
                key="company",
                match=models.MatchValue(value=company_clean),
            )
        )
    if year is not None:
        conditions.append(
            models.FieldCondition(
                key="year",
                match=models.MatchValue(value=year),
            )
        )
    return models.Filter(must=conditions)


def _point_to_hit(point: Any) -> SearchHit | None:
    payload = getattr(point, "payload", None)
    if not isinstance(payload, dict):
        logger.warning("Skipping Qdrant point with missing payload.")
        return None
    try:
        safe_url = validate_source_url(str(payload["url"]))
        company = str(payload["company"]).strip()
        year = payload["year"]
        page = payload["page"]
        title = str(payload["title"]).strip()
        text = str(payload["text"]).strip()
        if (
            not company
            or not title
            or not text
            or isinstance(year, bool)
            or not isinstance(year, int)
            or isinstance(page, bool)
            or not isinstance(page, int)
            or page < 1
        ):
            raise ValueError("Invalid chunk payload field.")
        score = float(point.score)
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning("Skipping invalid or unsafe Qdrant search hit: %s", exc)
        return None

    return SearchHit(
        company=company,
        year=year,
        page=page,
        title=title,
        text=text,
        url=safe_url,
        score=score,
    )


class QdrantSearcher:
    """Lazy Qdrant searcher supporting dense, hybrid RRF, metadata filters, and BGE reranking."""

    def __init__(
        self,
        *,
        qdrant_url: str | None,
        qdrant_api_key: str | None = None,
        qdrant_collection: str,
        mode: Literal["dense", "hybrid"] = "hybrid",
        rerank: bool = False,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        sparse_model: str = DEFAULT_SPARSE_MODEL,
        rerank_model: str = DEFAULT_RERANK_MODEL,
        candidate_multiplier: int = 4,
        min_candidates: int = 20,
        client: Any | None = None,
        dense_embedder: DenseEmbedder | None = None,
        sparse_embedder: SparseEmbedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        if mode not in {"dense", "hybrid"}:
            raise ValueError(f"Unsupported Qdrant mode {mode!r}; expected 'dense' or 'hybrid'.")
        if not qdrant_collection or not qdrant_collection.strip():
            raise ValueError("qdrant_collection must be a non-empty string.")
        if client is None:
            validate_qdrant_url(qdrant_url)
        if candidate_multiplier < 1 or min_candidates < 1:
            raise ValueError("candidate_multiplier and min_candidates must be >= 1.")

        self._qdrant_url = qdrant_url.strip() if isinstance(qdrant_url, str) else None
        self._qdrant_api_key = qdrant_api_key
        self._collection = qdrant_collection.strip()
        self._mode = mode
        self._rerank = bool(rerank)
        self._embedding_model = embedding_model
        self._sparse_model = sparse_model
        self._rerank_model = rerank_model
        self._candidate_multiplier = candidate_multiplier
        self._min_candidates = min_candidates

        self._client = client
        self._dense_embedder = dense_embedder
        self._sparse_embedder = sparse_embedder
        self._reranker = reranker

    def _get_client(self) -> Any:
        if self._client is None:
            validated_url = validate_qdrant_url(self._qdrant_url)
            self._client = build_qdrant_client(validated_url, qdrant_api_key=self._qdrant_api_key)
        return self._client

    def _get_dense_embedder(self) -> DenseEmbedder:
        if self._dense_embedder is None:
            self._dense_embedder = build_dense_embedder(self._embedding_model)
        return self._dense_embedder

    def _get_sparse_embedder(self) -> SparseEmbedder:
        if self._sparse_embedder is None:
            self._sparse_embedder = build_sparse_embedder(self._sparse_model)
        return self._sparse_embedder

    def _get_reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = build_reranker(self._rerank_model)
        return self._reranker

    def search(
        self,
        query: str,
        *,
        company: str | None = None,
        year: int | None = None,
        limit: int = 5,
    ) -> list[SearchHit]:
        _validate_search_args(year=year, limit=limit)
        if not isinstance(query, str) or not query.strip():
            return []

        client = self._get_client()
        fetch_limit = (
            max(limit * self._candidate_multiplier, self._min_candidates) if self._rerank else limit
        )
        query_filter = _build_qdrant_filter(company=company, year=year)
        dense_vec = self._get_dense_embedder().embed_query(query)

        if self._mode == "dense":
            response = client.query_points(
                collection_name=self._collection,
                query=dense_vec,
                using=DENSE_VECTOR_NAME,
                query_filter=query_filter,
                limit=fetch_limit,
                with_payload=True,
            )
        else:
            from qdrant_client import models

            sparse_vec = self._get_sparse_embedder().embed_query(query)
            prefetch = [
                models.Prefetch(
                    query=dense_vec,
                    using=DENSE_VECTOR_NAME,
                    filter=query_filter,
                    limit=fetch_limit,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_vec.indices,
                        values=sparse_vec.values,
                    ),
                    using=SPARSE_VECTOR_NAME,
                    filter=query_filter,
                    limit=fetch_limit,
                ),
            ]
            response = client.query_points(
                collection_name=self._collection,
                prefetch=prefetch,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=fetch_limit,
                with_payload=True,
            )

        hits = [
            hit
            for point in getattr(response, "points", [])
            if (hit := _point_to_hit(point)) is not None
        ]

        if self._rerank and hits:
            documents = [f"{hit.title}\n{hit.text}" for hit in hits]
            rerank_scores = self._get_reranker().rerank(query, documents)
            if len(rerank_scores) != len(hits):
                raise RuntimeError(
                    f"Reranker returned {len(rerank_scores)} scores for {len(hits)} candidates."
                )
            hits = [
                SearchHit(
                    company=hit.company,
                    year=hit.year,
                    page=hit.page,
                    title=hit.title,
                    text=hit.text,
                    url=hit.url,
                    score=float(score),
                )
                for hit, score in zip(hits, rerank_scores, strict=True)
            ]

        hits.sort(key=_sort_key)
        return hits[:limit]


def build_searcher(settings: RetrievalSettings) -> Searcher:
    """Build the configured searcher ('demo', 'dense', or 'hybrid') without eager network I/O."""
    raw_mode = getattr(settings, "retrieval_mode", "")
    mode = raw_mode.strip().lower() if isinstance(raw_mode, str) else ""
    if mode == "demo":
        return DemoSearcher(demo_data_dir=Path(settings.demo_data_dir))
    if mode in {"dense", "hybrid"}:
        return QdrantSearcher(
            qdrant_url=settings.qdrant_url,
            qdrant_api_key=settings.qdrant_api_key,
            qdrant_collection=settings.qdrant_collection,
            mode=mode,  # type: ignore[arg-type]
            rerank=bool(settings.rerank),
            embedding_model=settings.embedding_model,
            sparse_model=settings.sparse_model,
            rerank_model=settings.rerank_model,
        )
    raise ValueError(
        f"Unsupported retrieval_mode: {raw_mode!r}. Expected 'demo', 'dense', or 'hybrid'."
    )
