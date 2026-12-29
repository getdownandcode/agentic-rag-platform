"""Workspace-scoped hybrid (Qdrant + FTS5) retrieval with strict isolation and noise filtering."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import replace

from agentic_rag import semantic_vectors
from agentic_rag.indexer import QdrantWorkspaceIndex
from agentic_rag.workspace_store import WorkspaceChunkHit, WorkspaceStore

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_FILE_EXT_TOKENS = frozenset({"pdf", "docx", "md", "markdown", "txt", "csv"})
_RRF_K = 60
_MIN_QDRANT_SCORE = 0.28
_MIN_LOCAL_SCORE = 0.34

STOPWORDS = frozenset(
    {
        "a",
        "about",
        "according",
        "across",
        "all",
        "also",
        "am",
        "among",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "between",
        "both",
        "by",
        "can",
        "compare",
        "compared",
        "comparison",
        "could",
        "describe",
        "did",
        "do",
        "does",
        "explain",
        "find",
        "for",
        "from",
        "give",
        "had",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "list",
        "many",
        "may",
        "me",
        "mention",
        "mentioned",
        "mentions",
        "might",
        "more",
        "most",
        "much",
        "must",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "over",
        "please",
        "said",
        "say",
        "says",
        "shall",
        "should",
        "show",
        "some",
        "state",
        "stated",
        "states",
        "summarize",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "this",
        "those",
        "to",
        "under",
        "us",
        "versus",
        "vs",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)


def normalize_token(token: str) -> str:
    """Lightweight suffix normalizer so plurals and inflections align without external deps."""
    t = token.lower()
    if len(t) > 6 and t.endswith("ation"):
        return t[:-5]
    if len(t) > 5 and t.endswith("ing"):
        return t[:-3]
    if len(t) > 4 and t.endswith("ed"):
        return t[:-2]
    if len(t) > 4 and t.endswith("es"):
        return t[:-2]
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def extract_query_terms(query: str) -> list[str]:
    """Extract unique lowercase non-stopword query terms (length >= 2)."""
    seen: dict[str, None] = {}
    for tok in _TOKEN_RE.findall(query.lower()):
        if len(tok) < 2 or tok in STOPWORDS:
            continue
        seen[tok] = None
    return list(seen.keys())


def _term_overlap_count(query_terms: Sequence[str], text: str) -> int:
    if not query_terms:
        return 0
    raw_tokens = set(_TOKEN_RE.findall(text.lower()))
    norm_tokens = {normalize_token(tok) for tok in raw_tokens}
    matched = 0
    for term in query_terms:
        if term in raw_tokens or normalize_token(term) in norm_tokens:
            matched += 1
    return matched


def _is_lexical_match(query_terms: Sequence[str], hit: WorkspaceChunkHit) -> bool:
    body_text = f"{hit.text} {hit.heading_path or ''}"
    haystack = f"{body_text} {hit.filename}"
    overlap = _term_overlap_count(query_terms, haystack)
    total = len(query_terms)
    if total == 0:
        return False

    if overlap == 0:
        return False

    # Prevent filename extensions and exact filename tokens from inflating relevance.
    fn_tokens = set(_TOKEN_RE.findall(hit.filename.lower()))
    non_ext_terms = [t for t in query_terms if t not in _FILE_EXT_TOKENS]
    effective_terms = non_ext_terms or list(query_terms)
    eff_total = len(effective_terms)
    eff_overlap = _term_overlap_count(effective_terms, haystack)
    body_terms = [t for t in effective_terms if t not in fn_tokens]
    check_terms = body_terms or effective_terms
    body_overlap = _term_overlap_count(check_terms, body_text)

    if body_overlap == 0:
        return False
    if eff_total <= 2:
        return eff_overlap >= 1
    if eff_total == 3:
        return eff_overlap >= 2
    # Longer queries (4+ terms): guard against accidental matches on a lone
    # generic word plus a year/number or filename tokens, while still allowing
    # cross-doc questions whose topic words coincide with a short filename stem.
    non_digit_terms = [t for t in check_terms if not t.isdigit()]
    body_non_digit = _term_overlap_count(non_digit_terms, body_text)
    min_body = 2 if len(non_digit_terms) >= 2 else len(non_digit_terms)
    if body_non_digit < min_body:
        return False
    return eff_overlap >= 3 or (eff_overlap / eff_total) >= 0.5


def _diversify_hits(hits: Sequence[WorkspaceChunkHit], limit: int) -> list[WorkspaceChunkHit]:
    """Keep the top hit first while giving distinct matching documents representation."""
    if len(hits) <= 1 or limit <= 1:
        return list(hits[:limit])
    chosen: list[WorkspaceChunkHit] = []
    chosen_ids: set[str] = set()
    seen_docs: set[str] = set()
    for hit in hits:
        if hit.document_id in seen_docs:
            continue
        chosen.append(hit)
        chosen_ids.add(hit.chunk_id)
        seen_docs.add(hit.document_id)
        if len(chosen) >= limit:
            return chosen
    for hit in hits:
        if hit.chunk_id in chosen_ids:
            continue
        chosen.append(hit)
        chosen_ids.add(hit.chunk_id)
        if len(chosen) >= limit:
            break
    return chosen


class WorkspaceSearcher:
    """Hybrid search: FTS5 plus pretrained local vectors (or configured Qdrant)."""

    retrieval_mode = "hybrid"

    def __init__(
        self,
        store: WorkspaceStore,
        qdrant_index: QdrantWorkspaceIndex | None = None,
    ) -> None:
        self.store = store
        self.qdrant_index = qdrant_index

    def search(
        self,
        workspace_id: str,
        query: str,
        *,
        document_ids: Sequence[str] | None = None,
        limit: int = 8,
    ) -> list[WorkspaceChunkHit]:
        """Search ready chunks strictly scoped to workspace_id and optional document_ids."""
        if document_ids is not None and len(document_ids) == 0:
            return []
        safe_limit = max(1, min(int(limit), 50))
        query_terms = extract_query_terms(query)
        if not query_terms:
            return []

        allowed_doc_ids = set(document_ids) if document_ids is not None else None
        doc_list = list(document_ids) if document_ids is not None else None
        candidate_limit = max(safe_limit * 3, 24)

        fts_hits = self.store.search_chunks_fts(
            workspace_id,
            query,
            document_ids=doc_list,
            limit=candidate_limit,
        )
        fts_by_id: dict[str, WorkspaceChunkHit] = {}
        fts_rank: dict[str, int] = {}
        for rank, hit in enumerate(fts_hits, start=1):
            if hit.workspace_id != workspace_id:
                continue
            if allowed_doc_ids is not None and hit.document_id not in allowed_doc_ids:
                continue
            fts_by_id[hit.chunk_id] = hit
            fts_rank[hit.chunk_id] = rank

        vector_scores: dict[str, float] = {}
        vector_rank: dict[str, int] = {}
        vector_hits: dict[str, WorkspaceChunkHit] = {}
        vector_results = None
        model = semantic_vectors.MODEL
        min_score = _MIN_LOCAL_SCORE
        if self.qdrant_index is not None and self.qdrant_index.enabled:
            try:
                vector_results = self.qdrant_index.search(
                    workspace_id=workspace_id,
                    query=query,
                    document_ids=doc_list,
                    limit=candidate_limit,
                )
                if vector_results:
                    model = getattr(self.qdrant_index, "embedding_model", "qdrant")
                    min_score = _MIN_QDRANT_SCORE
            except Exception as exc:
                logger.warning(
                    "Qdrant unavailable; using bundled semantic encoder: %s", type(exc).__name__
                )
        if not vector_results:
            vector_results = self.store.search_chunks_semantic(
                workspace_id, " ".join(query_terms), document_ids=doc_list, limit=candidate_limit
            )

        matched = [(cid, score) for cid, score in vector_results if score >= min_score]
        if matched:
            hydrated = self.store.get_chunks_by_ids(workspace_id, [cid for cid, _ in matched])
            topic_supported = (
                semantic_vectors.topic_matcher(query_terms)
                if model == semantic_vectors.MODEL
                else None
            )
            for rank, (cid, score) in enumerate(matched, start=1):
                hit = hydrated.get(cid)
                if hit is None or hit.workspace_id != workspace_id:
                    continue
                if allowed_doc_ids is not None and hit.document_id not in allowed_doc_ids:
                    continue
                if topic_supported is not None and not topic_supported(
                    extract_query_terms(hit.text)
                ):
                    continue
                vector_hits[cid] = hit
                vector_scores[cid] = float(score)
                vector_rank[cid] = rank

        if not fts_by_id and not vector_hits:
            return []

        all_ids = set(fts_by_id) | set(vector_hits)
        scored: list[WorkspaceChunkHit] = []
        use_rrf = bool(fts_by_id and vector_hits)

        for cid in all_ids:
            hit = fts_by_id.get(cid) or vector_hits[cid]
            in_fts = cid in fts_rank
            vscore = vector_scores.get(cid)
            if vscore is None and not _is_lexical_match(query_terms, hit):
                continue

            if use_rrf:
                rrf = 0.0
                if in_fts:
                    rrf += 1.0 / (_RRF_K + fts_rank[cid])
                if cid in vector_rank:
                    rrf += 1.0 / (_RRF_K + vector_rank[cid])
                final_score = rrf
            elif in_fts:
                final_score = hit.score
            else:
                final_score = vscore or 0.0
            method = "lexical" if vscore is None else "hybrid" if in_fts else "semantic"
            retrieval = {"retrieval_method": method}
            if vscore is not None:
                retrieval.update(embedding_model=model, semantic_score=round(vscore, 6))
            scored.append(
                replace(hit, score=round(final_score, 6), metadata={**hit.metadata, **retrieval})
            )

        scored.sort(key=lambda h: (-h.score, h.document_id, h.page or 0, h.row_start or 0))
        return _diversify_hits(scored, safe_limit)
