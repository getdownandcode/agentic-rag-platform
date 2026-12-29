"""Workspace-scoped hybrid (Qdrant + FTS5) retrieval with strict isolation and noise filtering."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from agentic_rag.indexer import QdrantWorkspaceIndex
from agentic_rag.workspace_store import WorkspaceChunkHit, WorkspaceStore

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_FILE_EXT_TOKENS = frozenset({"pdf", "docx", "md", "markdown", "txt", "csv"})
_RRF_K = 60
_MIN_VECTOR_ONLY_SCORE = 0.28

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


def _is_relevant_hit(
    query_terms: Sequence[str],
    hit: WorkspaceChunkHit,
    *,
    in_fts: bool,
    vector_score: float | None,
) -> bool:
    body_text = f"{hit.text} {hit.heading_path or ''}"
    haystack = f"{body_text} {hit.filename}"
    overlap = _term_overlap_count(query_terms, haystack)
    total = len(query_terms)
    if total == 0:
        return False

    if not in_fts and vector_score is not None:
        return overlap >= 1 or vector_score >= _MIN_VECTOR_ONLY_SCORE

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


def _with_score(hit: WorkspaceChunkHit, score: float) -> WorkspaceChunkHit:
    return WorkspaceChunkHit(
        chunk_id=hit.chunk_id,
        workspace_id=hit.workspace_id,
        document_id=hit.document_id,
        filename=hit.filename,
        format=hit.format,
        text=hit.text,
        page=hit.page,
        section=hit.section,
        heading_path=hit.heading_path,
        row_start=hit.row_start,
        row_end=hit.row_end,
        location_label=hit.location_label,
        metadata=hit.metadata,
        source_url=hit.source_url,
        score=round(score, 6),
    )


class WorkspaceSearcher:
    """Strictly isolated workspace searcher combining optional Qdrant vectors with FTS5 BM25."""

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

        qdrant_scores: dict[str, float] = {}
        qdrant_rank: dict[str, int] = {}
        qdrant_hydrated: dict[str, WorkspaceChunkHit] = {}
        if self.qdrant_index is not None and self.qdrant_index.enabled:
            try:
                vector_results = self.qdrant_index.search(
                    workspace_id=workspace_id,
                    query=query,
                    document_ids=doc_list,
                    limit=candidate_limit,
                )
            except Exception as exc:
                logger.warning("Qdrant search failed; falling back to FTS5: %s", exc)
                vector_results = []
            if vector_results:
                ids = [cid for cid, _ in vector_results]
                hydrated = self.store.get_chunks_by_ids(workspace_id, ids)
                for rank, (cid, vscore) in enumerate(vector_results, start=1):
                    hit = hydrated.get(cid)
                    if hit is None:
                        continue
                    if hit.workspace_id != workspace_id:
                        continue
                    if allowed_doc_ids is not None and hit.document_id not in allowed_doc_ids:
                        continue
                    qdrant_hydrated[cid] = hit
                    qdrant_scores[cid] = float(vscore)
                    qdrant_rank[cid] = rank

        if not fts_by_id and not qdrant_hydrated:
            return []

        all_ids = set(fts_by_id) | set(qdrant_hydrated)
        scored: list[WorkspaceChunkHit] = []
        use_rrf = bool(fts_by_id and qdrant_hydrated)

        for cid in all_ids:
            hit = fts_by_id.get(cid) or qdrant_hydrated[cid]
            in_fts = cid in fts_rank
            vscore = qdrant_scores.get(cid)
            if not _is_relevant_hit(query_terms, hit, in_fts=in_fts, vector_score=vscore):
                continue

            if use_rrf:
                rrf = 0.0
                if in_fts:
                    rrf += 1.0 / (_RRF_K + fts_rank[cid])
                if cid in qdrant_rank:
                    rrf += 1.0 / (_RRF_K + qdrant_rank[cid])
                final_score = rrf
            elif in_fts:
                final_score = hit.score
            else:
                final_score = vscore or 0.0
            scored.append(_with_score(hit, final_score))

        scored.sort(key=lambda h: (-h.score, h.document_id, h.page or 0, h.row_start or 0))
        return _diversify_hits(scored, safe_limit)
