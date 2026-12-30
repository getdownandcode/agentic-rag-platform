"""Workspace-scoped hybrid (Qdrant + FTS5) retrieval with strict isolation and noise filtering."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import replace
from difflib import SequenceMatcher

from agentic_rag import semantic_vectors
from agentic_rag.indexer import QdrantWorkspaceIndex
from agentic_rag.workspace_store import WorkspaceChunkHit, WorkspaceStore

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z](?:\+\+|#)(?![a-z0-9+#])|[a-z0-9]+")
_FILE_EXT_TOKENS = frozenset({"pdf", "docx", "md", "markdown", "txt", "csv"})
_RRF_K = 60
_MIN_QDRANT_SCORE = 0.28
_MIN_LOCAL_SCORE = 0.34
_NAMED_TARGET_RE = re.compile(r"\b(?i:of|for|from|about)\s+([A-Z][A-Za-z0-9]{3,})\s*[?!.]*$")
# A proper name modifying a concrete source subject is a literal anchor, not
# a synonym (e.g. a branch location or named membership tier).
_NAMED_SUBJECT_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9]{1,}(?:\s+[A-Z][A-Za-z0-9]{1,}){0,2})"
    r"\s+((?i:branch|campus|office|warehouse|site|location|plan|tier|package|pass|badge))\b"
)
_FOLLOWUP_START_RE = re.compile(
    r"^\s*(?:and\b|what about\b|how about\b|its\b|their\b)", re.IGNORECASE
)
_ANAPHORIC_PRONOUN_RE = re.compile(
    r"\b(?:it|It|its|Its|[Tt]hey|[Tt]heir|[Tt]hem|[Tt]hese|[Tt]hose)\b"
)
_DEMONSTRATIVE_REF_RE = re.compile(
    r"(?:^|\b(?:is|are|was|were|do|does|did|can|could|will|would|about|for|of|in|on|with|"
    r"explain|clarify|elaborate|include|includes|cover|covers|mean|means|apply|applies)\s+)"
    r"(?:this|that)\b",
    re.IGNORECASE,
)
_VAGUE_FOLLOWUP_RE = re.compile(
    r"^\s*(?:explain|clarify|elaborate|tell\s+me\s+more|more\s+details?)"
    r"(?:\s+(?:that|this|it|more|further))?\s*[?!.]*$",
    re.IGNORECASE,
)
_TOPIC_PREFIX_RE = re.compile(
    r"^\s*(?:what\s+(?:is|are|was|were)\s+(?:the\s+|an?\s+)?|"
    r"how\s+much\s+(?:is|are|does|do)\s+(?:the\s+|an?\s+)?|"
    r"(?:does|do|did|is|are|was|were|can|could|will|would)\s+(?:the\s+|an?\s+)?|"
    r"(?:tell\s+me\s+about|describe|explain|summarize)\s+(?:the\s+|an?\s+)?)",
    re.IGNORECASE,
)
# A short cost question with only financial and discourse terms refers to the
# previous topic, not a new named product or a different document.
_PRICE_REFERENCE_TERMS = frozenset(
    "price pricing cost costs fee fees expense expenses entire total overall "
    "come comes up amount pay paid charge charged charges add adds monthly "
    "annual annually yearly".split()
)
_PRICE_TERMS = frozenset(
    "price pricing cost costs fee fees expense expenses pay charge charges".split()
)
_PRICE_REFERENCE_RE = re.compile(
    r"\b(?:it|its|this|that|their|entire|total|overall|combined)\b", re.IGNORECASE
)


# Don't separate coordinates inside a quoted value or parenthesized list.
_CLAUSE_RE = re.compile(
    r'(?P<protected>"[^"]*"|\([^()]*\))'
    r"|(?P<separator>\s*;\s*|(?:\s*,\s*|\s+)(?:and|while|whereas|as well as)\s+|\s+&\s+)",
    re.IGNORECASE,
)
_MAX_CLAUSES = 4
_COMPARISON_RE = re.compile(r"^\s*compare\b|\b(?:comparison|versus|vs\.?)\b", re.IGNORECASE)
# Dependent benefit questions refer to the named subject immediately before them;
# the subject's identity stays in the retrieval query, while the original complete
# request remains available to the answer model.
_GENERIC_BENEFICIARY = (
    r"(?:i|we|you|they|(?:a |an |the )?(?:people|users?|customers?|company|companies|"
    r"business(?:es)?|teams?|members?|clients?))"
)
_BENEFIT_PREFIX_RE = re.compile(
    rf"^\s*what\s+(?:do|does|can|will|would)\s+{_GENERIC_BENEFICIARY}"
    r"\s+(?:get|receive|gain)\s+(?:by|with|from|in)\s+",
    re.IGNORECASE,
)
_BENEFIT_FOLLOWUP_RE = re.compile(
    rf"[,;?]\s*(?:and\s+)?what\s+(?:do|does|can|will|would)\s+{_GENERIC_BENEFICIARY}"
    r"\s+(?:get|receive|gain)\s+(?:by|with|from|in)\s+(?:it|this|that|them)"
    r"\s*[?!.]*\s*$",
    re.IGNORECASE,
)
_LOOKS_LIKE_RE = re.compile(r"\s+looks?\s+like\s*[?!.]*\s*$", re.IGNORECASE)
# Question scaffolding describes the desired measurement, not the named topic.
_MEASUREMENT_FRAME_RE = re.compile(
    r"\bhow\s+(?:long|soon|quickly|frequently|often)\b(?:\s+after\b)?",
    re.IGNORECASE,
)
_MEASUREMENT_SUBJECT_RE = re.compile(
    r"^\s*how\s+(?:long|soon|quickly|frequently|often)\s+(.+?)"
    r"(?:(?:\s+for\s+)|[,;?!.]*$)",
    re.IGNORECASE,
)
_EVIDENCE_UNIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}|\n(?=\|)")

# A possessive follow-up asks for another property of the preceding subject,
# rather than a new source. Keep the whole question, and check that a candidate
# independently supports the specifically requested property.
_DEPENDENT_PROPERTY_RE = re.compile(
    r"(?:[,;]|\band)\s+(?:its|their|his|her)\s+([^,;?]+)", re.IGNORECASE
)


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


_SPELLING_TOKEN_RE = re.compile(r"(?<![\w-])[a-z]{5,32}(?![\w-])")


def _near_spelling(word: str, vocabulary: set[str]) -> str | None:
    """Only accept a distinctive near-identical candidate, not a semantic guess."""
    threshold = 0.86 if len(word) < 8 else 0.76
    ranked = sorted(
        (
            (SequenceMatcher(None, word, candidate).ratio(), candidate)
            for candidate in vocabulary
            if candidate[0] == word[0] and abs(len(word) - len(candidate)) <= 2
        ),
        reverse=True,
    )
    if not ranked or ranked[0][0] < threshold:
        return None
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.08:
        return None
    return ranked[0][1]


def _named_subjects(text: str) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for name, kind in _NAMED_SUBJECT_RE.findall(text):
        words = name.split()
        while words and words[0].lower() in STOPWORDS:
            words.pop(0)
        if words:
            found.append((" ".join(words), kind))
    return list(dict.fromkeys(found))


def is_dependent_price_followup(question: str) -> bool:
    """Return True when question is a pure dependent price/cost reference."""
    price_terms = set(extract_query_terms(question))
    return (
        bool(_PRICE_REFERENCE_RE.search(question))
        and bool(price_terms & _PRICE_TERMS)
        and price_terms <= _PRICE_REFERENCE_TERMS
    )


def _is_elliptical_followup(question: str) -> bool:
    """Return True when question depends on anaphora or elliptical follow-up framing."""
    # Check only the leading clause for pronouns so intra-sentential anaphora
    # (e.g. "Which service ... and how much does it cost?") isn't misclassified.
    leading_clause = re.split(
        r"\s+(?:and|while|whereas|then)\s+|[,;]", question, maxsplit=1, flags=re.IGNORECASE
    )[0]
    return bool(
        _FOLLOWUP_START_RE.search(question)
        or is_dependent_price_followup(question)
        or _ANAPHORIC_PRONOUN_RE.search(leading_clause)
        or _DEMONSTRATIVE_REF_RE.search(leading_clause)
        or _VAGUE_FOLLOWUP_RE.match(question)
    )


def _extract_followup_topic(prior_question: str) -> str | None:
    """Extract a concise concrete topic phrase from a non-elliptical prior question."""
    prior = _named_subjects(prior_question)
    if len(prior) == 1:
        return f"{prior[0][0]} {prior[0][1]}"
    if len(prior) > 1 or _COMPARISON_RE.search(prior_question):
        return None
    topic = _focused_topic_query(prior_question)
    topic = _TOPIC_PREFIX_RE.sub("", topic).strip().rstrip("?!.")
    if (
        1 <= len(extract_query_terms(topic)) <= 6
        and not _COMPARISON_RE.search(topic)
        and not re.search(r"[;,?]|\b(?:and|or)\b", topic, re.I)
    ):
        return topic
    return None


def contextualize_named_followup(question: str, previous_question: str | None) -> str:
    """Keep a literal prior subject only for an explicitly dependent follow-up.

    Scope authorization belongs to ChatRequest; this only clarifies retrieval
    within that already validated scope. An explicitly new named subject wins.
    """
    if not previous_question:
        return question
    dependent_price = is_dependent_price_followup(question)
    if not (_FOLLOWUP_START_RE.search(question) or dependent_price):
        return question
    if _named_subjects(question) or _NAMED_TARGET_RE.search(question):
        return question
    prior = _named_subjects(previous_question)
    followup = re.sub(r"^\s*and\s+", "", question, flags=re.IGNORECASE)
    if len(prior) == 1:
        name, kind = prior[0]
        return f"for {name} {kind}, {followup}"
    if dependent_price and not prior:
        # Conversational lowercase subjects ("what is the enterprise of Acme
        # looks like") need not carry a typed noun such as "plan".
        topic = _focused_topic_query(previous_question)
        topic = re.sub(r"^\s*what\s+(?:is|are)\s+(?:the\s+)?", "", topic, flags=re.I)
        if (
            2 <= len(extract_query_terms(topic)) <= 6
            and not _COMPARISON_RE.search(topic)
            and not re.search(r"[;,?]|\b(?:and|or)\b", topic, re.I)
        ):
            return f"for {topic}, {followup}"
    return question


def contextualize_followup_from_history(question: str, prior_questions: Sequence[str]) -> str:
    """Walk backward through prior questions (newest to oldest) to resolve elliptical follow-ups.

    Standalone or unrelated questions, and questions that introduce an explicit
    named subject/target, are returned unchanged. When the immediately preceding
    turn was itself elliptical, walking backward recovers the concrete subject
    from the nearest informative prior turn.
    """
    if not prior_questions:
        return question
    if not _is_elliptical_followup(question):
        return question
    if _named_subjects(question) or _NAMED_TARGET_RE.search(question):
        return question

    followup = re.sub(r"^\s*and\s+", "", question.strip(), flags=re.IGNORECASE)
    for prior_q in reversed(prior_questions):
        cleaned = (prior_q or "").strip()
        if not cleaned or cleaned.casefold() == question.strip().casefold():
            continue
        rewritten = contextualize_named_followup(question, cleaned)
        if rewritten != question:
            return rewritten
        prior_named = _named_subjects(cleaned)
        if _is_elliptical_followup(cleaned) and not prior_named:
            # An intervening follow-up can introduce the newest aspect. Keep a
            # "what about X?" topic for elliptical follow-ups (e.g. "And the notice period?"),
            # while keeping "cover/include/about X" only for purely referential questions
            # so sibling questions like "And what about local taxes?" still reach the root.
            switch_aspect = re.fullmatch(
                r"\s*(?:and\s+)?(?:what|how)\s+about\s+(?:the\s+|an?\s+)?"
                r"([a-z][a-z0-9 -]{1,60})[?!.]*",
                cleaned,
                re.I,
            )
            cover_aspect = re.search(
                r"\b(?:cover|include|about)\s+(?:the\s+)?([a-z][a-z -]{1,60})[?!.]*$",
                cleaned,
                re.I,
            )
            referential = (
                _ANAPHORIC_PRONOUN_RE.search(question)
                or _DEMONSTRATIVE_REF_RE.search(question)
                or _VAGUE_FOLLOWUP_RE.match(question)
            )
            aspect = (
                switch_aspect
                if switch_aspect and (referential or _FOLLOWUP_START_RE.search(question))
                else (cover_aspect if cover_aspect and referential else None)
            )
            if aspect:
                topic = aspect[1].strip().rstrip("?!.")
                if extract_query_terms(topic):
                    return f"for {topic}, {followup}"
            continue
        if _COMPARISON_RE.search(cleaned) or len(prior_named) > 1:
            return question
        topic = _extract_followup_topic(cleaned)
        if topic:
            return f"for {topic}, {followup}"
        return question
    return question


def _focused_topic_query(query: str) -> str:
    """Remove generic benefit/appearance question frames, not actual subject words."""
    focused = _BENEFIT_FOLLOWUP_RE.sub("", query).strip()
    focused = _LOOKS_LIKE_RE.sub("", focused).strip()
    # The actor in "what do customers get with [product]" is request framing;
    # retain it in the original question for synthesis.
    focused = _BENEFIT_PREFIX_RE.sub("", focused).strip()
    return focused if extract_query_terms(focused) else query


def split_search_clauses(query: str) -> list[str]:
    """Bounded query expansion for natural multi-part questions.

    Short noun phrases are valid intents (e.g. "pricing and password recovery"),
    not just complete sentences beginning with what/how. Retain the full query
    as well because a conjunction may instead express one concept.
    """
    # In a comparison, "and" commonly joins attributes or the objects being
    # compared, not independent questions. Keep complete shared context.
    if _COMPARISON_RE.search(query):
        return [query]
    clauses: list[str] = []
    start = 0
    for match in _CLAUSE_RE.finditer(query):
        if match.group("separator") is None:
            continue
        clause = query[start : match.start()].strip()
        if extract_query_terms(clause):
            clauses.append(clause)
        start = match.end()
        if len(clauses) >= _MAX_CLAUSES - 1:
            break
    tail = query[start:].strip()
    if extract_query_terms(tail):
        clauses.append(tail)
    return clauses if len(clauses) > 1 else [query]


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

    def _correct_query(
        self, workspace_id: str, query: str, document_ids: Sequence[str] | None
    ) -> tuple[str, dict[str, str], set[str]]:
        # Never change known words, capitals, numbers, or identifier fragments.
        tokens = set(_SPELLING_TOKEN_RE.findall(query)) - STOPWORDS
        unknown = tokens - semantic_vectors.encoder().vocab.keys()
        if not unknown:
            return query, {}, set()
        vocabulary = self.store.scoped_vocabulary(workspace_id, document_ids)
        unknown -= vocabulary
        corrections = {
            token: match
            for token in sorted(unknown)[:4]
            if (match := _near_spelling(token, vocabulary))
        }
        return (
            _SPELLING_TOKEN_RE.sub(lambda m: corrections.get(m.group(), m.group()), query),
            corrections,
            unknown - corrections.keys(),
        )

    def _corroborate_dependent_property(
        self,
        workspace_id: str,
        query: str,
        main: Sequence[WorkspaceChunkHit],
        hits: list[WorkspaceChunkHit],
        document_ids: Sequence[str] | None,
        limit: int,
    ) -> list[WorkspaceChunkHit]:
        """Confirm one full-topic candidate through a separately named property.

        This is not a global threshold relaxation: the full query must already
        be strongly similar, and a property-only search must independently pass
        the normal relevance gates on the same chunk. Keep alternatives as
        candidates for the model, not proof for extractive fallback.
        """
        if not main or any(not h.metadata.get("semantic_rescue") for h in main):
            return hits[:limit]
        eligible = {
            h.chunk_id: h
            for h in main
            if h.metadata.get("semantic_score", 0) >= 0.50
            and h.metadata.get("semantic_concept_affinity", 0) >= 0.37
            and not h.metadata.get("subject_unconfirmed")
        }
        if not eligible:
            return hits[:limit]
        supported: set[str] = set()
        for property_query in _DEPENDENT_PROPERTY_RE.findall(query)[:3]:
            if len(extract_query_terms(property_query)) < 2:
                continue
            for hit in self._search_single(
                workspace_id, property_query, document_ids=document_ids, limit=max(4, limit)
            ):
                if not hit.metadata.get("semantic_rescue") and hit.chunk_id in eligible:
                    supported.add(hit.chunk_id)
        if not supported:
            return hits[:limit]
        # Original ranking breaks ties; choose one whole-topic source rather
        # than enumerating unrelated matches to the property alone.
        winner = max(
            (h for h in eligible.values() if h.chunk_id in supported),
            key=lambda h: h.metadata["semantic_score"],
        )
        metadata = {**winner.metadata, "corroborated_by_property": True}
        metadata.pop("semantic_rescue", None)
        corroborated = replace(winner, metadata=metadata)
        return ([corroborated] + [h for h in hits if h.chunk_id != winner.chunk_id])[:limit]

    def search(
        self,
        workspace_id: str,
        query: str,
        *,
        document_ids: Sequence[str] | None = None,
        limit: int = 8,
    ) -> list[WorkspaceChunkHit]:
        """Search full question and reserve one relevant hit for each independent clause."""
        safe_limit = max(1, min(int(limit), 50))
        if document_ids is not None and not document_ids:
            return []
        corrected, corrections, unresolved = self._correct_query(workspace_id, query, document_ids)
        if corrections:
            # Require the corrected word in an actual passage. A generic companion
            # word ("time", "date", etc.) must not substitute an unrelated answer.
            hits = self._search_single(
                workspace_id, corrected, document_ids=document_ids, limit=max(safe_limit, 24)
            )
            grounded = [
                replace(h, metadata={**h.metadata, "query_corrections": corrections})
                for h in hits
                if _term_overlap_count(
                    list(corrections.values()), f"{h.text} {h.heading_path or ''}"
                )
            ]
            return grounded[:safe_limit]
        if unresolved and len(extract_query_terms(query)) <= 2 and not corrections:
            # A short query whose rare anchor can't be resolved is ambiguous;
            # matching only a generic remainder would mislead the answer model.
            return []
        focused = _focused_topic_query(query)
        if focused != query.strip() and len(split_search_clauses(focused)) == 1:
            # A short, named-subject overview may match many citations. Prefer
            # actual subject coverage and substantive passages over incidental
            # shared brand names or empty headings. Existing relevance gates
            # still govern every retrieved passage.
            candidates = self._search_single(
                workspace_id, focused, document_ids=document_ids, limit=max(safe_limit, 24)
            )
            terms = extract_query_terms(focused)

            def rank(hit: WorkspaceChunkHit) -> tuple[int, bool]:
                return (
                    _term_overlap_count(
                        terms, f"{hit.filename} {hit.heading_path or ''} {hit.text}"
                    ),
                    len(hit.text.split()) >= 6,
                )

            candidates.sort(key=rank, reverse=True)
            if candidates:
                return candidates[:safe_limit]
        main = self._search_single(workspace_id, query, document_ids=document_ids, limit=safe_limit)
        clauses = split_search_clauses(query)
        if len(clauses) < 2 or safe_limit < 2:
            return self._corroborate_dependent_property(
                workspace_id, query, main, main, document_ids, safe_limit
            )
        winners: dict[str, WorkspaceChunkHit] = {}
        for clause in clauses:
            hits = self._search_single(workspace_id, clause, document_ids=document_ids, limit=1)
            for hit in hits:
                existing = winners.get(hit.chunk_id, hit)
                matched = [*existing.metadata.get("matched_query_clauses", []), clause]
                winners[hit.chunk_id] = replace(
                    existing, metadata={**existing.metadata, "matched_query_clauses": matched}
                )
        for hit in main:
            winners.setdefault(hit.chunk_id, hit)
        return self._corroborate_dependent_property(
            workspace_id, query, main, list(winners.values()), document_ids, safe_limit
        )

    def _search_single(
        self,
        workspace_id: str,
        query: str,
        *,
        document_ids: Sequence[str] | None = None,
        limit: int = 8,
    ) -> list[WorkspaceChunkHit]:
        """Try topical framing only if the full query lacks accepted evidence."""
        primary = self._rank_single(workspace_id, query, document_ids=document_ids, limit=limit)
        topical = _MEASUREMENT_FRAME_RE.sub("", query).strip()
        if topical != query.strip() and not any(
            not hit.metadata.get("semantic_rescue") for hit in primary
        ):
            refined = self._rank_single(
                workspace_id,
                topical,
                document_ids=document_ids,
                limit=limit,
                original_query=query,
            )
            if any(not hit.metadata.get("semantic_rescue") for hit in refined) or not primary:
                return refined
        return primary

    def _rank_single(
        self,
        workspace_id: str,
        query: str,
        *,
        document_ids: Sequence[str] | None = None,
        limit: int = 8,
        original_query: str | None = None,
    ) -> list[WorkspaceChunkHit]:
        """Rank a single query within the selected ready documents."""
        if document_ids is not None and len(document_ids) == 0:
            return []
        safe_limit = max(1, min(int(limit), 50))
        query_terms = extract_query_terms(query)
        if not query_terms:
            return []

        allowed_doc_ids = set(document_ids) if document_ids is not None else None
        doc_list = list(document_ids) if document_ids is not None else None
        candidate_limit = max(safe_limit * 3, 24)

        # For "how long is [specific policy] for [beneficiary]", the policy
        # must be established as a cohesive subject before extractive use.
        # Separate words in unrelated clauses (paid invoices, cancellations,
        # company headings) do not establish that the measured policy exists.
        measurement = _MEASUREMENT_SUBJECT_RE.search(original_query or query)
        measured_terms = extract_query_terms(measurement.group(1)) if measurement else []
        original_term_count = len(measured_terms)
        # A generic carrier verb ("how often are snapshots made") is not the
        # subject being measured. Don't discard noun modifiers ("parental"
        # versus "bereavement") or average their absence away.
        if len(measured_terms) >= 3 and measured_terms[-1] in {
            "made",
            "created",
            "generated",
            "performed",
            "done",
            "happen",
            "happened",
            "occur",
            "occurred",
            "due",
            "kept",
            "stored",
            "retained",
        }:
            measured_terms.pop()
        # Longer unqualified requests can be genuine multi-fact questions.
        # Their normal hybrid and per-clause gates remain responsible.
        if (
            measurement
            and original_term_count > 3
            and not re.search(r"\bfor\s+", original_query or query, re.IGNORECASE)
        ):
            measured_terms = []
        measured_match = (
            semantic_vectors.topic_matcher(
                measured_terms, minimum_coverage=1.0 if len(measured_terms) <= 3 else 0.75
            )
            if len(measured_terms) >= 2
            else None
        )
        subject_support: dict[str, bool] = {}

        def subject_established(hit: WorkspaceChunkHit) -> bool:
            if measured_match is None:
                return True
            if hit.chunk_id not in subject_support:
                subject_support[hit.chunk_id] = any(
                    measured_match(extract_query_terms(unit))
                    for unit in _EVIDENCE_UNIT_RE.split(hit.text)[:64]
                    if unit.strip()
                )
            return subject_support[hit.chunk_id]

        named = _NAMED_TARGET_RE.search(query)
        named_term = named.group(1).lower() if named else None
        if named_term is None and not _COMPARISON_RE.search(query):
            subjects = {name.lower() for name, _ in _named_subjects(query)}
            if len(subjects) == 1:
                named_term = next(iter(subjects))

        # A contextual pricing reference must retain the literal subject;
        # another plan's rate in an equally similar chunk is not corroboration.
        price_context = re.match(r"^for ([^,]+), (.+)$", query, re.IGNORECASE)
        context_terms = set()
        if price_context:
            price_terms = set(extract_query_terms(price_context.group(2)))
            if price_terms & _PRICE_TERMS and price_terms <= _PRICE_REFERENCE_TERMS:
                context_terms = set(extract_query_terms(price_context.group(1)))

        def source_matches(hit: WorkspaceChunkHit) -> bool:
            if hit.workspace_id != workspace_id:
                return False
            if allowed_doc_ids is not None and hit.document_id not in allowed_doc_ids:
                return False
            if context_terms and not context_terms <= set(
                extract_query_terms(f"{hit.text} {hit.heading_path or ''} {hit.filename}")
            ):
                return False
            if named_term and named_term not in STOPWORDS:
                # A compound reference such as "Acme Enterprise plan" can
                # have its company in the page title and tier in the body.
                # Require every literal named anchor, not contiguous wording.
                body_terms = set(
                    _TOKEN_RE.findall(f"{hit.text} {hit.heading_path or ''} {hit.filename}".lower())
                )
                return set(_TOKEN_RE.findall(named_term)) <= body_terms
            return True

        fts_hits = self.store.search_chunks_fts(
            workspace_id,
            query,
            document_ids=doc_list,
            limit=candidate_limit,
        )
        fts_by_id: dict[str, WorkspaceChunkHit] = {}
        fts_rank: dict[str, int] = {}
        for rank, hit in enumerate(fts_hits, start=1):
            if not source_matches(hit):
                continue
            fts_by_id[hit.chunk_id] = hit
            fts_rank[hit.chunk_id] = rank

        vector_scores: dict[str, float] = {}
        vector_rank: dict[str, int] = {}
        vector_hits: dict[str, WorkspaceChunkHit] = {}
        vector_results = None
        semantic_candidates: list[tuple[WorkspaceChunkHit, float]] = []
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
                if hit is None or not source_matches(hit):
                    continue
                if topic_supported is not None and (
                    not subject_established(hit)
                    or not topic_supported(extract_query_terms(hit.text))
                    # A weak vector-only outlier relative to the strongest pooled
                    # results is still a candidate, not corroborated proof.
                    or (
                        score < 0.40
                        and vector_results[0][1] - score >= 0.15
                        and not _is_lexical_match(query_terms, hit)
                    )
                ):
                    semantic_candidates.append((hit, float(score)))
                    continue
                vector_hits[cid] = hit
                vector_scores[cid] = float(score)
                vector_rank[cid] = rank

        all_ids = set(fts_by_id) | set(vector_hits)
        scored: list[WorkspaceChunkHit] = []
        use_rrf = bool(fts_by_id and vector_hits)

        for cid in all_ids:
            hit = fts_by_id.get(cid) or vector_hits[cid]
            in_fts = cid in fts_rank
            vscore = vector_scores.get(cid)
            if not subject_established(hit):
                continue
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

        if not scored and semantic_candidates:
            # Strong pooled similarity can express a paraphrase without half
            # of its words individually resembling the passage. Rescue only
            # near-top candidates with independent learned concept support.
            affinity = semantic_vectors.topic_affinity(query_terms)
            # Multi-word title-cased subjects are literal names, not synonyms.
            # This is especially important if the user narrowed document scope.
            names = [
                " ".join(extract_query_terms(name))
                for name in re.findall(r"\b[A-Z][A-Za-z0-9]+(?:\s+[A-Z][A-Za-z0-9]+)+\b", query)
            ]
            names = [name for name in names if len(name.split()) > 1]
            top_score = semantic_candidates[0][1]
            second = vector_results[1][1] if len(vector_results) > 1 else 0.0
            for hit, score in semantic_candidates[:8]:
                source = " ".join(
                    word
                    for word in _TOKEN_RE.findall(
                        f"{hit.filename} {hit.heading_path or ''} {hit.text}".lower()
                    )
                    if word not in STOPWORDS
                )
                if names and not any(f" {name} " in f" {source} " for name in names):
                    continue
                coverage = affinity(extract_query_terms(hit.text))
                strong = score >= 0.48 and top_score - score <= 0.07 and coverage >= 0.37
                separated = (
                    score == top_score
                    and score >= 0.40
                    and score - second >= 0.08
                    and coverage >= 0.35
                )
                anchored = score >= 0.40 and coverage >= 0.50
                # A small contextual pool helps the model disambiguate a
                # compositional paraphrase when the top static embedding is
                # misleading. These remain candidate-only, never extractive proof.
                secondary = top_score >= 0.50 and score >= 0.36 and coverage >= 0.37
                if strong or separated or anchored or secondary:
                    scored.append(
                        replace(
                            hit,
                            score=round(score, 6),
                            metadata={
                                **hit.metadata,
                                "retrieval_method": "semantic",
                                "embedding_model": model,
                                "semantic_score": round(score, 6),
                                "semantic_concept_affinity": round(coverage, 6),
                                "semantic_rescue": True,
                                **(
                                    {"subject_unconfirmed": True}
                                    if not subject_established(hit)
                                    else {}
                                ),
                            },
                        )
                    )

        scored.sort(key=lambda h: (-h.score, h.document_id, h.page or 0, h.row_start or 0))
        return _diversify_hits(scored, safe_limit)
