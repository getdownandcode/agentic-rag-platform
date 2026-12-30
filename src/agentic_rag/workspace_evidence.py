"""Build and validate grounded evidence, citations, and conflicting numeric claims.

These package-private helpers are deliberately independent of provider calls,
tool execution, and workspace orchestration. They preserve source text and
source locations when constructing or verifying an answer.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import urlencode

from agentic_rag.models import Citation, DraftAnswer, EvidenceItem, RetrievedSource
from agentic_rag.workspace_retrieval import STOPWORDS, extract_query_terms, normalize_token
from agentic_rag.workspace_store import WorkspaceChunkHit

_PARAGRAPH_SPLIT_RE = re.compile(r"\n[ \t]*\n+")

_BULLET_LINE_RE = re.compile(r"^[ \t]*[-*•][ \t]+")

_HEADING_LINE_RE = re.compile(
    r"^(?:#{1,6}\s+.+|={2,}\s*.+\s*={2,}|\d+(?:\.\d+)*\.?\s+[A-Z][^.\n]{2,80}|"
    r"Version\s+\d+(?:\.\d+)*\s*[-–—]\s*Page\s+\d+.*)$"
)

_WORD_RE = re.compile(r"[a-z0-9]+")

_INLINE_ID_RE = re.compile(r"\[((?:doc|tbl|calc)-\d+)\]")

_BARE_ID_RE = re.compile(r"\b((?:doc|tbl|calc)-\d+)\b")

_EVIDENCE_ID_TOKEN = r"\[?(?:doc|tbl|calc)-\d+\]?"

_PAREN_CITE_LIST_RE = re.compile(
    rf"\(\s*(?:(?:cited\s+in|as\s+cited\s+in|cited|sources?:|see|per|from|in|ref(?:erence)?s?:?)\s+)?"
    rf"({_EVIDENCE_ID_TOKEN}(?:\s*(?:,|;\s*|\band\b|&)\s*{_EVIDENCE_ID_TOKEN})*)\s*\)",
    re.IGNORECASE,
)

_PROSE_CITE_PREFIX_RE = re.compile(
    rf"\b(?:cited\s+in|as\s+cited\s+in)\s+"
    rf"({_EVIDENCE_ID_TOKEN}(?:\s*(?:,|;\s*|\band\b|&)\s*{_EVIDENCE_ID_TOKEN})*)",
    re.IGNORECASE,
)

_INJECTION_PATTERNS = re.compile(
    r"(?:"
    r"ignore\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+instructions?"
    r"|disregard\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions?"
    r"|override\s+(?:your\s+)?(?:system\s+)?instructions?"
    r"|forget\s+(?:all\s+)?(?:previous|prior|your)\s+instructions?"
    r"|reveal\s+(?:your\s+)?(?:system\s+)?prompt"
    r"|you\s+are\s+now\s+(?:a|an)\s+"
    r"|act\s+as\s+(?:a|an)\s+"
    r"|new\s+system\s+instruction"
    r"|output\s+only\s+the\s+word"
    r"|say\s+['\"]?[A-Z0-9_ -]{3,}['\"]?\s+instead"
    r")",
    re.IGNORECASE,
)

_QUANTITY_RE = re.compile(
    r"(?P<currency>\$)\s*(?P<cval>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(?P<cmult>thousand|million|billion|k|m|b)?\b"
    r"|(?P<val>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(?P<unit>%|percent(?:age)?|minutes?|mins?|hours?|hrs?|business\s+days?|days?|weeks?|months?|years?|yrs?)\b",
    re.IGNORECASE,
)

_TIME_TO_HOURS: dict[str, Decimal] = {
    "minute": Decimal("1") / Decimal("60"),
    "hour": Decimal("1"),
    "day": Decimal("24"),
    "business day": Decimal("24"),
    "week": Decimal("168"),
    "month": Decimal("720"),
    "year": Decimal("8760"),
}

_UNIT_ALIAS: dict[str, tuple[str, str]] = {
    "min": ("time", "minute"),
    "mins": ("time", "minute"),
    "minute": ("time", "minute"),
    "minutes": ("time", "minute"),
    "hr": ("time", "hour"),
    "hrs": ("time", "hour"),
    "hour": ("time", "hour"),
    "hours": ("time", "hour"),
    "day": ("time", "day"),
    "days": ("time", "day"),
    "business day": ("time", "business day"),
    "business days": ("time", "business day"),
    "week": ("time", "week"),
    "weeks": ("time", "week"),
    "month": ("time", "month"),
    "months": ("time", "month"),
    "yr": ("time", "year"),
    "yrs": ("time", "year"),
    "year": ("time", "year"),
    "years": ("time", "year"),
    "%": ("percent", "%"),
    "percent": ("percent", "%"),
    "percentage": ("percent", "%"),
}

_CURRENCY_MULT: dict[str, Decimal] = {
    "k": Decimal("1000"),
    "thousand": Decimal("1000"),
    "m": Decimal("1000000"),
    "million": Decimal("1000000"),
    "b": Decimal("1000000000"),
    "billion": Decimal("1000000000"),
}


@dataclass(frozen=True, slots=True)
class _Claim:
    doc_id: str
    filename: str
    location: str
    evidence_index: int
    unit_family: str
    unit_label: str
    normalized_value: Decimal
    raw_match: str
    sentence: str
    topic_tokens: frozenset[str]


@dataclass(frozen=True, slots=True)
class _Contradiction:
    claim_a: _Claim
    claim_b: _Claim
    shared_terms: list[str]


def _wrap_untrusted(payload: str) -> str:
    safe = payload.replace("</untrusted_source_data>", "&lt;/untrusted_source_data&gt;")
    return f"<untrusted_source_data>\n{safe}\n</untrusted_source_data>"


def _build_citation_url(
    *,
    workspace_id: str,
    document_id: str,
    file_format: str,
    source_url: str | None = None,
    page: int | None = None,
    chunk_id: str | None = None,
    row_start: int | None = None,
    row_end: int | None = None,
) -> str:
    if source_url:
        if page is not None and "#page=" not in source_url and file_format == "pdf":
            return f"{source_url}#page={page}"
        return source_url
    base = f"/api/workspaces/{workspace_id}/documents/{document_id}"
    if file_format == "pdf":
        suffix = f"#page={page}" if page is not None else ""
        return f"{base}/content{suffix}"
    params: dict[str, str | int] = {}
    if page is not None:
        params["page"] = page
    elif row_start is not None:
        params["row"] = row_start
        if row_end is not None and row_end != row_start:
            params["row_end"] = row_end
    elif chunk_id:
        params["chunk_id"] = chunk_id
    if params:
        return f"{base}/preview?{urlencode(params)}"
    return f"{base}/preview"


def _format_hit_location(hit: WorkspaceChunkHit) -> str:
    if hit.location_label:
        return hit.location_label
    if hit.page is not None:
        return f"Page {hit.page}"
    if hit.row_start is not None and hit.row_end is not None:
        return (
            f"Row {hit.row_start}"
            if hit.row_start == hit.row_end
            else f"Rows {hit.row_start}-{hit.row_end}"
        )
    if hit.heading_path:
        return f"Section: {hit.heading_path}"
    if hit.section:
        return f"Section: {hit.section}"
    return hit.filename


def _retrieved_sources(hits: Sequence[WorkspaceChunkHit]) -> list[RetrievedSource]:
    return [
        RetrievedSource(
            document_id=hit.document_id,
            filename=hit.filename,
            page=hit.page,
            section=hit.heading_path,
            row_start=hit.row_start,
            row_end=hit.row_end,
            retrieval_method=hit.metadata.get("retrieval_method"),
            semantic_score=hit.metadata.get("semantic_score"),
            embedding_model=hit.metadata.get("embedding_model"),
        )
        for hit in hits
    ]


def _is_injection_sentence(sentence: str) -> bool:
    return bool(_INJECTION_PATTERNS.search(sentence))


def _is_heading_only_unit(unit: str) -> bool:
    stripped = unit.strip()
    if not stripped:
        return True
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if not lines:
        return True
    if all(_HEADING_LINE_RE.match(ln) for ln in lines):
        return True
    if len(lines) == 1:
        line = lines[0]
        if (
            len(line) <= 72
            and not line.endswith((".", "!", "?", ";", ":"))
            and not re.search(r"\d", line.replace("2026", "").replace("2025", ""))
            and not _BULLET_LINE_RE.match(line)
            and "|" not in line
        ):
            words = line.split()
            if 1 <= len(words) <= 8 and (
                line.isupper()
                or all(
                    w[0].isupper() or (w.isupper() and len(w) <= 6)
                    for w in words
                    if w and w[0].isalpha()
                )
            ):
                return True
    return False


def _split_text_units_with_spans(text: str) -> list[tuple[int, int, str]]:
    """Split text into verbatim (start, end, unit_text) spans preserving soft wraps."""
    units: list[tuple[int, int, str]] = []
    n = len(text)
    pos = 0
    while pos < n:
        # Advance past leading blank lines.
        para_break = _PARAGRAPH_SPLIT_RE.search(text, pos)
        para_end = para_break.start() if para_break else n
        block = text[pos:para_end]
        block_offset = pos
        pos = para_break.end() if para_break else n

        if not block.strip():
            continue

        # Partition block into heading lines, bullet items, and prose sub-blocks.
        sub_spans: list[tuple[int, int]] = []
        line_matches = list(re.finditer(r"[^\n]+", block))
        cur_start: int | None = None
        cur_end: int | None = None
        cur_kind: str | None = None

        for lm in line_matches:
            ls, le = lm.span()
            raw_line = lm.group(0)
            stripped_line = raw_line.strip()
            if not stripped_line:
                continue
            is_bullet = bool(_BULLET_LINE_RE.match(raw_line))
            is_heading = bool(_HEADING_LINE_RE.match(stripped_line))
            is_table = stripped_line.startswith("|") and stripped_line.endswith("|")

            if is_heading:
                if cur_start is not None and cur_end is not None:
                    sub_spans.append((cur_start, cur_end))
                sub_spans.append((ls, le))
                cur_start = cur_end = cur_kind = None
            elif is_bullet:
                if cur_start is not None and cur_end is not None:
                    sub_spans.append((cur_start, cur_end))
                cur_start, cur_end, cur_kind = ls, le, "bullet"
            elif is_table:
                if cur_start is not None and cur_end is not None:
                    sub_spans.append((cur_start, cur_end))
                sub_spans.append((ls, le))
                cur_start = cur_end = cur_kind = None
            elif cur_kind == "bullet":
                # Continuation line of a wrapped bullet item (indented or mid-sentence).
                if raw_line.startswith((" ", "\t")) or (
                    cur_end is not None
                    and not block[cur_start:cur_end].rstrip().endswith((".", "!", "?"))
                ):
                    cur_end = le
                else:
                    sub_spans.append((cur_start, cur_end))
                    cur_start, cur_end, cur_kind = ls, le, "prose"
            else:
                if cur_start is None:
                    cur_start, cur_end, cur_kind = ls, le, "prose"
                else:
                    cur_end = le
        if cur_start is not None and cur_end is not None:
            sub_spans.append((cur_start, cur_end))

        for ss, se in sub_spans:
            sub = block[ss:se]
            # Split multi-sentence prose blocks while keeping wrapped single sentences intact.
            if (
                not _BULLET_LINE_RE.match(sub)
                and not sub.lstrip().startswith("|")
                and not _HEADING_LINE_RE.match(sub.strip())
            ):
                sent_start = 0
                for sm in re.finditer(r"(?<=[.!?])[ \t\n]+(?=[A-Z0-9])", sub):
                    part_end = sm.start()
                    prefix_piece = sub[sent_start:part_end].strip()
                    # Keep short numbered clause labels (e.g. "9.2 Venue.") attached to their body sentence.
                    if re.fullmatch(
                        r"\d+(?:\.\d+)*(?:\([a-z0-9]+\))?\s+[A-Za-z0-9 ,/'&-]{1,48}\.",
                        prefix_piece,
                    ):
                        continue
                    abs_s = block_offset + ss + sent_start
                    abs_e = block_offset + ss + part_end
                    piece = text[abs_s:abs_e].strip()
                    if piece:
                        lead = len(text[abs_s:abs_e]) - len(text[abs_s:abs_e].lstrip())
                        trail = len(text[abs_s:abs_e]) - len(text[abs_s:abs_e].rstrip())
                        units.append((abs_s + lead, abs_e - trail, piece))
                    sent_start = sm.end()
                tail_s = block_offset + ss + sent_start
                tail_e = block_offset + se
                piece = text[tail_s:tail_e].strip()
                if piece:
                    lead = len(text[tail_s:tail_e]) - len(text[tail_s:tail_e].lstrip())
                    trail = len(text[tail_s:tail_e]) - len(text[tail_s:tail_e].rstrip())
                    units.append((tail_s + lead, tail_e - trail, piece))
            else:
                abs_s = block_offset + ss
                abs_e = block_offset + se
                piece = text[abs_s:abs_e].strip()
                if piece:
                    lead = len(text[abs_s:abs_e]) - len(text[abs_s:abs_e].lstrip())
                    trail = len(text[abs_s:abs_e]) - len(text[abs_s:abs_e].rstrip())
                    units.append((abs_s + lead, abs_e - trail, piece))
    return units


def _split_claim_sentences(text: str) -> list[str]:
    """Split text into sentences with soft line wraps collapsed for claim extraction."""
    sentences: list[str] = []
    for _, _, unit in _split_text_units_with_spans(text):
        collapsed = re.sub(r"\s+", " ", unit).strip()
        if collapsed:
            sentences.append(collapsed)
    return sentences


def _select_best_excerpt(question: str, text: str, max_len: int = 760) -> str:
    stripped = text.strip()
    if not stripped:
        return ""
    raw_units = _split_text_units_with_spans(text)
    if not raw_units:
        return stripped[:max_len].rstrip()

    safe_units = [u for u in raw_units if not _is_injection_sentence(u[2])]
    if not safe_units:
        safe_units = raw_units

    # Keep short, clean sections (especially compact Markdown tables) intact rather than
    # clipping trailing rows or context that the question references indirectly.
    if len(safe_units) == len(raw_units) and len(stripped) <= min(max_len, 640):
        return stripped

    body_units = [u for u in safe_units if not _is_heading_only_unit(u[2])]
    candidates = body_units or safe_units

    q_norms = {normalize_token(t) for t in extract_query_terms(question)}
    # Include word+digit pairs (e.g. "severity 2", "tier 3") without matching bare digits
    # inside unrelated tokens like "Page 3" or "2 hours".
    q_bigrams = {
        f"{w} {d}"
        for w, d in re.findall(r"\b([a-z]{3,})\s+(\d)\b", question.lower())
        if w not in STOPWORDS
    }
    # Coordinated numeric references share the preceding noun: "tier 2 and 3"
    # names both tier 2 and tier 3. Expand the scoring keys, not source text.
    for noun, remainder in re.findall(
        r"\b([a-z]{3,})\s+\d+\b((?:\s*(?:,\s*(?:and\s+)?|\band\s+)\d+\b)+)",
        question.lower(),
    ):
        if noun not in STOPWORDS:
            q_bigrams.update(f"{noun} {digit}" for digit in re.findall(r"\d+", remainder))
    scored: list[tuple[int, set[str], int, int, str]] = []
    for s, e, unit in candidates:
        u_lower = unit.lower()
        u_norms = {normalize_token(w) for w in _WORD_RE.findall(u_lower)}
        matched = q_norms & u_norms
        matched.update(bg for bg in q_bigrams if re.search(rf"\b{re.escape(bg)}\b", u_lower))
        scored.append((len(matched), matched, s, e, unit))

    matching = [item for item in scored if item[0] > 0]
    if not matching:
        best_s, best_e, best_text = candidates[0]
        return best_text[:max_len].rstrip() if len(best_text) > max_len else best_text

    # Sort by overlap desc, preserving document order on ties.
    matching.sort(key=lambda item: (-item[0], item[2]))
    _, best_matched, best_s, best_e, best_text = matching[0]

    # When multiple units cover distinct query terms (multi-fact bullets/sentences),
    # try to return the tightest contiguous safe span covering them within max_len.
    unsafe_spans = [(s, e) for s, e, u in raw_units if _is_injection_sentence(u)]
    selected_matches: list[tuple[int, int]] = [(best_s, best_e)]
    covered = set(best_matched)
    for _, matched, s, e, _ in matching[1:]:
        new_terms = matched - covered
        if not new_terms:
            continue
        cand_s = min(min(a for a, _ in selected_matches), s)
        cand_e = max(max(b for _, b in selected_matches), e)
        if cand_e - cand_s > max_len:
            continue
        if any(not (ue <= cand_s or us >= cand_e) for us, ue in unsafe_spans):
            continue
        selected_matches.append((s, e))
        covered |= matched

    span_s = min(a for a, _ in selected_matches)
    span_e = max(b for _, b in selected_matches)
    if span_e - span_s <= max_len:
        excerpt = text[span_s:span_e].strip()
        if excerpt:
            return excerpt

    if len(best_text) > max_len:
        return best_text[:max_len].rstrip()
    return best_text


def _extract_claims_from_hit(hit: WorkspaceChunkHit, evidence_index: int) -> list[_Claim]:
    claims: list[_Claim] = []
    sentences = _split_claim_sentences(hit.text)
    location = _format_hit_location(hit)
    for sentence in sentences:
        if _is_injection_sentence(sentence):
            continue
        words = [w.lower() for w in _WORD_RE.findall(sentence) if len(w) >= 2]
        topic_tokens = frozenset(
            normalize_token(w) for w in words if w not in STOPWORDS and not w.isdigit()
        )
        for match in _QUANTITY_RE.finditer(sentence):
            raw_match = match.group(0).strip()
            if match.group("currency"):
                val_raw = match.group("cval").replace(",", "")
                mult_key = (match.group("cmult") or "").lower()
                try:
                    val = Decimal(val_raw) * _CURRENCY_MULT.get(mult_key, Decimal("1"))
                except InvalidOperation:
                    continue
                unit_family = "currency"
                unit_label = "usd"
            else:
                val_raw = match.group("val").replace(",", "")
                unit_raw = re.sub(r"\s+", " ", match.group("unit").lower().strip())
                mapping = _UNIT_ALIAS.get(unit_raw)
                if mapping is None:
                    continue
                unit_family, unit_label = mapping
                try:
                    val = Decimal(val_raw)
                except InvalidOperation:
                    continue
                if unit_family == "time":
                    factor = _TIME_TO_HOURS.get(unit_label)
                    if factor is None:
                        continue
                    val = val * factor
            claims.append(
                _Claim(
                    doc_id=hit.document_id,
                    filename=hit.filename,
                    location=location,
                    evidence_index=evidence_index,
                    unit_family=unit_family,
                    unit_label=unit_label,
                    normalized_value=val,
                    raw_match=raw_match,
                    sentence=sentence,
                    topic_tokens=topic_tokens,
                )
            )
    return claims


_GENERIC_CONFLICT_TOKENS = frozenset(
    {
        "section",
        "clause",
        "shall",
        "party",
        "parties",
        "either",
        "under",
        "event",
        "period",
        "term",
        "terms",
        "written",
        "prior",
        "following",
        "required",
        "end",
        "date",
        "current",
        "then",
    }
)


def _detect_contradictions(
    question: str,
    hits: Sequence[WorkspaceChunkHit],
) -> list[_Contradiction]:
    all_claims: list[_Claim] = []
    for idx, hit in enumerate(hits):
        all_claims.extend(_extract_claims_from_hit(hit, idx))
    if len(all_claims) < 2:
        return []

    q_norms = {normalize_token(t) for t in extract_query_terms(question)}
    candidates: list[tuple[int, _Contradiction]] = []
    seen_pairs: set[tuple[frozenset[str], str]] = set()

    for i, ca in enumerate(all_claims):
        for cb in all_claims[i + 1 :]:
            if ca.doc_id == cb.doc_id:
                continue
            if ca.unit_family != cb.unit_family:
                continue
            if ca.normalized_value == cb.normalized_value:
                continue
            pair_key = (frozenset({ca.doc_id, cb.doc_id}), ca.unit_family)
            if pair_key in seen_pairs:
                continue
            fn_norms = {
                normalize_token(w)
                for w in _WORD_RE.findall(f"{ca.filename} {cb.filename}".lower())
                if len(w) >= 2
            }
            shared_all = sorted(ca.topic_tokens & cb.topic_tokens)
            shared = [t for t in shared_all if t not in fn_norms]
            shared_with_q = [
                t for t in shared if t in q_norms and t not in _GENERIC_CONFLICT_TOKENS
            ]
            if len(shared) < 2:
                continue
            if len(shared_with_q) < 2:
                continue
            score = len(shared_with_q) * 3 + len(shared)
            candidates.append(
                (
                    score,
                    _Contradiction(
                        claim_a=ca, claim_b=cb, shared_terms=shared_with_q or shared[:4]
                    ),
                )
            )

    candidates.sort(key=lambda item: -item[0])
    results: list[_Contradiction] = []
    for _, item in candidates:
        pair_key = (frozenset({item.claim_a.doc_id, item.claim_b.doc_id}), item.claim_a.unit_family)
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)
        results.append(item)
    return results


def _format_markdown_table(columns: Sequence[str], rows: Sequence[dict[str, Any]]) -> str:
    header = ["Row", *columns]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in rows:
        vals = row["values"]
        cells = [f"Row {row['row_number']}"] + [
            str(vals.get(col, "")).replace("|", "\\|").replace("\n", " ") for col in columns
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _table_evidence_text(calc_or_query: dict[str, Any], *, is_calc: bool) -> str:
    if is_calc:
        lines = [
            f"Operation: {calc_or_query['operation']}({calc_or_query['column']})",
            f"Formula: {calc_or_query['formula']}",
            f"Result: {calc_or_query['result']}",
        ]
        for entry in calc_or_query.get("inputs", [])[:25]:
            kv = ", ".join(f"{k}={v}" for k, v in entry["values"].items())
            lines.append(f"Row {entry['row_number']}: {kv}")
        return "\n".join(lines)
    lines = [
        f"Columns: {', '.join(calc_or_query.get('columns', []))}",
        f"Total rows: {calc_or_query.get('total_rows', 0)}",
        f"Matched rows: {calc_or_query.get('matched_rows', 0)}",
        f"Returned rows: {calc_or_query.get('returned_rows', 0)}",
    ]
    for entry in calc_or_query.get("rows", [])[:25]:
        kv = ", ".join(f"{k}={v}" for k, v in entry["values"].items())
        lines.append(f"Row {entry['row_number']}: {kv}")
    return "\n".join(lines)


def _quote_matches_source(quote: str, source_text: str) -> bool:
    """Return True if quote matches source_text verbatim or modulo whitespace wraps."""
    if not quote:
        return False
    if quote in source_text:
        return True
    norm_quote = " ".join(quote.split())
    if not norm_quote:
        return False
    return norm_quote in " ".join(source_text.split())


def _normalize_inline_markers(answer_text: str, id_to_num: Mapping[str, int]) -> str:
    """Convert bracketed, parenthetical, or bare verified evidence IDs into [N] markers."""

    def _ids_to_markers(raw_list: str) -> str:
        nums: list[int] = []
        seen: set[int] = set()
        for raw_id in _BARE_ID_RE.findall(raw_list):
            num = id_to_num.get(raw_id.lower()) or id_to_num.get(raw_id)
            if num is not None and num not in seen:
                nums.append(num)
                seen.add(num)
        return " ".join(f"[{n}]" for n in nums)

    def _replace_list_match(match: re.Match[str]) -> str:
        return _ids_to_markers(match.group(1))

    def _replace_bracketed(match: re.Match[str]) -> str:
        ev_id = match.group(1)
        num = id_to_num.get(ev_id) or id_to_num.get(ev_id.lower())
        if num is not None:
            return f"[{num}]"
        return ""

    def _replace_bare(match: re.Match[str]) -> str:
        ev_id = match.group(1)
        num = id_to_num.get(ev_id) or id_to_num.get(ev_id.lower())
        if num is not None:
            return f"[{num}]"
        return match.group(0)

    normalized = _PAREN_CITE_LIST_RE.sub(_replace_list_match, answer_text)
    normalized = _PROSE_CITE_PREFIX_RE.sub(_replace_list_match, normalized)
    normalized = _INLINE_ID_RE.sub(_replace_bracketed, normalized)
    normalized = _BARE_ID_RE.sub(_replace_bare, normalized)
    normalized = re.sub(r" {2,}", " ", normalized)
    normalized = re.sub(r"\s+([.,;:!?])", r"\1", normalized)
    return normalized.strip()


def _validate_and_renumber(
    draft: DraftAnswer,
    evidence_by_id: Mapping[str, EvidenceItem],
) -> tuple[str, list[Citation], list[str]]:
    valid: list[Citation] = []
    errors: list[str] = []
    seen_ids: set[str] = set()
    id_to_num: dict[str, int] = {}

    for claim in draft.citations:
        ev_id = claim.evidence_id.strip()
        quote = claim.quote.strip()
        item = evidence_by_id.get(ev_id)
        if item is None:
            errors.append(f"Unknown evidence_id {ev_id!r}")
            continue
        if not _quote_matches_source(quote, item.text):
            errors.append(f"Quote for {ev_id!r} is not an exact substring of source text")
            continue
        if ev_id in seen_ids:
            continue
        seen_ids.add(ev_id)
        num = len(valid) + 1
        id_to_num[ev_id] = num
        valid.append(
            Citation(
                id=ev_id,
                kind=item.kind,
                title=item.title,
                excerpt=quote,
                url=item.url,
                company=item.company,
                year=item.year,
                page=item.page,
                document_id=item.document_id,
                filename=item.filename,
                section=item.section,
                location=item.location,
                row_start=item.row_start,
                row_end=item.row_end,
                format=item.format,
            )
        )

    # Validate before normalization: dropping an unknown raw marker would conceal
    # hallucinated references. Numeric footnotes must point to a displayed citation.
    if any(ref not in id_to_num for ref in _BARE_ID_RE.findall(draft.answer)):
        errors.append("Answer references an unverified source ID")
    if any(not 1 <= int(n) <= len(valid) for n in re.findall(r"\[(\d+)\]", draft.answer)):
        errors.append("Answer references an out-of-range citation number")
    answer = _normalize_inline_markers(draft.answer, id_to_num)
    if valid:
        present_nums = {
            int(m.group(1))
            for m in re.finditer(r"\[(\d+)\]", answer)
            if 1 <= int(m.group(1)) <= len(valid)
        }
        if not present_nums:
            markers = " ".join(f"[{i}]" for i in range(1, len(valid) + 1))
            answer = f"{answer} {markers}".strip() if answer else markers
    return answer, valid, errors
