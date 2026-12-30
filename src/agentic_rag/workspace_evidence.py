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

from agentic_rag.citation_markers import normalize_markers
from agentic_rag.models import Citation, DraftAnswer, EvidenceItem, RetrievedSource
from agentic_rag.table_text import format_evidence_row, inline_table_text
from agentic_rag.workspace_retrieval import STOPWORDS, extract_query_terms, normalize_token
from agentic_rag.workspace_store import WorkspaceChunkHit

_PARAGRAPH_SPLIT_RE = re.compile(r"\n[ \t]*\n+")

_BULLET_LINE_RE = re.compile(r"^[ \t]*[-*•][ \t]+")

_HEADING_LINE_RE = re.compile(
    r"^(?:#{1,6}\s+.+|={2,}\s*.+\s*={2,}|\d+(?:\.\d+)*\.?\s+[A-Z][^.\n]{2,80}|"
    r"Version\s+\d+(?:\.\d+)*\s*[-–—]\s*Page\s+\d+.*)$"
)

_WORD_RE = re.compile(r"[a-z0-9]+")

_BARE_ID_RE = re.compile(r"\b((?:doc|tbl|calc)-\d+)\b", re.IGNORECASE)

_EVIDENCE_ID_TOKEN = r"(?:\[(?:doc|tbl|calc)-\d+\]|(?:doc|tbl|calc)-\d+)"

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
    # Keep the JSON valid while preventing every case variant of a delimiter from being literal.
    safe = payload.replace("<", r"\u003c").replace(">", r"\u003e")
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


def _safe_source_segments(text: str) -> list[str]:
    """Separate verbatim source spans around recognized instruction-like text."""
    matches = list(_INJECTION_PATTERNS.finditer(text))
    if not matches:
        return [text]
    # The whole matched sentence/row is untrusted instruction content, not just
    # its trigger words. Handle a pattern that spans wrapped or separate units.
    spans = [
        (start, end)
        for start, end, _ in _split_text_units_with_spans(text)
        if any(start < match.end() and end > match.start() for match in matches)
    ]
    if not spans:
        return []  # Detection succeeded but boundaries could not be established.
    segments: list[str] = []
    cursor = 0
    for start, end in spans:
        if cursor < start:
            segments.append(text[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(text):
        segments.append(text[cursor:])
    return segments


def _redact_instruction_text(text: str) -> str:
    """Do not expose recognized source instructions to the model at all."""
    if not _is_injection_sentence(text):
        return text
    # The separator prevents two non-adjacent original spans from looking like
    # a contiguous, citable quote. The original evidence is retained separately.
    safe = _safe_source_segments(text)
    return "\n[Instruction-like source content omitted]\n".join(safe) if safe else ""


_PAGE_META_LINE_RE = re.compile(r"^page\s+\d+\s+of\s+\d+(?:\s*\|.*)?$", re.IGNORECASE)
_BASELINE_SCOPE_RE = re.compile(
    r"\b(?:under|according to|per|in|from|using|use|only|for)\s+(?:the\s+)?"
    r"(?:standard|base(?:line)?|default)\s+(?:contract|policy|agreement|terms?|rules?|"
    r"requirements?|schedule|plan|tariff|rate|sla|document|pricing|support)\b",
    re.IGNORECASE,
)
_CONTRAST_REQUEST_RE = re.compile(
    r"\b(?:compare|comparison|versus|vs\.?|both|difference|different|conflict\w*|"
    r"overrid\w*|supersed\w*|exception\w*|precedence)\b",
    re.IGNORECASE,
)
_PRECEDENCE_VERB_RE = re.compile(
    r"\b(?:overrid(?:e[sd]?|ing|den)|supersed(?:e[sd]?|ing)|replac(?:e[sd]?|ing))\b",
    re.IGNORECASE,
)


_SCOPE_PREFIX_RE = re.compile(
    r"^\s*(?:only\s+use|use\s+only|using\s+only|do\s+not\s+use|exclude|restrict|limit)\b",
    re.IGNORECASE,
)
_QUESTION_BOUNDARY_RE = re.compile(
    r"(?<=[.!?])\s+(?=(?:what|which|who|where|when|how|why|is|are|does|do)\b)",
    re.IGNORECASE,
)


def _evidence_focus_question(question: str) -> str:
    """Scope directives constrain retrieval; they are not requested answer topics."""
    if _SCOPE_PREFIX_RE.search(question):
        boundary = _QUESTION_BOUNDARY_RE.search(question)
        if boundary:
            return question[boundary.end() :]
    return question


def _substantive_units(hit: WorkspaceChunkHit) -> list[str]:
    """Only content-bearing, non-instruction units may support a source citation.

    Heading paths and filenames can route retrieval but aren't themselves evidence.
    PDF page identifiers may be bundled with a document title in one paragraph.
    """
    heading = hit.section or (hit.heading_path or "").rsplit(" > ", 1)[-1]
    heading_key = " ".join(_WORD_RE.findall(heading.lower()))
    result: list[str] = []
    for _, _, unit in _split_text_units_with_spans(hit.text):
        if _is_injection_sentence(unit) or _is_heading_only_unit(unit):
            continue
        if heading_key and " ".join(_WORD_RE.findall(unit.lower())) == heading_key:
            continue
        lines = [line.strip() for line in unit.splitlines() if line.strip()]
        if len(lines) <= 3 and any(_PAGE_META_LINE_RE.fullmatch(line) for line in lines):
            # A short page header is routing metadata, not a factual passage.
            if len(lines) == 1 or all(
                _PAGE_META_LINE_RE.fullmatch(line) or not re.search(r"[.!?]$", line)
                for line in lines
            ):
                continue
        result.append(unit)
    return result


def _eligible_evidence_hits(
    question: str, hits: Sequence[WorkspaceChunkHit]
) -> list[WorkspaceChunkHit]:
    """Filter empty headings and explicit baseline-versus-exception evidence.

    Keep search telemetry intact: this only restricts evidence used for answers.
    For an unqualified question, do not hide valid conflicting source terms.
    """
    eligible = [hit for hit in hits if _substantive_units(hit)]
    if _BASELINE_SCOPE_RE.search(question) and not _CONTRAST_REQUEST_RE.search(question):
        baseline = [hit for hit in eligible if not _PRECEDENCE_VERB_RE.search(hit.text)]
        if baseline:
            return baseline
    return eligible


def _body_query_matches(question_terms: set[str], hit: WorkspaceChunkHit) -> set[str]:
    units = _substantive_units(hit)
    if not units:
        return set()
    # A real section heading contextualizes its content (e.g. a table's topic),
    # but a heading with no underlying content was excluded above.
    heading = hit.section or ""
    if heading and not _is_injection_sentence(heading):
        units.append(heading)
    return question_terms & {
        normalize_token(word) for unit in units for word in _WORD_RE.findall(unit.lower())
    }


_UNIT_HEADER_RE = re.compile(r"(?:_|\s)(minutes?|hours?|days?|weeks?|months?|years?)$", re.I)
_PLAIN_NUMERIC_CELL_RE = re.compile(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?")


def _explicit_unit_table_summary(question: str, excerpt: str) -> list[str]:
    """Render explicit header units with matched row values, from exact source rows.

    No unit is inferred from a question, and the unchanged source excerpt remains
    the citation. This helps extractive answers make table facts readable aloud.
    """
    lines = [line.strip() for line in excerpt.splitlines()]
    query_terms = {normalize_token(t) for t in extract_query_terms(question)}
    summaries: list[str] = []
    for idx in range(len(lines) - 2):
        if not lines[idx].startswith("|") or not lines[idx + 1].startswith("|"):
            continue
        header = [cell.strip() for cell in lines[idx].strip("|").split("|")]
        separator = [cell.strip() for cell in lines[idx + 1].strip("|").split("|")]
        if len(header) != len(separator) or not all(
            re.fullmatch(r":?-{3,}:?", cell) for cell in separator
        ):
            continue
        units = {
            column: match.group(1).lower().rstrip("s")
            for column, name in enumerate(header)
            if (match := _UNIT_HEADER_RE.search(name))
        }
        if not units or 0 in units:
            continue
        matched_rows: list[tuple[int, list[str]]] = []
        for line in lines[idx + 2 :]:
            if not line.startswith("|"):
                break
            values = [cell.strip().replace("`", "") for cell in line.strip("|").split("|")]
            if (
                len(values) != len(header)
                or not values[0]
                or _PLAIN_NUMERIC_CELL_RE.fullmatch(values[0])
            ):
                continue
            row_terms = {normalize_token(t) for t in extract_query_terms(values[0])}
            overlap = len(row_terms & query_terms)
            if overlap:
                matched_rows.append((overlap, values))
        best_overlap = max((overlap for overlap, _ in matched_rows), default=0)
        for overlap, values in matched_rows:
            if overlap < best_overlap:
                continue
            for column, unit in units.items():
                value = values[column]
                if not _PLAIN_NUMERIC_CELL_RE.fullmatch(value):
                    continue
                name = _UNIT_HEADER_RE.sub("", header[column]).replace("_", " ").strip()
                if not name:
                    continue
                number = Decimal(value.replace(",", ""))
                unit_text = unit if abs(number) == 1 else unit + "s"
                summaries.append(f"{values[0]}: {name} = {value} {unit_text}.")
                if len(summaries) == 12:
                    return summaries
    return summaries


def _explicit_precedence(conflict: _Contradiction) -> tuple[_Claim, _Claim] | None:
    """Infer direction only when a source explicitly overrides the other quantity."""
    directions = []
    for preferred, replaced in (
        (conflict.claim_a, conflict.claim_b),
        (conflict.claim_b, conflict.claim_a),
    ):
        if _states_precedence(
            preferred.sentence,
            preferred.raw_match,
            replaced.raw_match,
            relation_pattern=_PRECEDENCE_VERB_RE,
        ) and not _states_precedence(
            preferred.sentence,
            replaced.raw_match,
            preferred.raw_match,
            relation_pattern=_PRECEDENCE_VERB_RE,
        ):
            directions.append((preferred, replaced))
    # If both sources explicitly assert conflicting priority, don't invent a winner.
    return directions[0] if len(directions) == 1 else None


_ANSWER_PRECEDENCE_RE = re.compile(
    r"\b(?:overrid(?:e[sd]?|ing|den)|supersed(?:e[sd]?|ing)|replac(?:e[sd]?|ing)"
    r"|takes?\s+precedence\s+over|prevails?\s+over|instead\s+of|rather\s+than"
    r"|in\s+place\s+of)\b",
    re.IGNORECASE,
)


def _quantity_pattern(raw_match: str) -> re.Pattern[str]:
    tokens = raw_match.split()
    if tokens and tokens[-1].isalpha() and tokens[-1].endswith("s"):
        tokens[-1] = re.escape(tokens[-1][:-1]) + "s?"
        pattern = r"[\s-]+".join([*[re.escape(t) for t in tokens[:-1]], tokens[-1]])
    else:
        pattern = r"[\s-]+".join(re.escape(t) for t in tokens)
    return re.compile(r"(?<!\w)" + pattern + r"(?!\w)", re.I)


def _quantity_mentioned(text: str, raw_match: str) -> bool:
    return bool(_quantity_pattern(raw_match).search(text.replace("**", "")))


def _states_precedence(
    text: str,
    preferred: str,
    replaced: str,
    *,
    relation_pattern: re.Pattern[str] = _ANSWER_PRECEDENCE_RE,
) -> bool:
    """Recognize an explicit direction linking the actual two source quantities."""
    current_pattern, prior_pattern = _quantity_pattern(preferred), _quantity_pattern(replaced)
    for sentence in _split_claim_sentences(text.replace("**", "")):
        for relation in relation_pattern.finditer(sentence):
            prefix = sentence[max(0, relation.start() - 24) : relation.start()]
            if re.search(r"\b(?:not|never|no longer|doesn['’]t|cannot|can['’]t)\s*$", prefix, re.I):
                continue
            passive = bool(
                re.search(r"\b(?:is|was|were|are|be|been)\s*$", prefix, re.I)
                and re.match(r"\s+by\b", sentence[relation.end() :], re.I)
            )
            for current in current_pattern.finditer(sentence):
                for prior in prior_pattern.finditer(sentence):
                    if current.end() <= relation.start() <= relation.end() <= prior.start():
                        if not passive:
                            return True
                    if prior.end() <= relation.start() <= relation.end() <= current.start():
                        if passive:
                            return True
                    if relation.end() <= prior.start() < prior.end() <= current.start():
                        if re.search(
                            r"\b(?:with|to|by)\b", sentence[prior.end() : current.start()], re.I
                        ):
                            return True
    return False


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
        return ""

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
        words = [w for w in _WORD_RE.findall(sentence.lower()) if len(w) >= 2]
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


_GOVERNING_TERMS_FOLLOWUP_RE = re.compile(
    r"^which\s+(?:terms?|rules?|policy|policies|provisions?)\s+"
    r"(?:govern|apply\s+to)\s+(?P<subject>[^.!?]+)[?!.]*$",
    re.IGNORECASE,
)


def _focus_explicit_comparison(
    question: str, hits: list[WorkspaceChunkHit]
) -> list[WorkspaceChunkHit]:
    """Keep explicit comparison evidence focused on its requested subject.

    A follow-up asking which rules govern an already named subject resolves
    the comparison; it does not separately request every term of its contract.
    Only prune when conflicting sources cover every concrete comparison term.
    Independent questions, uncertain scope, and broad overviews keep all hits.
    """
    focus = _evidence_focus_question(question)
    followup = _QUESTION_BOUNDARY_RE.search(focus)
    if followup:
        tail = _GOVERNING_TERMS_FOLLOWUP_RE.fullmatch(focus[followup.end() :])
        if not tail:
            return hits
        head = focus[: followup.start()]
        # Any new named subject/property means the question may be multi-topic.
        if not set(extract_query_terms(tail["subject"])) <= set(extract_query_terms(head)):
            return hits
        focus = head
    if not _CONTRAST_REQUEST_RE.search(focus):
        return hits

    conflicts = _detect_contradictions(focus, hits)
    if not any(_explicit_precedence(conflict) for conflict in conflicts):
        return hits
    paired = {
        claim.evidence_index
        for conflict in conflicts
        for claim in (conflict.claim_a, conflict.claim_b)
    }
    terms = {normalize_token(term) for term in extract_query_terms(focus)}
    covered = set().union(*(_body_query_matches(terms, hits[idx]) for idx in paired))
    if terms - covered:
        return hits
    anchors = {term for conflict in conflicts for term in conflict.shared_terms}
    return [
        hit for idx, hit in enumerate(hits) if idx in paired or _body_query_matches(anchors, hit)
    ]


def _format_markdown_table(columns: Sequence[str], rows: Sequence[dict[str, Any]]) -> str:
    header = ["Row", *(inline_table_text(column).replace("|", "\\|") for column in columns)]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in rows:
        vals = row["values"]
        cells = [f"Row {row['row_number']}"] + [
            inline_table_text(vals.get(col, "")).replace("|", "\\|") for col in columns
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _table_evidence_text(calc_or_query: dict[str, Any], *, is_calc: bool) -> str:
    if is_calc:
        lines = [
            f"Operation: {calc_or_query['operation']}({inline_table_text(calc_or_query['column'])})",
            f"Formula: {inline_table_text(calc_or_query['formula'])}",
            f"Result: {calc_or_query['result']}",
        ]
        lines.extend(
            f"Warning: {inline_table_text(warning)}"
            for warning in calc_or_query.get("warnings", [])
        )
        for group in calc_or_query.get("groups") or []:
            lines.append(
                f"Group {inline_table_text(group['group'])}: {group['result']} ({inline_table_text(group['formula'])})"
            )
        for entry in calc_or_query.get("inputs", [])[:25]:
            lines.append(format_evidence_row(entry["row_number"], entry["values"]))
        return "\n".join(lines)
    lines = [
        "Columns: "
        + ", ".join(inline_table_text(column) for column in calc_or_query.get("columns", [])),
        f"Total rows: {calc_or_query.get('total_rows', 0)}",
        f"Matched rows: {calc_or_query.get('matched_rows', 0)}",
        f"Returned rows: {calc_or_query.get('returned_rows', 0)}",
    ]
    for entry in calc_or_query.get("rows", [])[:25]:
        lines.append(format_evidence_row(entry["row_number"], entry["values"]))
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


def _quote_is_outside_instructions(quote: str, source_text: str) -> bool:
    """An exact quote must occur outside any detected instruction sentence."""
    return any(_quote_matches_source(quote, span) for span in _safe_source_segments(source_text))


def _normalize_inline_markers(
    answer_text: str, id_to_num: Mapping[str, int]
) -> tuple[str, list[str]]:
    """Normalize recognized prose lists before validating every citation marker."""

    def group(match: re.Match[str]) -> str:
        return "[" + ", ".join(_BARE_ID_RE.findall(match.group(1))) + "]"

    normalized = _PAREN_CITE_LIST_RE.sub(group, answer_text)
    normalized = _PROSE_CITE_PREFIX_RE.sub(group, normalized)
    normalized, errors = normalize_markers(normalized, list(id_to_num))
    normalized = re.sub(r" {2,}", " ", normalized)
    normalized = re.sub(r"\s+([.,;:!?])", r"\1", normalized)
    return normalized.strip(), errors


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
        if not _quote_is_outside_instructions(quote, item.text):
            errors.append(
                "An instruction embedded in source text cannot support a factual citation"
            )
            continue
        if ev_id in seen_ids:
            continue
        seen_ids.add(ev_id)
        num = len(valid) + 1
        id_to_num[ev_id] = num
        # A verified single-row quote in a broader CSV chunk must link to that
        # actual row. Do not narrow a formula, multi-row quote, or unsupported
        # row label; the full scanned scope remains correct for calculations.
        row = re.fullmatch(r"Row (\d+):[^\r\n]+", quote)
        if (
            item.kind == "table"
            and item.format == "csv"
            and row
            and item.row_start is not None
            and item.row_end is not None
            and item.row_start <= int(row.group(1)) <= item.row_end
            and any(
                _quote_matches_source(quote, line)
                for line in item.text.splitlines()
                if line.startswith(f"Row {row.group(1)}:")
            )
        ):
            number = int(row.group(1))
            url = item.url
            if (
                url
                and url.startswith("/api/workspaces/")
                and url.split("?", 1)[0].endswith("/preview")
            ):
                url = f"{url.split('?', 1)[0]}?row={number}"
            item = item.model_copy(
                update={
                    "row_start": number,
                    "row_end": number,
                    "location": f"Row {number}",
                    "url": url,
                    "title": f"{item.filename} (Row {number})",
                }
            )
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

    # Do not silently drop malformed source references or render unverified markers.
    answer, marker_errors = _normalize_inline_markers(draft.answer, id_to_num)
    errors.extend(marker_errors)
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


def _expand_reused_document_excerpts(
    question: str,
    answer: str,
    citations: Sequence[Citation],
    evidence_by_id: Mapping[str, EvidenceItem],
) -> list[Citation]:
    """Widen a repeated prose citation's preview to a safe, relevant contiguous source span.

    This is presentation only: call after validation of the original model quotes,
    never to substantiate an otherwise rejected draft or change table/calculation rows.
    """

    def terms(text: str) -> set[str]:
        return {normalize_token(token) for token in extract_query_terms(text)}

    requested_answer_terms = terms(question) & terms(answer)
    expanded = []
    for number, citation in enumerate(citations, 1):
        item = evidence_by_id.get(citation.id)
        if (
            item is not None
            and citation.kind == "document"
            and item.kind == "document"
            and item.row_start is None
            and item.row_end is None
            and item.format != "csv"
            and answer.count(f"[{number}]") > 1
        ):
            candidate = _select_best_excerpt(question, item.text, max_len=420)
            if (
                candidate
                and candidate in item.text
                and len(candidate) > len(citation.excerpt)
                and _quote_matches_source(citation.excerpt, candidate)
                and _quote_is_outside_instructions(candidate, item.text)
                and not _is_injection_sentence(candidate)
                and requested_answer_terms & (terms(candidate) - terms(citation.excerpt))
            ):
                citation = citation.model_copy(update={"excerpt": candidate})
        expanded.append(citation)
    return expanded
