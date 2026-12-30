"""Pure excerpt selection, exact source validation, and evidence-derived financial math."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

from agentic_rag.citation_markers import normalize_markers
from agentic_rag.finance import calculate_operating_margin_yoy
from agentic_rag.financial_query import _NON_TABLE_DOC_RE, _SENTENCE_SPLIT_RE, _WORD_RE
from agentic_rag.models import Citation, EvidenceItem, FinancialRow, QuotedClaim

_INLINE_ID_RE = re.compile(r"\[((?:doc|fin|calc)-\d+)\]")

_CURRENCY_AMOUNT_RE = re.compile(
    r"\$(?P<num>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?P<unit>thousand|million|billion)\b",
    re.I,
)

_DIFF_QUESTION_RE = re.compile(r"\b(?:minus|subtract|less\s+(?:cash|capital|capex))\b", re.I)

_SUM_QUESTION_RE = re.compile(r"\b(?:combined|sum\s+of|total\s+of\b.+\band\b)\b", re.I)

_PCT_SHARE_RE = re.compile(r"\b(?:what\s+percentage|percent\s+of|share\s+of)\b", re.I)

_WHOLE_REVENUE_RE = re.compile(
    r"\brevenue\s+of\s+\$(?P<num>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?P<unit>thousand|million|billion)\b",
    re.I,
)

_YOY_REV_CHANGE_RE = re.compile(
    r"\b(?:increase|increased|decrease|decreased|change|changed|growth|grew)\b", re.I
)

_EXCERPT_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "many",
        "much",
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
        "with",
    }
)


def _select_best_excerpt(question: str, text: str, max_len: int = 600) -> str:
    """Select a verbatim substring covering all matched query terms across sentences."""
    stripped = text.strip()
    if not stripped:
        return ""
    spans: list[tuple[int, int, str]] = []
    pos = 0
    for match in _SENTENCE_SPLIT_RE.finditer(stripped):
        seg = stripped[pos : match.start()].strip()
        if seg:
            lead = len(stripped[pos : match.start()]) - len(stripped[pos : match.start()].lstrip())
            trail = len(stripped[pos : match.start()]) - len(stripped[pos : match.start()].rstrip())
            spans.append((pos + lead, match.start() - trail, seg))
        pos = match.end()
    tail = stripped[pos:].strip()
    if tail:
        lead = len(stripped[pos:]) - len(stripped[pos:].lstrip())
        trail = len(stripped[pos:]) - len(stripped[pos:].rstrip())
        spans.append((pos + lead, len(stripped) - trail, tail))

    if not spans:
        return stripped[:max_len].rstrip()

    q_tokens = {
        tok
        for tok in _WORD_RE.findall(question.lower())
        if len(tok) >= 2 and tok not in _EXCERPT_STOPWORDS
    }
    if not q_tokens:
        q_tokens = set(_WORD_RE.findall(question.lower()))

    scored: list[tuple[int, set[str], int, int, str]] = []
    for start, end, sentence in spans:
        s_tokens = set(_WORD_RE.findall(sentence.lower()))
        matched = q_tokens & s_tokens
        scored.append((len(matched), matched, start, end, sentence))

    matching = [item for item in scored if item[0] > 0]
    if not matching:
        best = spans[0][2]
        return best[:max_len].rstrip() if len(best) > max_len else best

    matching.sort(key=lambda item: (-item[0], item[2]))
    _, best_matched, best_start, best_end, best_sentence = matching[0]
    selected: list[tuple[int, int]] = [(best_start, best_end)]
    covered = set(best_matched)
    for _, matched, start, end, _ in matching[1:]:
        if not (matched - covered):
            continue
        cand_start = min(min(a for a, _ in selected), start)
        cand_end = max(max(b for _, b in selected), end)
        if cand_end - cand_start <= max_len:
            selected.append((start, end))
            covered |= matched

    span_start = min(a for a, _ in selected)
    span_end = max(b for _, b in selected)
    excerpt = stripped[span_start:span_end].strip()
    if len(excerpt) > max_len:
        return best_sentence[:max_len].rstrip()
    return excerpt


def _format_decimal_amount(value: Decimal, *, decimals: int = 0) -> str:
    quant = Decimal("1") if decimals == 0 else Decimal("1").scaleb(-decimals)
    rounded = value.quantize(quant, rounding=ROUND_HALF_UP)
    return f"{rounded:,.{decimals}f}"


def _deterministic_math_note(
    question: str,
    selected_docs: Sequence[EvidenceItem],
    financial_rows: Sequence[FinancialRow],
    fin_items: Sequence[EvidenceItem],
) -> str | None:
    """Compute simple exact Decimal arithmetic strictly from verified evidence."""
    lowered = question.lower()

    if (
        len(financial_rows) >= 2
        and len({r.company.lower() for r in financial_rows}) == 1
        and "revenue" in lowered
        and _YOY_REV_CHANGE_RE.search(lowered)
        and not _NON_TABLE_DOC_RE.search(lowered)
    ):
        prior_row, current_row = sorted(financial_rows, key=lambda r: r.year)[-2:]
        try:
            yoy = calculate_operating_margin_yoy(prior_row, current_row)
        except ValueError:
            yoy = None
        if yoy is not None and yoy.revenue_change_pct is not None:
            refs = " ".join(f"[{item.id}]" for item in fin_items[:2])
            direction = "increased" if yoy.revenue_change_abs >= 0 else "decreased"
            abs_val = abs(yoy.revenue_change_abs)
            pct_val = abs(yoy.revenue_change_pct)
            return (
                f"{yoy.company} total revenue {direction} by "
                f"${_format_decimal_amount(abs_val)} {yoy.current.unit} "
                f"({pct_val:.2f}%) from FY{yoy.prior_year} to FY{yoy.current_year}. {refs}".strip()
            )

    if not selected_docs:
        return None
    primary = selected_docs[0]
    amounts: list[tuple[Decimal, str]] = []
    for match in _CURRENCY_AMOUNT_RE.finditer(primary.text):
        raw_num = match.group("num").replace(",", "")
        unit = match.group("unit").lower()
        try:
            amounts.append((Decimal(raw_num), unit))
        except InvalidOperation:
            continue

    if len(amounts) == 2 and amounts[0][1] == amounts[1][1]:
        first, unit = amounts[0]
        second, _ = amounts[1]
        if _DIFF_QUESTION_RE.search(lowered):
            diff = first - second
            return (
                f"Difference: ${_format_decimal_amount(diff)} {unit} "
                f"(${_format_decimal_amount(first)} {unit} minus "
                f"${_format_decimal_amount(second)} {unit}). [{primary.id}]"
            )
        if _SUM_QUESTION_RE.search(lowered):
            total = first + second
            return (
                f"Combined total: ${_format_decimal_amount(total)} {unit} "
                f"(${_format_decimal_amount(first)} {unit} plus "
                f"${_format_decimal_amount(second)} {unit}). [{primary.id}]"
            )
        if _PCT_SHARE_RE.search(lowered) and max(first, second) > 0:
            part, whole = (first, second) if first < second else (second, first)
            decimals = 1 if "one decimal" in lowered else 2
            pct = (part / whole) * Decimal("100")
            return (
                f"Share: {_format_decimal_amount(pct, decimals=decimals)}% "
                f"(${_format_decimal_amount(part)} {unit} / "
                f"${_format_decimal_amount(whole)} {unit}). [{primary.id}]"
            )
    elif len(amounts) >= 3 and _PCT_SHARE_RE.search(lowered):
        whole_match = _WHOLE_REVENUE_RE.search(primary.text)
        if whole_match is not None:
            try:
                whole = Decimal(whole_match.group("num").replace(",", ""))
                whole_unit = whole_match.group("unit").lower()
            except InvalidOperation:
                whole = Decimal("0")
                whole_unit = ""
            if whole > 0:
                q_tokens = {
                    tok
                    for tok in _WORD_RE.findall(lowered)
                    if len(tok) >= 3
                    and tok
                    not in _EXCERPT_STOPWORDS
                    | {
                        "revenue",
                        "consolidated",
                        "percentage",
                        "percent",
                        "share",
                        "came",
                        "round",
                        "one",
                        "two",
                        "decimal",
                        "place",
                        "places",
                    }
                    and not re.fullmatch(r"fy\d{2,4}|\d{4}", tok)
                }
                best_part: tuple[int, Decimal, str] | None = None
                for sentence in _SENTENCE_SPLIT_RE.split(primary.text):
                    s_tokens = set(_WORD_RE.findall(sentence.lower()))
                    overlap = len(q_tokens & s_tokens)
                    if overlap == 0:
                        continue
                    for match in _CURRENCY_AMOUNT_RE.finditer(sentence):
                        m_unit = match.group("unit").lower()
                        if m_unit != whole_unit:
                            continue
                        try:
                            val = Decimal(match.group("num").replace(",", ""))
                        except InvalidOperation:
                            continue
                        if 0 < val < whole and (best_part is None or overlap > best_part[0]):
                            best_part = (overlap, val, m_unit)
                if best_part is not None:
                    _, part, unit = best_part
                    decimals = 1 if "one decimal" in lowered else 2
                    pct = (part / whole) * Decimal("100")
                    return (
                        f"Share: {_format_decimal_amount(pct, decimals=decimals)}% "
                        f"(${_format_decimal_amount(part)} {unit} / "
                        f"${_format_decimal_amount(whole)} {unit}). [{primary.id}]"
                    )
    return None


def validate_and_build_citations(
    claimed_citations: Sequence[QuotedClaim],
    evidence_by_id: Mapping[str, EvidenceItem],
) -> tuple[list[Citation], list[str]]:
    """Validate evidence IDs and exact verbatim quotes before building API citations."""
    valid: list[Citation] = []
    errors: list[str] = []
    seen: set[str] = set()

    for claim in claimed_citations:
        evidence_id = claim.evidence_id.strip()
        quote = claim.quote.strip()
        item = evidence_by_id.get(evidence_id)
        if item is None:
            errors.append(f"Unknown evidence ID: '{evidence_id}'")
            continue
        if not quote or quote not in item.text:
            errors.append(f"Quote for '{evidence_id}' is not an exact substring of the source text")
            continue
        if evidence_id in seen:
            continue
        seen.add(evidence_id)
        valid.append(
            Citation(
                id=item.id,
                kind=item.kind,
                title=item.title,
                excerpt=quote,
                url=item.url,
                company=item.company,
                year=item.year,
                page=item.page,
            )
        )
    return valid, errors


def _find_invalid_inline_ids(
    answer_text: str,
    valid_ids: set[str],
    known_ids: set[str],
) -> list[str]:
    _, problems = normalize_markers(answer_text, sorted(valid_ids))
    return problems
