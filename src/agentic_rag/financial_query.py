"""Pure question, fiscal-year, and company scope resolution for legacy financial RAG."""

from __future__ import annotations

import re
from collections.abc import Sequence

from agentic_rag.models import EvidenceItem

_FY_RE = re.compile(r"\bFY\s*['’]?\s*(\d{4}|\d{2})\b", re.IGNORECASE)

_YEAR_RE = re.compile(
    r"(?<![$€£₹,.\d])\b(19\d{2}|20\d{2})\b(?![\d]|\.\d|\s*(?:million|billion|thousand|bps|percent|%)\b)",
    re.IGNORECASE,
)

_WORD_RE = re.compile(r"[a-z0-9]+")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_CAUSE_QUESTION = re.compile(r"\b(?:why|reason\w*|driv\w*|caus\w*|explain)\b", re.I)

_CAUSE_EVIDENCE = re.compile(r"\b(?:attribut\w*|due to|driven by|because)\b", re.I)

_NON_OPERATING_MARGIN_RE = re.compile(
    r"\b(?:gross|net|ebitda|contribution|product|segment|cloud)\s+margin\b", re.I
)

_EXPLICIT_LOCATION_SCOPE_RE = re.compile(
    r"\bspecifically\s+in\s+([^?;,]+?)(?=\s+(?:in|during|for)\s+(?:fy\s*)?\d|\s*[?;,]|$)",
    re.I,
)

_STANDALONE_MARGIN_SCOPE_RE = re.compile(
    r"\b((?:gross|net|operating|ebitda|contribution)\s+margin)(?:\s+percentage)?\s+"
    r"(?:of|for)\s+(.+?)\s+as\s+a\s+standalone\b",
    re.I,
)

_NON_TABLE_DOC_RE = re.compile(
    r"\b(?:eps|earnings\s+per\s+share|diluted|net\s+income|service\s+and\s+other|"
    r"cash\s+flow|property\s+and\s+equipment|capex|capital\s+expenditure\w*|"
    r"lease\w*|liabilit\w*|goodwill|activision|acquisit\w*|purchase\s+price|"
    r"consideration|geographic|united\s+states|other\s+countr\w*|"
    r"gross\s+margin|cloud|azure|copilot|standalone|datacenter\w*|washington|"
    r"offset|pressure|downward|driver\w*|preliminary|allocation|"
    r"why|reason\w*|explain|segment\w*|note\w*)\b",
    re.I,
)

_GENERIC_COMPANY_TOKENS = frozenset(
    {
        "inc",
        "corp",
        "corporation",
        "co",
        "company",
        "ltd",
        "limited",
        "llc",
        "plc",
        "group",
        "holdings",
        "components",
        "technologies",
        "systems",
        "solutions",
        "industries",
        "the",
    }
)

_MARGIN_KEYWORDS = (
    "operating margin",
    "margin",
    "yoy",
    "year-over-year",
    "year over year",
    "basis point",
    "bps",
    "profitability",
)

_FINANCIAL_KEYWORDS = (
    *_MARGIN_KEYWORDS,
    "revenue",
    "sales",
    "operating profit",
    "operating income",
    "ebit",
    "financial",
    "profitability",
)

_YOY_KEYWORDS = (
    "yoy",
    "year-over-year",
    "year over year",
    "compare",
    "comparison",
    "versus",
    " vs ",
    "vs.",
    "change",
    "expand",
    "expanded",
    "expansion",
    "improve",
    "improved",
    "decline",
    "declined",
    "moved",
)


def _expand_two_digit_year(two_digits: int) -> int:
    return 2000 + two_digits if two_digits <= 69 else 1900 + two_digits


def extract_years(text: str) -> list[int]:
    """Extract sorted unique calendar/fiscal years mentioned in text (e.g., FY24, 2025)."""
    found: set[int] = set()
    for match in _FY_RE.finditer(text):
        raw = match.group(1)
        year = int(raw) if len(raw) == 4 else _expand_two_digit_year(int(raw))
        if 1900 <= year <= 2100:
            found.add(year)
    for match in _YEAR_RE.finditer(text):
        year = int(match.group(1))
        if 1900 <= year <= 2100:
            found.add(year)
    return sorted(found)


def _is_margin_question(question: str) -> bool:
    lowered = question.lower()
    if "operating margin" in lowered:
        return True
    if _NON_OPERATING_MARGIN_RE.search(lowered) or "standalone" in lowered:
        return False
    return any(term in lowered for term in _MARGIN_KEYWORDS)


def _missing_explicit_scope(question: str, evidence: Sequence[EvidenceItem]) -> bool:
    """Require document support for explicit geographic or standalone margin scope."""
    location = _EXPLICIT_LOCATION_SCOPE_RE.search(question)
    standalone = _STANDALONE_MARGIN_SCOPE_RE.search(question)
    if location is None and standalone is None:
        return False

    def contains(text: str, phrase: str) -> bool:
        return bool(re.search(rf"\b{re.escape(phrase.strip())}\b", text, re.I))

    documents = [item.text for item in evidence if item.kind == "document"]
    if location is not None and not any(contains(text, location[1]) for text in documents):
        return True
    if standalone is not None:
        metric, subject = standalone.groups()
        return not any(
            contains(sentence, subject) and contains(sentence, metric)
            for text in documents
            for sentence in _SENTENCE_SPLIT_RE.split(text)
        )
    return False


def _needs_document_evidence(question: str) -> bool:
    """Return True when the question asks for fields outside financials.csv."""
    return bool(_NON_TABLE_DOC_RE.search(question))


def _is_financial_question(question: str) -> bool:
    if _is_margin_question(question):
        return True
    lowered = question.lower()
    if _NON_OPERATING_MARGIN_RE.search(lowered) and "revenue" not in lowered:
        return False
    return any(term in lowered for term in _FINANCIAL_KEYWORDS if term not in _MARGIN_KEYWORDS)


def _is_yoy_question(question: str, years: Sequence[int]) -> bool:
    if len(years) >= 2:
        return True
    lowered = f" {question.lower()} "
    return any(term in lowered for term in _YOY_KEYWORDS)


def _resolve_company_from_question(
    question: str,
    known_companies: Sequence[str],
) -> str | None:
    lowered = question.lower()
    exact_matches = [name for name in known_companies if name.lower() in lowered]
    if exact_matches:
        return max(exact_matches, key=len)

    q_tokens = set(_WORD_RE.findall(lowered))
    partial_matches: list[str] = []
    for name in known_companies:
        distinctive = [
            tok
            for tok in _WORD_RE.findall(name.lower())
            if len(tok) >= 4 and tok not in _GENERIC_COMPANY_TOKENS
        ]
        if distinctive and any(tok in q_tokens for tok in distinctive):
            partial_matches.append(name)
    if len(partial_matches) == 1:
        return partial_matches[0]
    return None
