"""Narrow, language-neutral checks on uncited numbers and explicit calendar dates.

Exact date matching is not semantic entailment. The guard only prevents newly
invented full dates, accepts equivalent unambiguous formats, and never guesses
the ordering of an ambiguous numeric day/month pair.
"""

from __future__ import annotations

import calendar
import re
import unicodedata
from collections.abc import Iterable
from datetime import date

_DIGIT = re.compile(r"\d")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_YEAR = r"\d{4}"
_DAY = r"\d{1,2}"
_MONTH_NAMES = {
    name.casefold(): number
    for number in range(1, 13)
    for name in (calendar.month_name[number], calendar.month_abbr[number])
}
_MONTH_PATTERN = "(?:" + "|".join(sorted(_MONTH_NAMES, key=len, reverse=True)) + r")\.?"
_ISO_RE = re.compile(rf"(?<![\d-])({_YEAR})([-/])({_DAY})\2({_DAY})(?![\d-])")
_NUMERIC_DATE_RE = re.compile(rf"(?<![\d-])({_DAY})([./-])({_DAY})\2({_YEAR})(?![\d-])")
_MONTH_FIRST_RE = re.compile(
    rf"\b({_MONTH_PATTERN})\s+({_DAY})(?:st|nd|rd|th)?[,]?\s+({_YEAR})\b",
    re.IGNORECASE,
)
_DAY_FIRST_RE = re.compile(
    rf"\b({_DAY})(?:st|nd|rd|th)?\s+({_MONTH_PATTERN})[,]?\s+({_YEAR})\b",
    re.IGNORECASE,
)


def _ascii_digits(text: str) -> str:
    return _DIGIT.sub(lambda match: str(unicodedata.decimal(match[0])), text)


def _number_references(text: str) -> set[str]:
    values: set[str] = set()
    for token in _NUMBER_RE.findall(_ascii_digits(text)):
        normalized = token
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+", token):
            normalized = token.replace(",", "")
        if re.fullmatch(r"\d+(?:\.\d+)?", normalized):
            whole, _, fractional = normalized.partition(".")
            whole = whole.lstrip("0") or "0"
            fractional = fractional.rstrip("0")
            values.add(f"{whole}.{fractional}" if fractional else whole)
        else:
            # Keep locale-ambiguous numeric formats exact rather than guessing.
            values.add(normalized)
    return values


def has_new_uncited_number(answer: str, supplied_context: str) -> bool:
    """Allow references to requested numbers, never new factual numbers in an abstention."""
    return bool(_number_references(answer) - _number_references(supplied_context))


def _calendar_date(year: str, month: str | int, day: str) -> str:
    try:
        return date(int(year), int(month), int(day)).isoformat()
    except ValueError:
        return "invalid"


def _dates(text: str) -> set[str]:
    text = _ascii_digits(text)
    found: set[str] = set()
    for match in _ISO_RE.finditer(text):
        found.add(_calendar_date(match[1], match[3], match[4]))
    for match in _NUMERIC_DATE_RE.finditer(text):
        first, second = int(match[1]), int(match[3])
        # If both interpretations are possible, preserve the literal ordering.
        if 1 <= first <= 12 and 1 <= second <= 12 and first != second:
            found.add(f"ambiguous:{match[4]}:{first}:{second}")
        elif first > 12:
            found.add(_calendar_date(match[4], second, match[1]))
        else:
            found.add(_calendar_date(match[4], first, match[3]))
    for match in _MONTH_FIRST_RE.finditer(text):
        found.add(_calendar_date(match[3], _MONTH_NAMES[match[1].rstrip(".").casefold()], match[2]))
    for match in _DAY_FIRST_RE.finditer(text):
        found.add(_calendar_date(match[3], _MONTH_NAMES[match[2].rstrip(".").casefold()], match[1]))
    return found


_AS_OF_REQUEST_RE = re.compile(r"\bas\s+of\s+(?:\*\*|__)?", re.IGNORECASE)
_AS_OF_PREFIX_RE = re.compile(r"^\s*(?:\*\*|__)?as\s+of\s+(?:\*\*|__)?", re.IGNORECASE)
_CONTEXT_SEPARATOR_RE = re.compile(r"^(?:\*\*|__)?\s*[,;:–—]\s*")


def _date_at(text: str, start: int) -> tuple[int, str] | None:
    """Read one full date at the given position, without searching later text."""
    normalized = _ascii_digits(text)
    for pattern in (_ISO_RE, _NUMERIC_DATE_RE, _MONTH_FIRST_RE, _DAY_FIRST_RE):
        if match := pattern.match(normalized, start):
            values = _dates(match[0])
            if len(values) == 1 and "invalid" not in values:
                return match.end(), next(iter(values))
    return None


def _without_requested_as_of_prefix(answer: str, question: str) -> str:
    """Only an explicit leading as-of condition can repeat a user-provided date."""
    requested = {
        found[1]
        for match in _AS_OF_REQUEST_RE.finditer(question)
        if (found := _date_at(question, match.end())) is not None
    }
    prefix = _AS_OF_PREFIX_RE.match(answer)
    contextual = _date_at(answer, prefix.end()) if prefix else None
    if contextual and contextual[1] in requested:
        # A separator marks the end of the condition. Remove this occurrence only:
        # the same date asserted as a cutoff/event later still requires citation.
        rest = answer[contextual[0] :]
        if _CONTEXT_SEPARATOR_RE.match(rest):
            return rest
    return answer


def has_unsupported_cited_date(answer: str, excerpts: Iterable[str], *, question: str = "") -> bool:
    """Require cited factual dates; an exact user-supplied as-of condition is context."""
    claims = _dates(_without_requested_as_of_prefix(answer, question))
    if not claims:
        return False
    cited = {value for excerpt in excerpts for value in _dates(excerpt)}
    return "invalid" in claims or bool(claims - cited)
