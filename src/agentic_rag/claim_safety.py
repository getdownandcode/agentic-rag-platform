"""Narrow, language-neutral checks on uncited numbers and explicit calendar dates.

Exact date matching is not semantic entailment. The guard only prevents newly
invented full dates, accepts equivalent unambiguous formats, and never guesses
the ordering of an ambiguous numeric day/month pair.
"""

from __future__ import annotations

import calendar
import json
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal, InvalidOperation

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


# --- Conservative quantity and polarity checks ---------------------------------

_WORD_NUMBERS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}
_NUM_TOKEN = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|" + "|".join(_WORD_NUMBERS) + r")"
_UNIT_TOKEN = (
    r"percentage\s+points?|percent(?:age)?s?|percentage|seconds?|secs?|minutes?|mins?"
    r"|hours?|hrs?|days?|weeks?|months?|years?|pp"
)
_UNIT_FAMILY = {
    "second": "second",
    "seconds": "second",
    "sec": "second",
    "secs": "second",
    "minute": "minute",
    "minutes": "minute",
    "min": "minute",
    "mins": "minute",
    "hour": "hour",
    "hours": "hour",
    "hr": "hour",
    "hrs": "hour",
    "day": "day",
    "days": "day",
    "week": "week",
    "weeks": "week",
    "month": "month",
    "months": "month",
    "year": "year",
    "years": "year",
    "percent": "percent",
    "percents": "percent",
    "percentage": "percent",
    "percentages": "percent",
    "percentage point": "percentage_point",
    "percentage points": "percentage_point",
    "pp": "percentage_point",
}
_TIME_SECONDS = {"second": 1, "minute": 60, "hour": 3600, "day": 86400, "week": 604800}
_MONTH_FACTORS = {"month": 1, "year": 12}
_PERCENT_FAMILIES = frozenset({"percent", "percentage_point"})
_QTY_RE = re.compile(
    rf"(?<![\w$€£¥])(?P<num>{_NUM_TOKEN})(?![\w])"
    rf"(?:(?P<pct>\s*%)|(?P<sep>\s*-\s*|\s+)(?:(?P<mod>calendar|business|working)\s+)?"
    rf"(?P<unit>{_UNIT_TOKEN})(?!\w))",
    re.IGNORECASE,
)
_RANGE_RE = re.compile(
    rf"(?<![\w$€£¥])(?P<a>{_NUM_TOKEN})(?:\s*[-–—]\s*|\s+to\s+)(?P<b>{_NUM_TOKEN})"
    rf"(?:(?P<pct>\s*%)|(?P<sep>\s*-\s*|\s+)(?:(?P<mod>calendar|business|working)\s+)?"
    rf"(?P<unit>{_UNIT_TOKEN})(?!\w))",
    re.IGNORECASE,
)
_CURRENCY_RE = re.compile(r"[$€£¥]|\b(?:USD|EUR|GBP|JPY|INR|CAD|AUD)\b", re.IGNORECASE)


@dataclass(frozen=True)
class _QuantityClaim:
    number: Decimal
    family: str
    modifier: str | None
    start: int = 0
    end: int = 0


def _parse_decimal(token: str) -> Decimal | None:
    raw = token.strip().lower().replace(",", "")
    if raw in _WORD_NUMBERS:
        return Decimal(_WORD_NUMBERS[raw])
    try:
        return Decimal(raw)
    except InvalidOperation:
        return None


def _format_number(value: Decimal) -> str:
    normalized = value.normalize()
    if normalized == 0:
        return "0"
    if normalized == normalized.to_integral():
        return format(normalized.quantize(Decimal(1)), "f")
    return format(normalized, "f")


def _unit_claim_parts(match: re.Match[str]) -> tuple[str, str | None] | None:
    if match.groupdict().get("pct"):
        return "percent", None
    unit = " ".join(match.group("unit").lower().split())
    family = _UNIT_FAMILY.get(unit)
    if family is None:
        return None
    modifier = match.groupdict().get("mod")
    if family != "day":
        modifier = None
    return family, (
        "business"
        if modifier and modifier.lower() == "working"
        else modifier.lower()
        if modifier
        else None
    )


def _extract_quantity_claims(text: str) -> list[_QuantityClaim]:
    normalized = _ascii_digits(text)
    claims: list[_QuantityClaim] = []
    for match in _RANGE_RE.finditer(normalized):
        parts = _unit_claim_parts(match)
        if parts is None:
            continue
        family, modifier = parts
        for key in ("a", "b"):
            number = _parse_decimal(match.group(key))
            if number is None:
                continue
            raw_match = _QTY_RE.match(normalized, match.start() if key == "a" else match.start("b"))
            start, end = raw_match.span() if raw_match else match.span()
            claims.append(_QuantityClaim(number, family, modifier, start, end))
    for match in _QTY_RE.finditer(normalized):
        parts = _unit_claim_parts(match)
        if parts is None:
            continue
        number = _parse_decimal(match.group("num"))
        if number is None:
            continue
        family, modifier = parts
        claims.append(_QuantityClaim(number, family, modifier, *match.span()))
    return claims


def _claim_text(claim: _QuantityClaim) -> str:
    number = _format_number(claim.number)
    if claim.family == "percent":
        return f"{number}%"
    if claim.family == "percentage_point":
        return f"{number} percentage points"
    suffix = "" if claim.number == 1 else "s"
    modifier = f"{claim.modifier} " if claim.modifier else ""
    return f"{number} {modifier}{claim.family}{suffix}"


def _canonical_quantity(claim: _QuantityClaim) -> tuple[str, Decimal]:
    if claim.family in _TIME_SECONDS:
        return "seconds", claim.number * _TIME_SECONDS[claim.family]
    if claim.family in _MONTH_FACTORS:
        return "months", claim.number * _MONTH_FACTORS[claim.family]
    return claim.family, claim.number


def _compatible_claim(left: _QuantityClaim, right: _QuantityClaim) -> bool:
    if left.modifier is not None and right.modifier is not None:
        if left.modifier != right.modifier:
            return False
    return _canonical_quantity(left) == _canonical_quantity(right)


def _in_currency_formula(text: str, start: int, end: int) -> bool:
    boundaries = [i for i, char in enumerate(text) if char in ".\n;!?"]
    left = max((i for i in boundaries if i < start), default=-1) + 1
    right = min((i for i in boundaries if i >= end), default=len(text))
    segment = text[left:right]
    if "=" not in segment or not _CURRENCY_RE.search(segment):
        return False
    before = text[max(left, start - 8) : start]
    after = text[end : min(right, end + 12)]
    return (
        "=" in after[:8]
        or bool(re.search(r"[×xX*]\s*$", before))
        or bool(re.match(r"\s*[×xX*=]", after))
    )


def _decimal_numbers(text: str) -> list[Decimal]:
    numbers: list[Decimal] = []
    for token in _NUMBER_RE.findall(_ascii_digits(text)):
        value = _parse_decimal(token)
        if value is not None:
            numbers.append(value)
    return numbers


def _rounded_number_match(claimed: Decimal, context: Decimal) -> bool:
    if claimed == context:
        return True
    exponent = claimed.as_tuple().exponent
    decimals = max(0, -exponent) if isinstance(exponent, int) else 0
    quantum = Decimal(1).scaleb(-decimals)
    for rounding in (ROUND_HALF_UP, ROUND_HALF_EVEN):
        try:
            if context.quantize(quantum, rounding=rounding) == claimed:
                return True
        except InvalidOperation:
            continue
    return False


_STRUCTURED_METADATA_KEYS = frozenset(
    {
        "row_number",
        "header_row",
        "limit",
        "total_rows",
        "returned_rows",
        "matched_rows",
        "row_start",
        "row_end",
    }
)
_ROW_PREFIX_RE = re.compile(r"(?m)^\s*Row\s+\d+\s*:\s*")
_CONTRAST_PREFIX_RE = re.compile(
    r"(?:\b(?:not|no|never)\b|\binstead\s+of\b|\brather\s+than\b|\bvs\.?\b|\bversus\b|≠)"
    r"[\s,]*(?:(?:the|a|an|any|just|even|actually|really)\s+)?$",
    re.IGNORECASE,
)


def _sanitize_structured_context(text: str) -> str:
    """Drop table/row metadata keys if a structured context payload is JSON."""
    if not text.strip():
        return ""
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return text

    def clean(node: object) -> object:
        if isinstance(node, dict):
            return {
                key: clean(value)
                for key, value in node.items()
                if str(key).lower() not in _STRUCTURED_METADATA_KEYS
            }
        if isinstance(node, list):
            return [clean(item) for item in node]
        return node

    return json.dumps(clean(payload), ensure_ascii=False, default=str)


def _claim_is_negated_or_contrasted(text: str, claim: _QuantityClaim) -> bool:
    prefix = text[max(0, claim.start - 48) : claim.start]
    prefix = re.split(r"[.!?;\n]", prefix)[-1]
    return bool(_CONTRAST_PREFIX_RE.search(prefix))


def unsupported_quantity_claims(
    answer: str,
    excerpts: Iterable[str],
    *,
    question: str = "",
    structured_context: str = "",
    skip_percentage_check: bool = False,
) -> list[str]:
    """Return explicit measurable claims not grounded by cites or cited tables."""
    quotes = list(excerpts)
    normalized_answer = _ascii_digits(answer)
    claims = [
        claim
        for claim in _extract_quantity_claims(normalized_answer)
        if not _in_currency_formula(normalized_answer, claim.start, claim.end)
    ]
    if not claims:
        return []
    context_text = _sanitize_structured_context(structured_context)
    pool: list[_QuantityClaim] = []
    for text in [*quotes, context_text]:
        pool.extend(_extract_quantity_claims(text))
        # Unit-bearing table headers carry meaning; an unrelated bare row value
        # must never authorize an arbitrary duration or percentage.
        for match in re.finditer(
            r'["\w -]*[_ ](?P<unit>seconds?|minutes?|hours?|days?|weeks?|months?|years?|percent)'
            r'[" ]*\s*[:=]\s*[" ]*'
            r"(?P<number>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\w.]|,\d)",
            text,
            re.I,
        ):
            pool.extend(_extract_quantity_claims(f"{match['number']} {match['unit']}"))
    question_claims = _extract_quantity_claims(question)
    # Only calculation results can authorize a derived rounded percentage.
    # Plain table cells have no implicit measurement dimension.
    contextual_numbers: list[Decimal] = []
    try:
        calculation = json.loads(context_text)
    except (ValueError, TypeError):
        calculation = None
    calculations = calculation if isinstance(calculation, list) else [calculation]
    for item in calculations:
        if not isinstance(item, dict):
            continue
        if "result" in item:
            contextual_numbers.extend(_decimal_numbers(str(item["result"])))
        for group in item.get("groups") or []:
            if isinstance(group, dict) and "result" in group:
                contextual_numbers.extend(_decimal_numbers(str(group["result"])))
    unsupported: list[str] = []
    seen: set[str] = set()
    for claim in claims:
        if skip_percentage_check and claim.family in _PERCENT_FAMILIES:
            continue
        if any(_compatible_claim(claim, other) for other in pool):
            continue
        if claim.family in _PERCENT_FAMILIES and any(
            _rounded_number_match(claim.number, value) for value in contextual_numbers
        ):
            continue
        if any(_compatible_claim(claim, other) for other in question_claims) and (
            _claim_is_negated_or_contrasted(normalized_answer, claim)
        ):
            continue
        text = _claim_text(claim)
        if text not in seen:
            seen.add(text)
            unsupported.append(text)
    return unsupported


def has_unsupported_quantity_claim(
    answer: str,
    excerpts: Iterable[str],
    *,
    question: str = "",
    structured_context: str = "",
    skip_percentage_check: bool = False,
) -> bool:
    """Detect changed durations, counts with explicit units, and percentages."""
    return bool(
        unsupported_quantity_claims(
            answer,
            excerpts,
            question=question,
            structured_context=structured_context,
            skip_percentage_check=skip_percentage_check,
        )
    )


_POLARITY_STOPWORDS = frozenset(
    """
    a an the and or but nor of to in on at for with by from as is are was were be been being
    this that these those it its their our your his her any all each every such amount limit
    policy document source evidence information following statement terms term into over under
    about than per also only more most other another same very just if then when while which
    who whom what how where has have had will would should could does do did not no never
    without unless except may might can shall must to from there here we you they he she i
    please clause section page row line tier severity
    """.split()
)
_POLARITY_EXCLUDE = frozenset(
    {
        "include",
        "includes",
        "included",
        "including",
        "exclude",
        "excludes",
        "excluded",
        "excluding",
        "cover",
        "covers",
        "covered",
        "covering",
        "reimbursable",
        "reimbursed",
        "reimburse",
        "reimbursement",
        "refundable",
        "refunded",
        "refund",
        "eligible",
        "eligibility",
        "claimable",
        "claim",
        "claimed",
        "allowed",
        "allow",
        "permitted",
        "permit",
        "authorized",
        "authorised",
        "prohibited",
        "forbidden",
        "banned",
        "cannot",
        "may",
        "can",
        "could",
        "must",
        "shall",
        "not",
        "never",
        "non",
        "without",
    }
)


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ches", "shes", "xes", "zes", "sses")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    if len(word) > 5 and word.endswith("ing"):
        base = word[:-3]
        if len(base) > 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if len(word) > 4 and word.endswith("ed"):
        base = word[:-2]
        if len(base) > 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    return word


def _content_tokens(text: str, *, extra_exclude: Iterable[str] = ()) -> set[str]:
    excluded = {_stem(word) for word in (*_POLARITY_EXCLUDE, *extra_exclude)}
    tokens: set[str] = set()
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in _POLARITY_STOPWORDS or word.isdigit() or len(word) < 2:
            continue
        stemmed = _stem(word)
        if stemmed in excluded:
            continue
        tokens.add(stemmed)
    return tokens


_ANSWER_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|excludes?|excluded|excluding|doesn't|don't|does\s+not|do\s+not"
    r"|cannot|can't|isn't|aren't|won't|neither|nor|without|only\s+if|unless|except"
    r"|prohibited|forbidden|banned)\b",
    re.IGNORECASE,
)
_APPROVAL_LESS_RE = re.compile(
    r"\bwithout\s+(?:(?:prior|written|advance|explicit|additional)\s+)?approval\b",
    re.IGNORECASE,
)
_SOURCE_EXCLUSION_RE = re.compile(
    r"\b(?:excludes?|excluded|excluding|does\s+not\s+include|doesn't\s+include"
    r"|do\s+not\s+include|don't\s+include|is\s+not\s+included|are\s+not\s+included"
    r"|isn't\s+included|aren't\s+included|not\s+included|does\s+not\s+cover"
    r"|doesn't\s+cover|do\s+not\s+cover|don't\s+cover|not\s+covered|without)\b",
    re.IGNORECASE,
)
_ANSWER_INCLUSION_ACTIVE_RE = re.compile(
    r"\b(?:includes?|including|covers?|covered)\s+(?P<obj>[^.;:!?]+)", re.IGNORECASE
)
_ANSWER_INCLUSION_PASSIVE_RE = re.compile(
    r"(?P<subj>[A-Za-z][A-Za-z\s,-]{0,80}?)\s+(?:is|are|be)\s+(?:included|covered)\b",
    re.IGNORECASE,
)
_NEGATED_PREDICATE_RE = re.compile(
    r"\b(?:(?:is|are|was|were|be|will|remains?|shall)\s+)?"
    r"(?:not|never|non[-\s]?|won't|isn't|aren't)\s*(?:be\s+)?(?:(?:fully|generally|typically)\s+)?"
    r"(?P<pred>reimbursable|reimbursed|refundable|refunded|allowed|permitted|eligible|covered"
    r"|claimable)\b",
    re.IGNORECASE,
)
_PROHIBITION_RE = re.compile(
    r"\b(?:prohibited|forbidden|banned)\b(?:\s+from)?"
    r"|\b(?:cannot|can\s+not|can't|may\s+not|must\s+not|shall\s+not)\b"
    r"|\b(?:not\s+allowed|not\s+permitted)\s+to\b",
    re.IGNORECASE,
)
_POSITIVE_PREDICATE_RE = re.compile(
    r"\b(?:reimbursable|reimbursed|refundable|refunded|allowed|permitted|eligible|covered"
    r"|claimable)\b",
    re.IGNORECASE,
)
_POSITIVE_MODAL_RE = re.compile(r"\b(?:may|can|must|shall)\b", re.IGNORECASE)
_APPROVAL_REQUIRED_RE = re.compile(
    r"\b(?:must|are\s+required\s+to|is\s+required\s+to|requires?|need\s+to|needs\s+to)\b"
    r"[^.;]{0,40}?\b(?:obtain|get|secure|have|seek|receive)?\s*"
    r"(?:(?:prior|written|advance|explicit)\s+)*approval\b",
    re.IGNORECASE,
)
_MAY_WITHOUT_APPROVAL_RE = re.compile(
    r"\b(?:may|can|is\s+allowed\s+to|are\s+allowed\s+to)\b.*"
    r"\bwithout\s+(?:(?:prior|written|advance|explicit|additional)\s+)?approval\b",
    re.IGNORECASE,
)
_REIMBURSEMENT_WORDS = frozenset(
    {
        "reimbursable",
        "reimbursed",
        "reimburse",
        "reimbursement",
        "refundable",
        "refunded",
        "refund",
        "eligible",
        "eligibility",
        "covered",
        "cover",
        "claimable",
        "claim",
        "claimed",
    }
)
_PERMISSION_WORDS = frozenset(
    {"allowed", "allow", "permitted", "permit", "authorized", "authorised", "may", "can"}
)


def _clauses(text: str) -> list[str]:
    cleaned = re.sub(r"\[\d+\]|\[[A-Za-z]+-\d+\]", " ", text)
    cleaned = cleaned.replace("’", "'").replace("**", " ")
    parts = re.split(
        r"(?<=[.!?])\s+|[;\n]+|,?\s+(?:but|while|whereas)\s+|"
        r",\s+and\s+(?=[A-Za-z][^.!?]{0,48}\b"
        r"(?:is|are|was|were|will|may|can|must|shall|includes?|excludes?|covers?|"
        r"allows?|permits?|prohibits?|forbids?|requires?|remains?)\b)",
        cleaned,
        flags=re.I,
    )
    return [part.strip() for part in parts if part.strip()]


def _clause_without_approval_less(clause: str) -> str:
    return _APPROVAL_LESS_RE.sub(" ", clause)


def _answer_clause_negated(clause: str) -> bool:
    return bool(_ANSWER_NEGATION_RE.search(_clause_without_approval_less(clause)))


def _inclusion_objects(clause: str) -> list[set[str]]:
    objects: list[set[str]] = []
    for match in _ANSWER_INCLUSION_ACTIVE_RE.finditer(clause):
        tokens = _content_tokens(match.group("obj"))
        if tokens:
            objects.append(tokens)
    for match in _ANSWER_INCLUSION_PASSIVE_RE.finditer(clause):
        tokens = _content_tokens(match.group("subj"))
        if tokens:
            objects.append(tokens)
    return objects


def _exclusion_objects(clause: str) -> list[set[str]]:
    objects: list[set[str]] = []
    # Passive exclusions have their object before the predicate, not after it.
    passive = re.search(
        r"(?P<subj>[A-Za-z][A-Za-z\s,-]{0,80}?)\s+(?:is|are|was|were)\s+"
        r"(?:excluded|not\s+(?:included|covered))\b",
        clause,
        re.I,
    )
    if passive:
        tokens = _content_tokens(passive.group("subj"))
        if tokens:
            objects.append(tokens)
    for match in _SOURCE_EXCLUSION_RE.finditer(clause):
        tail = clause[match.end() :]
        tail = re.split(r"[,.;:!?]", tail, maxsplit=1)[0]
        tokens = _content_tokens(tail)
        if tokens:
            objects.append(tokens)
    return objects


def _objects_overlap(left: set[str], right: set[str]) -> bool:
    if not left or not right:
        return False
    overlap = left & right
    if not overlap:
        return False
    if len(left) <= 2 or len(right) <= 2:
        return True
    return len(overlap) >= 2 or overlap == left or overlap == right


def _topics_match(left: set[str], right: set[str]) -> bool:
    if not left or not right:
        return False
    overlap = left & right
    if not overlap:
        return False
    if len(overlap) >= 2:
        return True
    if len(left) <= 1 and len(right) <= 2:
        return True
    return len(right) <= 1 and len(left) <= 2


def _predicate_classes(text: str) -> set[str]:
    classes: set[str] = set()
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in _REIMBURSEMENT_WORDS:
            classes.add("reimbursement")
        if word in _PERMISSION_WORDS:
            classes.add("permission")
    return classes


def _positive_classes(clause: str) -> set[str]:
    classes: set[str] = set()
    for match in _POSITIVE_PREDICATE_RE.finditer(clause):
        classes.update(_predicate_classes(match.group(0)))
    if _POSITIVE_MODAL_RE.search(clause):
        classes.add("permission")
    return classes


@dataclass(frozen=True)
class _SourcePolarity:
    kind: str
    classes: frozenset[str]
    tokens: frozenset[str]


@dataclass(frozen=True)
class _SourcePositive:
    classes: frozenset[str]
    tokens: frozenset[str]


def _source_polarity_items(
    clauses: list[str],
) -> tuple[list[_SourcePolarity], list[_SourcePositive]]:
    negatives: list[_SourcePolarity] = []
    positives: list[_SourcePositive] = []
    for clause in clauses:
        exclusion = _SOURCE_EXCLUSION_RE.search(clause)
        negated_pred = _NEGATED_PREDICATE_RE.search(clause)
        prohibition = _PROHIBITION_RE.search(clause)
        approval_required = _APPROVAL_REQUIRED_RE.search(clause)
        if exclusion or negated_pred or prohibition or approval_required:
            if approval_required and not (exclusion or negated_pred or prohibition):
                negatives.append(
                    _SourcePolarity(
                        "approval",
                        frozenset({"approval"}),
                        frozenset(
                            _content_tokens(
                                clause,
                                extra_exclude=(
                                    "obtain",
                                    "get",
                                    "secure",
                                    "seek",
                                    "receive",
                                    "approval",
                                    "written",
                                    "prior",
                                    "advance",
                                    "required",
                                    "require",
                                    "needs",
                                    "need",
                                ),
                            )
                        ),
                    )
                )
                continue
            classes: set[str] = set()
            if negated_pred:
                classes.update(_predicate_classes(negated_pred.group("pred")))
            if prohibition:
                classes.add("permission")
            if exclusion:
                classes.add("exclusion")
            if not classes:
                continue
            negatives.append(
                _SourcePolarity(
                    "polarity",
                    frozenset(classes),
                    frozenset(_content_tokens(clause)),
                )
            )
            continue
        if not _ANSWER_NEGATION_RE.search(clause):
            positive_classes = _positive_classes(clause)
            if positive_classes:
                positives.append(
                    _SourcePositive(
                        frozenset(positive_classes),
                        frozenset(_content_tokens(clause)),
                    )
                )
    return negatives, positives


def _polarity_reasons(
    answer: str,
    excerpts: Iterable[str],
    *,
    allow_conflicting_sources: bool = False,
) -> list[str]:
    if allow_conflicting_sources:
        return []
    quotes = list(excerpts)
    answer_clauses = _clauses(answer)
    source_clauses = [clause for quote in quotes for clause in _clauses(quote)]
    reasons: list[str] = []

    source_exclusions: list[set[str]] = []
    source_inclusions: list[set[str]] = []
    for clause in source_clauses:
        if _SOURCE_EXCLUSION_RE.search(clause):
            source_exclusions.extend(_exclusion_objects(clause))
        elif not _ANSWER_NEGATION_RE.search(clause):
            source_inclusions.extend(_inclusion_objects(clause))

    for clause in answer_clauses:
        if _answer_clause_negated(clause):
            continue
        for answer_object in _inclusion_objects(clause):
            for source_object in source_exclusions:
                if not _objects_overlap(source_object, answer_object):
                    continue
                if any(
                    _objects_overlap(source_object, positive)
                    or _objects_overlap(answer_object, positive)
                    for positive in source_inclusions
                ):
                    continue
                if "exclusion" not in reasons:
                    reasons.append("exclusion")

    negatives, positives = _source_polarity_items(source_clauses)
    for clause in answer_clauses:
        approval_less = _APPROVAL_LESS_RE.search(clause)
        if approval_less and _MAY_WITHOUT_APPROVAL_RE.search(clause):
            answer_tokens = _content_tokens(clause)
            for source in negatives:
                if source.kind != "approval":
                    continue
                if not _topics_match(set(source.tokens), answer_tokens):
                    continue
                if any(
                    "permission" in positive.classes
                    and _topics_match(set(source.tokens), set(positive.tokens))
                    for positive in positives
                ):
                    continue
                if "negation" not in reasons:
                    reasons.append("negation")
        if _answer_clause_negated(clause):
            continue
        positive_classes = _positive_classes(clause)
        if not positive_classes:
            continue
        answer_tokens = _content_tokens(clause)
        for source in negatives:
            if source.kind != "polarity":
                continue
            if not (set(source.classes) & positive_classes):
                continue
            if not _topics_match(set(source.tokens), answer_tokens):
                continue
            if any(
                set(positive.classes) & set(source.classes)
                and _topics_match(set(source.tokens), set(positive.tokens))
                for positive in positives
            ):
                continue
            if "negation" not in reasons:
                reasons.append("negation")
    return reasons


def has_polarity_contradiction(
    answer: str,
    excerpts: Iterable[str],
    *,
    allow_conflicting_sources: bool = False,
) -> bool:
    """Detect only direct inclusion/exclusion or permission flips on shared topics."""
    return bool(
        _polarity_reasons(answer, excerpts, allow_conflicting_sources=allow_conflicting_sources)
    )


def find_claim_support_errors(
    answer: str,
    excerpts: Iterable[str],
    *,
    question: str = "",
    structured_money: Iterable[tuple[str, Decimal]] | None = None,
    structured_context: str = "",
    allow_conflicting_sources: bool = False,
    skip_percentage_check: bool = False,
) -> list[str]:
    """Unified claim-support validation returning concise repair-oriented errors."""
    from agentic_rag.numeric_grounding import has_unsupported_currency_claim

    quotes = list(excerpts)
    errors: list[str] = []
    if has_unsupported_currency_claim(
        answer, quotes, question, structured_money=structured_money or ()
    ):
        errors.append("A monetary amount lacks cited inputs or checked arithmetic.")
    if has_unsupported_cited_date(answer, quotes, question=question):
        errors.append("An explicit date is not present in the cited evidence.")
    quantity_errors = unsupported_quantity_claims(
        answer,
        quotes,
        question=question,
        structured_context=structured_context,
        skip_percentage_check=skip_percentage_check,
    )
    for claim in quantity_errors[:3]:
        errors.append(f"Quantity claim '{claim}' is not present in the cited evidence.")
    if len(quantity_errors) > 3:
        errors.append(
            f"{len(quantity_errors) - 3} more quantity claim(s) are not present in the cited evidence."
        )
    if _polarity_reasons(answer, quotes, allow_conflicting_sources=allow_conflicting_sources):
        errors.append(
            "The answer appears to contradict an exclusion or negation stated in the cited evidence."
        )
    return errors
