"""Conservative denomination and arithmetic checks for explicit monetary claims.

This is not general semantic entailment: a cited amount can still refer to a
different metric. It must, however, have the same explicit currency, or come
from a verified table result with that unit, or from checked cited arithmetic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal, DivisionByZero, InvalidOperation, localcontext
from typing import Any

from agentic_rag.models import Citation
from agentic_rag.parsers import parse_numeric_value
from agentic_rag.table_units import _CURRENCY_CODES, monetary_unit

Money = tuple[str, Decimal]
_NUMBER = r"[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d{1,15})(?:\.\d{1,8})?"
_SCALE = r"(?:thousand|million|billion|k|m|b)\b"
_AMOUNT = rf"{_NUMBER}(?:\s*{_SCALE})?"
_CODES = "|".join(sorted(_CURRENCY_CODES - {"try"})) + "|(?-i:TRY)"
_CURRENCY = rf"[$€£₹]|(?<!\w)(?:{_CODES})\b"
_CURRENCY_SUFFIX = rf"(?:US\s+dollars?|dollars?|euros?|pounds?|rupees?|{_CODES})\b"
_VALUE = rf"(?:(?:{_CURRENCY})\s*)?{_AMOUNT}(?:\s+{_CURRENCY_SUFFIX})?"
_AMOUNT_RE = re.compile(rf"(?<![\w.,])({_NUMBER})(?:\s*({_SCALE}))?(?!\d|[.,]\d)", re.I)
_MONEY_RE = re.compile(
    rf"(?P<prefix>{_CURRENCY})\s*(?P<prefix_amount>{_AMOUNT})(?!\d|[.,]\d)"
    rf"(?:\s+(?P<qualified>{_CURRENCY_SUFFIX}))?"
    rf"|(?<![\w.,])(?P<suffix_amount>{_AMOUNT})\s+(?P<suffix>{_CURRENCY_SUFFIX})",
    re.I,
)
_LABELLED_MONEY_RE = re.compile(
    rf"\b[\w-]+_(?P<unit>{_CODES})\s*=\s*(?:\$\s*)?(?P<amount>{_AMOUNT})(?!\d|[.,]\d)",
    re.I,
)
_OPERAND = rf"{_VALUE}(?:\s+per\s+seat(?:\s+per\s+month)?)?(?:\s+(?:seats?|months?|years?))?"
_OP = r"[×x*+−\-÷/]"
_FORMULA_RE = re.compile(
    rf"(?P<a>{_OPERAND})\s*(?P<op>{_OP})\s*(?P<b>{_OPERAND})"
    rf"(?:\s*(?P<op2>{_OP})\s*(?P<c>{_OPERAND}))?\s*=\s*(?P<result>{_VALUE})(?!\d|[.,]\d)",
    re.I,
)
_SCALES = {
    "k": 1000,
    "thousand": 1000,
    "m": 1000000,
    "million": 1000000,
    "b": 1000000000,
    "billion": 1000000000,
}
_CURRENCY_ALIASES = {
    "$": "usd",
    "dollar": "usd",
    "dollars": "usd",
    "us dollar": "usd",
    "us dollars": "usd",
    "€": "eur",
    "euro": "eur",
    "euros": "eur",
    "£": "gbp",
    "pound": "gbp",
    "pounds": "gbp",
    "₹": "inr",
    "rupee": "inr",
    "rupees": "inr",
}
_MONEY_OPERATIONS = {"sum", "avg", "mean", "min", "max", "diff"}


def _values(text: str) -> set[Decimal]:
    return {
        Decimal(match[1].replace(",", "").replace("−", "-"))
        * _SCALES.get((match[2] or "").lower(), 1)
        for match in _AMOUNT_RE.finditer(text)
    }


def _currency(label: str) -> str:
    key = " ".join(label.lower().split())
    return _CURRENCY_ALIASES.get(key, key)


def _currency_values(text: str) -> set[Money]:
    amounts: set[Money] = set()
    for match in _MONEY_RE.finditer(text):
        prefix = match["prefix"]
        currency = _currency(prefix or match["suffix"])
        if qualified := match["qualified"]:
            explicit = _currency(qualified)
            # A named dollar denomination can qualify a generic $ sign.
            if prefix == "$" and explicit in {"usd", "cad", "aud", "nzd", "sgd", "hkd", "twd"}:
                currency = explicit
            elif currency != explicit:
                currency = "ambiguous"
        amounts.update(
            (currency, amount)
            for amount in _values(match["prefix_amount"] or match["suffix_amount"])
        )
    return amounts


def _labelled_values(text: str) -> set[Money]:
    """A quoted CSV field like monthly_cost_usd=180 explicitly identifies its unit."""
    return {
        (match["unit"].lower(), amount)
        for match in _LABELLED_MONEY_RE.finditer(text)
        for amount in _values(match["amount"])
    }


def _scalar_values(text: str) -> set[Decimal]:
    # A stated price is not itself a count or generic multiplier.
    return _values(_MONEY_RE.sub(" ", _LABELLED_MONEY_RE.sub(" ", text)))


def contains_currency(text: str) -> bool:
    return bool(_MONEY_RE.search(text))


def _table_value(rows: Sequence[dict[str, Any]], column: str, raw: Any) -> Money | None:
    unit = monetary_unit(rows, column)
    amount = parse_numeric_value(raw)
    if unit is None or amount is None:
        return None
    currency, scale = unit
    return currency, amount * _SCALES.get(scale or "", 1)


def _table_rows(payload: Mapping[str, Any], *, is_calc: bool) -> list[dict[str, Any]]:
    return [{"data": row["values"]} for row in payload.get("inputs" if is_calc else "rows", [])]


def cited_table_money(
    citations: Iterable[Citation],
    calcs: Sequence[Mapping[str, Any]],
    row_queries: Sequence[Mapping[str, Any]],
) -> set[Money]:
    """Use successful, scoped table outputs, not unit guesses from unrelated numbers."""
    amounts: set[Money] = set()
    for citation in citations:
        if not re.fullmatch(r"(?:calc|tbl)-\d+", citation.id):
            continue
        kind, index = citation.id.split("-")
        payloads = calcs if kind == "calc" else row_queries
        if not 1 <= int(index) <= len(payloads):
            continue
        payload = payloads[int(index) - 1]
        if payload.get("document_id") != citation.document_id:
            continue
        rows = _table_rows(payload, is_calc=kind == "calc")
        if kind == "calc":
            column = str(payload["column"])
            if payload["operation"] in _MONEY_OPERATIONS:
                if value := _table_value(rows, column, payload.get("result")):
                    amounts.add(value)
            # Compare-group components are sums, even if the final ratio is unitless.
            if payload["operation"] in _MONEY_OPERATIONS or payload.get("compare_groups"):
                group_column = payload.get("group_by")
                for group in payload.get("groups") or []:
                    selected = [
                        row
                        for row in rows
                        if str(row["data"].get(group_column, "")).strip().casefold()
                        == str(group["group"]).strip().casefold()
                    ]
                    if selected and (value := _table_value(selected, column, group.get("result"))):
                        amounts.add(value)
        # Only visible, actually quoted row values may be borrowed from a table citation.
        for row in rows[:25]:
            for column, raw in row["data"].items():
                field = f"{column}={raw}"
                if re.search(rf"(?<!\w){re.escape(field)}(?=$|[,;\n])", citation.excerpt):
                    if value := _table_value([row], column, raw):
                        amounts.add(value)
    return amounts


def _operand(
    text: str, allowed: set[Money], scalar_values: set[Decimal]
) -> tuple[str | None, Decimal] | None:
    values = _values(text)
    if len(values) != 1:
        return None
    value = next(iter(values))
    money = _currency_values(text)
    if money:
        if len(money) != 1:
            return None
        currency, amount = next(iter(money))
        return (currency, amount) if (currency, amount) in allowed else None
    if value in scalar_values:
        return None, value
    currencies = {currency for currency, amount in allowed if amount == value}
    if len(currencies) == 1:
        return next(iter(currencies)), value
    return None


def _compute(
    a: tuple[str | None, Decimal], op: str, b: tuple[str | None, Decimal]
) -> tuple[str | None, Decimal] | None:
    ac, av = a
    bc, bv = b
    if op in "×xX*":
        return None if ac and bc else (ac or bc, av * bv)
    if op in "+-−":
        if ac != bc:
            return None
        return ac, av + bv if op == "+" else av - bv
    if bc:
        return (None, av / bv) if ac == bc else None
    return ac, av / bv


def has_unsupported_currency_claim(
    answer: str,
    excerpts: Iterable[str],
    question: str,
    *,
    structured_money: Iterable[Money] = (),
) -> bool:
    """Require denomination-matched cited amounts or verified, compatible arithmetic."""
    claims = _currency_values(answer)
    if not claims:
        return False
    quotes = list(excerpts)
    allowed = {
        amount
        for text in quotes
        for amount in _currency_values(_LABELLED_MONEY_RE.sub(" ", text)) | _labelled_values(text)
    }
    allowed.update(structured_money)
    allowed = {item for item in allowed if item[0] != "ambiguous"}
    scalar_values = {amount for text in quotes for amount in _scalar_values(text)}
    scalar_values.update(_scalar_values(question))
    # A calendar-year projection of a cited monthly rate has twelve months.
    if re.search(r"\b(?:annual\w*|year\w*)\b", question, re.I) and any(
        re.search(r"\b(?:monthly|per\s+month)\b", text, re.I) for text in quotes
    ):
        scalar_values.add(Decimal(12))

    for formula in _FORMULA_RE.finditer(answer):
        explicit = _currency_values(formula[0])
        if not explicit:
            continue
        left = _operand(formula["a"], allowed, scalar_values)
        right = _operand(formula["b"], allowed, scalar_values)
        result_values = _values(formula["result"])
        if left is None or right is None or len(result_values) != 1:
            return True
        # At least one input must be a previously verified monetary source/result.
        if left[0] is None and right[0] is None:
            return True
        try:
            with localcontext() as context:
                context.prec = 40
                computed = _compute(left, formula["op"], right)
                if computed is not None and formula["op2"]:
                    # Permit the common chained quantity/rate projection, or a
                    # second addition/subtraction; avoid ambiguous precedence.
                    if (formula["op"] in "+-−") != (formula["op2"] in "+-−"):
                        return True
                    third = _operand(formula["c"], allowed, scalar_values)
                    if third is None:
                        return True
                    computed = _compute(computed, formula["op2"], third)
        except (DivisionByZero, InvalidOperation):
            return True
        if computed is None or computed[1] != next(iter(result_values)):
            return True
        result_claim = _currency_values(formula["result"])
        if result_claim and (computed[0] is None or result_claim != {(computed[0], computed[1])}):
            return True
        if computed[0]:
            allowed.add((computed[0], computed[1]))
    return bool(claims - allowed)
