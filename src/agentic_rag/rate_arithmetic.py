"""Bounded dimension-aware parsing and verification of cited rate products."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, localcontext

from agentic_rag.money_values import (
    _AMOUNT,
    _LABELLED_MONEY_RE,
    _MONEY_RE,
    _VALUE,
    Money,
    _currency_values,
    _values,
)

# A bounded vocabulary makes slash notation unambiguous: '/' before a
# known unit is a rate denominator, whereas '/' before a number divides.
_UNIT = r"(?:seats?|users?|licenses?|members?|items?|units?|hours?|days?|weeks?|months?|years?)"
_RATE_UNIT = rf"(?:\s*(?:/\s*|\bper\s+){_UNIT}\b)"
_PERIOD = r"(?:hourly|daily|weekly|monthly|annually|yearly)"
_OPERAND = rf"{_VALUE}(?:{_RATE_UNIT}){{0,2}}(?:\s+(?:{_UNIT}|{_PERIOD})\b)?"
_OP = r"(?:[×x*+−\-÷/]|\b(?:times|multiplied by|at|for)\b)"
_EQUAL = r"(?:=|\b(?:equals|comes to|amounts to|is)\b)"
_FORMULA_RE = re.compile(
    rf"(?P<a>{_OPERAND})\s*(?P<op>{_OP})\s*(?P<b>{_OPERAND})"
    rf"(?:\s*(?P<op2>{_OP})\s*(?P<c>{_OPERAND}))?\s*{_EQUAL}\s*(?P<result>{_OPERAND})(?!\d|[.,]\d)",
    re.I,
)
_PRODUCT = r"(?:[×x*]|\btimes\b|\bmultiplied by\b)"
_REVERSED_PRODUCT_RE = re.compile(
    rf"(?P<result>{_OPERAND})\s*\(\s*(?P<expression>{_OPERAND}\s*{_PRODUCT}\s*{_OPERAND}"
    rf"(?:\s*{_PRODUCT}\s*{_OPERAND})?)\s*\)",
    re.I,
)
_RATE_UNITS_RE = re.compile(rf"(?:/\s*|\bper\s+)({_UNIT})\b", re.I)
_PERIOD_RE = re.compile(rf"\b({_PERIOD})\s*$", re.I)
_SCALAR_UNIT_RE = re.compile(rf"(?<![\w.,])({_AMOUNT})\s+({_UNIT})\b", re.I)
_ANNUAL_TERM_RE = re.compile(
    r"\b(?:annual(?:ly)?\s+(?:contract|term|commitment|billing)|billed annually|annual billing|12[- ]month (?:contract|term))\b",
    re.I,
)
_PERIOD_UNITS = {
    "hourly": "hour",
    "daily": "day",
    "weekly": "week",
    "monthly": "month",
    "annually": "year",
    "yearly": "year",
}


@dataclass(frozen=True)
class _Rate:
    """An exact source amount together with its dimensioned denominators."""

    money: Money
    units: tuple[str, ...]
    quantities: frozenset[tuple[str, Decimal]]
    annual: bool
    each_quantity: tuple[str, Decimal] | None = None


def _each_quantity(before: str, after: str) -> tuple[str, Decimal] | None:
    """Bind "each" only to a nearby explicit count, never a distant noun."""
    if not re.match(r"\s+each\b", after, re.I):
        return None
    counts = set()
    preceding = re.search(rf"({_AMOUNT})\s+({_UNIT})\s+(?:at|priced at)\s*$", before, re.I)
    following = re.match(rf"\s+each\s+for\s+({_AMOUNT})\s+({_UNIT})\b", after, re.I)
    for match in (preceding, following):
        if match:
            counts.update((match[2].lower().rstrip("s"), qty) for qty in _values(match[1]))
    return counts.pop() if len(counts) == 1 else None


def _rate_units(text: str) -> tuple[str, ...]:
    units = tuple(m[1].lower().rstrip("s") for m in _RATE_UNITS_RE.finditer(text))
    if period := _PERIOD_RE.search(text):
        units += (_PERIOD_UNITS[period[1].lower()],)
    return units


def _quantity_units(text: str) -> set[tuple[str, Decimal]]:
    text = _MONEY_RE.sub(" ", _LABELLED_MONEY_RE.sub(" ", text))
    return {
        (m[2].lower().rstrip("s"), value)
        for m in _SCALAR_UNIT_RE.finditer(text)
        for value in _values(m[1])
    }


def _source_rates(quotes: list[str], question: str) -> list[_Rate]:
    """Bind each rate to the quantities and annual terms in its own clause."""
    rates = []
    user_quantities = _quantity_units(question)
    # Never assign one of multiple competing quantities for the same dimension
    # to a rate merely because it was somewhere in the conversational request.
    unambiguous = {
        (unit, value)
        for unit, value in user_quantities
        if sum(other_unit == unit for other_unit, _ in user_quantities) == 1
    }
    for quote in quotes:
        # Keep commas (e.g. price, minimum quantity, annual term) together.
        for clause in re.split(r"(?<=[.!?;])\s+|\n+", quote):
            quantities = frozenset(_quantity_units(clause) | unambiguous)
            annual = bool(
                _ANNUAL_TERM_RE.search(clause)
                or re.search(r"\b(?:annual\w*|year\w*)\b", question, re.I)
            )
            for amount in _MONEY_RE.finditer(clause):
                suffix = re.match(
                    rf"(?:{_RATE_UNIT}){{1,2}}(?:\s+{_PERIOD}\b)?|\s+{_PERIOD}\b",
                    clause[amount.end() :],
                    re.I,
                )
                if suffix is None:
                    continue
                units = _rate_units(suffix[0].strip())
                each = _each_quantity(
                    clause[: amount.start()], clause[amount.end() + suffix.end() :]
                )
                if each and each[0] not in units:
                    units = (each[0], *units)
                monies = _currency_values(amount[0])
                if units and len(monies) == 1:
                    rates.append(_Rate(next(iter(monies)), units, quantities, annual, each))
    return rates


def _operation(op: str) -> str:
    return "×" if op.lower() in {"times", "multiplied by", "at", "for"} else op


def _rate_product(
    operands: list[str],
    result: str,
    rates: list[_Rate],
    result_hint: str,
) -> tuple[bool, _Rate | None]:
    """Return (applicable, checked result) for one monetary rate × quantities.

    Consume only dimensions actually present in the cited rate. A twelve-month
    annual conversion is permitted solely for an evidenced monthly rate and a
    cited annual term / explicit annual question. Derived subtotals retain their
    period for a subsequent multiplication. No arbitrary scalar borrowing.
    """
    monies = [_currency_values(item) for item in operands]
    money_indices = [i for i, amounts in enumerate(monies) if amounts]
    result_amounts = _currency_values(result)
    if len(money_indices) > 1:
        return False, None  # The generic evaluator rejects currency × currency.
    if money_indices:
        idx = money_indices[0]
        matches = [rate for rate in rates if rate.money in monies[idx]]
    else:
        # Models often write "180 × 100 = $18,000". A bare operand matching a
        # rate still needs the same dimensional proof, not generic scalar math.
        implied = {
            i: [
                rate
                for rate in rates
                if _values(item) == {rate.money[1]}
                and (not result_amounts or rate.money[0] in {c for c, _ in result_amounts})
            ]
            for i, item in enumerate(operands)
        }
        implied = {i: matched for i, matched in implied.items() if matched}
        if not implied:
            return False, None
        if len(implied) != 1:
            return True, None
        idx, matches = next(iter(implied.items()))
    if not matches:
        return False, None
    result_values = _values(result)
    if len(result_values) != 1 or len(result_amounts) > 1:
        return True, None
    for rate in matches:
        supplied = _rate_units(operands[idx])
        if len(supplied) != len(set(supplied)) or any(unit not in rate.units for unit in supplied):
            continue
        units = list(rate.units)
        value = rate.money[1]
        projected_year = False
        for i, item in enumerate(operands):
            if i == idx:
                continue
            scalars = _values(item)
            if len(scalars) != 1:
                break
            scalar = next(iter(scalars))
            explicit = {unit for unit, _ in _quantity_units(item)}
            possible = {
                unit
                for unit in units
                if (unit, scalar) in rate.quantities
                or (unit == "month" and scalar == 12 and rate.annual)
            }
            if explicit:
                possible &= explicit
            if len(possible) != 1:
                break
            unit = possible.pop()
            projected_year |= unit == "month" and scalar == 12
            units.remove(unit)
            with localcontext() as context:
                context.prec = 50
                value *= scalar
        else:
            money = (rate.money[0], value)
            if value != next(iter(result_values)) or (result_amounts and result_amounts != {money}):
                continue
            # Do not label monthly money as an annual total (or vice versa).
            actual_units = tuple(units) + (("year",) if projected_year else ())
            claimed_units = _rate_units(result)
            if not claimed_units:
                # "Annual minimum: X × Y = Z" has an explicit period too.
                if re.search(r"\b(?:annual|yearly)\b[^:]{0,32}:\s*$", result_hint, re.I):
                    claimed_units = ("year",)
                elif re.search(r"\bmonthly\b[^:]{0,32}:\s*$", result_hint, re.I):
                    claimed_units = ("month",)
            if claimed_units and any(unit not in actual_units for unit in claimed_units):
                continue
            # An explicit period total cannot silently drop a remaining per-seat
            # or per-item denominator: it is still a unit rate, not a full total.
            if claimed_units and any(
                unit not in claimed_units and unit not in {"hour", "day", "week", "month", "year"}
                for unit in actual_units
            ):
                continue
            return True, _Rate(money, actual_units, rate.quantities, rate.annual)
    return True, None


def _conflicting_rate_claim(answer: str, rates: list[_Rate]) -> bool:
    """A quoted amount cannot be relabeled with an incompatible explicit rate."""
    time_units = {"hour", "day", "week", "month", "year"}
    for claim in _source_rates([answer], ""):
        candidates = [rate for rate in rates if rate.money == claim.money]
        if candidates and not any(
            set(claim.units) <= set(rate.units)
            and set(rate.units) - time_units <= set(claim.units)
            and (claim.each_quantity is None or claim.each_quantity in rate.quantities)
            for rate in candidates
        ):
            return True
    return False
