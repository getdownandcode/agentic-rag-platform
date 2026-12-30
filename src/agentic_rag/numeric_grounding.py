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
from agentic_rag.money_values import (
    _LABELLED_MONEY_RE,
    _SCALES,
    Money,
    _currency_values,
    _labelled_values,
    _scalar_values,
    _values,
)
from agentic_rag.money_values import contains_currency as contains_currency
from agentic_rag.parsers import parse_numeric_value
from agentic_rag.rate_arithmetic import (
    _FORMULA_RE,
    _REVERSED_PRODUCT_RE,
    _conflicting_rate_claim,
    _operation,
    _rate_product,
    _source_rates,
)
from agentic_rag.table_units import monetary_unit

_MONEY_OPERATIONS = {"sum", "avg", "mean", "min", "max", "diff"}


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
    rates = _source_rates(quotes, question)
    # Normalize display-only Markdown and a result-first parenthetical product,
    # while preserving every original monetary claim for validation.
    formulas = _REVERSED_PRODUCT_RE.sub(
        lambda m: f"{m['expression']} = {m['result']}", answer.replace("**", "").replace("`", "")
    )

    for formula in _FORMULA_RE.finditer(formulas):
        explicit = _currency_values(formula[0])
        if not explicit:
            continue
        op = _operation(formula["op"])
        op2 = _operation(formula["op2"]) if formula["op2"] else ""
        if op.lower() in {"×", "x", "*"} and (not op2 or op2.lower() in {"×", "x", "*"}):
            operands = [formula["a"], formula["b"]]
            if formula["c"]:
                operands.append(formula["c"])
            applicable, checked = _rate_product(
                operands,
                formula["result"],
                rates,
                formulas[max(0, formula.start() - 48) : formula.start()],
            )
            if applicable:
                if checked is None:
                    return True
                allowed.add(checked.money)
                if checked.units:
                    rates.append(checked)
                continue
            # Prose "at/for" is multiplication only when grounded in an actual rate.
            if any(
                word in (formula["op"].lower(), (formula["op2"] or "").lower())
                for word in ("at", "for")
            ):
                return True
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
                computed = _compute(left, op, right)
                if computed is not None and formula["op2"]:
                    # Permit the common chained quantity/rate projection, or a
                    # second addition/subtraction; avoid ambiguous precedence.
                    if (op in "+-−") != (op2 in "+-−"):
                        return True
                    third = _operand(formula["c"], allowed, scalar_values)
                    if third is None:
                        return True
                    computed = _compute(computed, op2, third)
        except (DivisionByZero, InvalidOperation):
            return True
        if computed is None or computed[1] != next(iter(result_values)):
            return True
        result_claim = _currency_values(formula["result"])
        if result_claim and (computed[0] is None or result_claim != {(computed[0], computed[1])}):
            return True
        if computed[0]:
            allowed.add((computed[0], computed[1]))
    return bool(claims - allowed) or _conflicting_rate_claim(formulas, rates)
