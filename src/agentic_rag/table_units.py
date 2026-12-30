"""Conservative unit compatibility checks for arithmetic over CSV source rows.

No exchange rates, unit conversions or missing unit assumptions are invented.
Explicit unit labels in a selected measurement must agree before arithmetic.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from agentic_rag.parsers import parse_numeric_value

UNIT_AGGREGATION_WARNING = (
    "Cannot combine values with different or unspecified currencies or units. "
    "Filter to one unit or use a verified conversion first."
)

_CURRENCY_CODES = frozenset(
    "usd eur gbp inr jpy cny cad aud nzd sgd hkd chf sek nok dkk pln rub brl mxn zar "
    "aed sar krw twd thb idr vnd php myr try ngn egp kes bdt pkr lkr".split()
)
_DOLLAR_CODES = {"usd", "cad", "aud", "nzd", "sgd", "hkd", "twd"}
_CURRENCY_ALIASES = {
    "us dollar": "usd",
    "us dollars": "usd",
    "u s dollar": "usd",
    "dollars": "dollar",
    "dollar": "dollar",
    "$": "dollar",
    "euro": "eur",
    "euros": "eur",
    "€": "eur",
    "pound": "gbp",
    "pounds": "gbp",
    "£": "gbp",
    "rupees": "inr",
    "rupee": "inr",
    "₹": "inr",
}
_SCALE_ALIASES = {
    "thousand": "thousand",
    "thousands": "thousand",
    "1000": "thousand",
    "million": "million",
    "millions": "million",
    "1000000": "million",
    "billion": "billion",
    "billions": "billion",
    "1000000000": "billion",
}
_MEASURE_ALIASES = {
    "ms": "millisecond",
    "millisecond": "millisecond",
    "milliseconds": "millisecond",
    "s": "second",
    "sec": "second",
    "secs": "second",
    "second": "second",
    "seconds": "second",
    "min": "minute",
    "mins": "minute",
    "minute": "minute",
    "minutes": "minute",
    "h": "hour",
    "hr": "hour",
    "hrs": "hour",
    "hour": "hour",
    "hours": "hour",
    "day": "day",
    "days": "day",
    "week": "week",
    "weeks": "week",
    "month": "month",
    "months": "month",
    "year": "year",
    "years": "year",
    "g": "gram",
    "gram": "gram",
    "grams": "gram",
    "ug": "microgram",
    "microgram": "microgram",
    "micrograms": "microgram",
    "kg": "kilogram",
    "kilogram": "kilogram",
    "kilograms": "kilogram",
    "lb": "pound-mass",
    "lbs": "pound-mass",
    "m": "meter",
    "meter": "meter",
    "meters": "meter",
    "km": "kilometer",
    "kilometer": "kilometer",
    "kilometers": "kilometer",
    "cm": "centimeter",
    "centimeter": "centimeter",
    "centimeters": "centimeter",
    "ml": "milliliter",
    "milliliter": "milliliter",
    "milliliters": "milliliter",
    "l": "liter",
    "liter": "liter",
    "liters": "liter",
    "litre": "liter",
    "litres": "liter",
    "%": "percent",
    "pct": "percent",
    "percent": "percent",
    "percentage": "percent",
    "celsius": "celsius",
    "fahrenheit": "fahrenheit",
    "kelvin": "kelvin",
    "kwh": "kilowatt-hour",
    "wh": "watt-hour",
    "mwh": "megawatt-hour",
    "unit": "count",
    "units": "count",
    "item": "count",
    "items": "count",
}
_MONEY_WORDS = set(
    "amount budget actual cost price revenue expense fees fee charge charges "
    "balance tax payment receipt profit sales monetary".split()
)
_NON_MONEY_WORDS = set(
    "quantity qty units count year age duration time latency weight height length "
    "distance volume temperature seats users".split()
)
_MARKER_NAMES = {
    "currency": {"currency", "currency code", "currency iso", "curr"},
    "unit": {"unit", "units", "uom", "unit of measure", "measurement unit"},
    "scale": {"scale", "magnitude", "multiplier"},
}


def _name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def _label(value: Any) -> str:
    return " ".join(str(value or "").strip().casefold().replace("μ", "u").replace("µ", "u").split())


def _currency_labels(value: str) -> set[str]:
    if value in _CURRENCY_ALIASES:
        return {_CURRENCY_ALIASES[value]}
    labels = set(_name(value).split()) & _CURRENCY_CODES
    labels.update(_CURRENCY_ALIASES[symbol] for symbol in "$€£₹" if symbol in value)
    if labels & _DOLLAR_CODES:
        labels.discard("dollar")  # Explicit USD/CAD/etc. qualifies the generic $ symbol.
    return labels


def _currency(value: str) -> str | None:
    labels = _currency_labels(value)
    return next(iter(labels)) if len(labels) == 1 else None


def _tags(value: str) -> dict[str, str]:
    """Recognize labeled currency/scale/measurement terms without converting them."""
    value = _label(value)
    tokens = _name(value).split()
    tags: dict[str, str] = {}
    currency = _currency(value)
    if currency:
        tags["currency"] = currency
    for tok in tokens:
        if tok in _SCALE_ALIASES:
            tags["scale"] = _SCALE_ALIASES[tok]
    if len(tokens) >= 2 and tokens[-2] in {"business", "working"} and tokens[-1] in {"day", "days"}:
        tags["unit"] = "business day"
    elif value == "%" or value.endswith("%"):
        tags["unit"] = "percent"
    elif tokens and tokens[-1] in _MEASURE_ALIASES:
        tags["unit"] = _MEASURE_ALIASES[tokens[-1]]
    return tags


def _merge(tags: dict[str, str], extra: dict[str, str]) -> bool:
    for kind, val in extra.items():
        existing = tags.get(kind)
        if val == "dollar" and existing in _DOLLAR_CODES and kind == "currency":
            continue
        if existing == "dollar" and val in _DOLLAR_CODES and kind == "currency":
            tags[kind] = val
            continue
        if existing is not None and existing != val:
            return False
        tags[kind] = val
    return True


def _marker_role(marker: str, column: str) -> str | None:
    name = _name(marker)
    target = _name(column)
    target_words = target.split()
    while target_words and target_words[-1] in (
        _CURRENCY_CODES | _SCALE_ALIASES.keys() | _MEASURE_ALIASES.keys()
    ):
        target_words.pop()
    core = " ".join(target_words)
    for role, names in _MARKER_NAMES.items():
        if name in names or any(
            name == f"{prefix} {suffix}" for prefix in {target, core} if prefix for suffix in names
        ):
            return role
    return None


def _profile(rows: Sequence[dict[str, Any]], column: str) -> tuple[bool, dict[str, str]]:
    populated = [r["data"] for r in rows if _label(r["data"].get(column))]
    if not populated:
        return True, {}
    words = set(_name(column).split())
    if len(_currency_labels(_label(column))) > 1:
        return False, {}
    base = _tags(column)
    if base.get("unit") == "count":
        base.pop("unit")
    # "units" as the name of the measured quantity describes a count; a
    # separate numeric units column is not a metadata marker.
    money = bool(base.get("currency") or words & _MONEY_WORDS)
    nonmoney = bool(words & _NON_MONEY_WORDS) and not money
    markers: list[tuple[str, str]] = []
    for key in populated[0]:
        if key == column:
            continue
        role = _marker_role(key, column)
        if role is None or (role == "currency" and nonmoney):
            continue
        values = [_label(r.get(key)) for r in populated]
        if role == "unit" and all(not v or parse_numeric_value(v) is not None for v in values):
            continue
        if (
            role == "unit"
            and base.get("currency")
            and "unit" not in words
            and "per" not in words
            and words
            & {"line", "total", "amount", "revenue", "expense", "sales", "profit", "payment"}
        ):
            # Physical packaging units do not change a money total. Currency
            # scale/unit labels still matter for financial statement columns.
            if not any(_tags(v).keys() & {"currency", "scale"} for v in values):
                continue
        if any(values):
            markers.append((key, role))

    signatures: list[dict[str, str]] = []
    for row in populated:
        tags = dict(base)
        for key, role in markers:
            label = _label(row.get(key))
            if not label:
                # An explicit header can supply the otherwise missing marker.
                if role not in tags:
                    tags[role] = "unspecified"
                continue
            if role == "currency":
                extra = {"currency": _currency(label) or label}
            elif role == "scale":
                extra = {"scale": _SCALE_ALIASES.get(label, label)}
            else:
                extra = _tags(label) or {"unit": label}
            if not _merge(tags, extra):
                return False, {}
        cell = _label(row.get(column))
        cell_tags: dict[str, str] = {}
        for symbol, code in (("$", "dollar"), ("€", "eur"), ("£", "gbp"), ("₹", "inr")):
            if symbol in cell:
                cell_tags["currency"] = code
        # Some numeric cells explicitly encode an ISO currency even when our
        # numeric parser cannot convert that cell. Never silently mix it.
        code = _currency(cell)
        if code:
            cell_tags["currency"] = code
        if cell.endswith("%"):
            cell_tags["unit"] = "percent"
        if not _merge(tags, cell_tags):
            return False, {}
        signatures.append(tags)
    first = signatures[0]
    return all(sig == first for sig in signatures), first


def compatible_units(
    rows: Sequence[dict[str, Any]], column: str, compare_column: str | None = None
) -> bool:
    """Return false for mixed or inconsistent explicit labels in selected inputs."""
    ok, primary = _profile(rows, column)
    if not ok or compare_column is None:
        return ok
    ok, other = _profile(rows, compare_column)
    # Bare compatible numeric columns stay supported; explicit mismatches
    # require a conversion or a purpose-built dimensional calculation.
    return ok and primary == other


def monetary_unit(rows: Sequence[dict[str, Any]], column: str) -> tuple[str, str | None] | None:
    """Return the verified currency/scale of a selected measurement, if explicit and consistent."""
    ok, tags = _profile(rows, column)
    currency = tags.get("currency")
    if not ok or not currency or currency not in _CURRENCY_CODES | {"dollar"}:
        return None
    return ("usd" if currency == "dollar" else currency), tags.get("scale")
