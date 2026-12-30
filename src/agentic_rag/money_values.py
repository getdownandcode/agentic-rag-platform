"""Exact Decimal and explicit currency extraction shared by grounded arithmetic."""

from __future__ import annotations

import re
from decimal import Decimal

from agentic_rag.table_units import _CURRENCY_CODES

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
