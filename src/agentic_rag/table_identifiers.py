"""Recognize explicit identifiers without treating ordinary categories as keys."""

from __future__ import annotations

import re

_IDENTIFIER_SUFFIXES = frozenset(
    {"id", "identifier", "sku", "uuid", "guid", "username", "key", "serial", "token"}
)
_IDENTIFIER_NAMES = frozenset(
    {
        "user name",
        "serial number",
        "account number",
        "order number",
        "invoice number",
        "ticket number",
        "employee number",
        "customer number",
        "reference number",
        "part number",
        "product code",
        "item code",
        "order code",
        "part code",
        "tracking number",
        "sku code",
    }
)


def _spaced_header(column: str) -> str:
    spaced = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", column)
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", spaced)


def is_identifier_column(column: str) -> bool:
    """Match explicit identifier headers, including snake/camel-case names."""
    spaced = _spaced_header(column)
    name = re.sub(r"[^a-z0-9]+", " ", spaced.lower()).strip()
    words = name.split()
    return bool(words and (words[-1] in _IDENTIFIER_SUFFIXES or name in _IDENTIFIER_NAMES))


def explicit_identifier_values(question: str, column: str) -> list[tuple[int, str]]:
    """Read a deliberately named key literal, even when no matching row exists.

    Quoted/equality values and structured unquoted tokens are unambiguous;
    ordinary prose after a column name is not treated as an identifier.
    """
    if not is_identifier_column(column):
        return []
    names = {column, _spaced_header(column)}
    alternatives = "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
    head = rf"(?<!\w)(?:{alternatives})(?!\w)"
    pattern = (
        head
        + r"\s*(?P<eq>[=:])?\s*(?:is\s+|equals\s+)?(?:\"(?P<double>[^\"\r\n]{1,128})\"|'(?P<single>[^'\r\n]{1,128})'|(?P<bare>[A-Za-z0-9][A-Za-z0-9._@/-]{0,127}))"
    )
    found = []
    for match in re.finditer(pattern, question, re.I):
        quoted = match.group("double") or match.group("single")
        bare = (match.group("bare") or "").rstrip(".")
        if quoted or match.group("eq") or re.search(r"[0-9_@/-]", bare):
            value = quoted or bare
            if value and value not in {text for _, text in found}:
                found.append((match.start(), value))
    return found
