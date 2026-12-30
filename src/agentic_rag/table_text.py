"""Keep untrusted CSV values inside their own evidence row.

Original cells remain untouched in structured storage and previews. Line breaks
are escaped only in the textual evidence representation, where each physical
line beginning with ``Row N:`` is a real record locator.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_ROW_BREAKS = str.maketrans(
    {
        "\r": r"\r",
        "\n": r"\n",
        "\v": r"\v",
        "\f": r"\f",
        "\x1c": r"\u001c",
        "\x1d": r"\u001d",
        "\x1e": r"\u001e",
        "\x85": r"\u0085",
        "\u2028": r"\u2028",
        "\u2029": r"\u2029",
    }
)


def inline_table_text(value: Any) -> str:
    """Normalize evidence layout, not the stored cell value."""
    return str(value).translate(_ROW_BREAKS)


def format_evidence_row(
    row_number: int, values: Mapping[str, Any], *, skip_empty: bool = False
) -> str:
    cells = ", ".join(
        f"{inline_table_text(column)}={inline_table_text(value)}"
        for column, value in values.items()
        if not skip_empty or value != ""
    )
    return f"Row {row_number}: {cells}"
