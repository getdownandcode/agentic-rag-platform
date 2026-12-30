"""Parse and normalize model citation markers without silently dropping bad references."""

from __future__ import annotations

import re
from collections.abc import Sequence

_NAMED = re.compile(r"\b(?:doc|fin|tbl|calc)-[a-z0-9_-]*", re.IGNORECASE)
_GROUP = re.compile(r"\[([^\[\]\n]+)\]")
_LIKE_ID = re.compile(r"\b[a-z][a-z0-9_]*-\d+\b", re.IGNORECASE)
_NUMERIC_GROUP = re.compile(r"^\s*\d+(?:\s*[,;&]|\s+and\b|\s*$)", re.IGNORECASE)
_UNFINISHED_RE = re.compile(r"\[(?:\d+|[a-z][a-z0-9_]*-\d+)(?=[.,;:!? \t\n]|$)", re.I)
_SEPARATOR = re.compile(r"\s*(?:[,;&]|\band\b)\s*", re.IGNORECASE)
_DUPLICATE = re.compile(r"(\[(?:\d+|(?:doc|fin|tbl|calc)-\d+)\])(?:[ \t,;]*\1)+", re.I)


def _is_citation_group(group: str) -> bool:
    return bool(_NAMED.search(group) or _LIKE_ID.search(group) or _NUMERIC_GROUP.match(group))


def has_citation_reference(text: str) -> bool:
    return bool(
        _NAMED.search(text)
        or _UNFINISHED_RE.search(text)
        or any(_is_citation_group(m[1]) for m in _GROUP.finditer(text))
    )


def normalize_markers(
    text: str, evidence_ids: Sequence[str], *, numeric: bool = True
) -> tuple[str, list[str]]:
    """Validate named and numbered markers and normalize against the same ordered sources."""

    lookup = {identifier.lower(): index for index, identifier in enumerate(evidence_ids, 1)}
    problems: list[str] = []

    def render(index: int) -> str:
        return f"[{index if numeric else evidence_ids[index - 1]}]"

    def group(match: re.Match[str]) -> str:
        raw = match[1]
        if not _is_citation_group(raw):
            return match[0]
        if (match.start() > 0 and match.string[match.start() - 1] == "[") or match.string[
            match.end() : match.end() + 1
        ] == "]":
            problems.append("Answer contains a malformed citation marker.")
            return match[0]
        numbered: list[int] = []
        for ref in _SEPARATOR.split(raw.strip()):
            if ref.isdecimal() and len(ref) <= 6:
                index = int(ref)
            else:
                index = lookup.get(ref.lower(), 0)
            if not 1 <= index <= len(evidence_ids):
                problems.append("Answer contains an unverified or out-of-range citation marker.")
                return match[0]
            if index not in numbered:
                numbered.append(index)
        return " ".join(render(index) for index in numbered)

    normalized = _GROUP.sub(group, text)

    def bare(match: re.Match[str]) -> str:
        index = lookup.get(match[0].lower(), 0)
        before = match.string[max(0, match.start() - 1) : match.start()]
        after = match.string[match.end() : match.end() + 1]
        if before == "[" and after == "]" and not numeric and index:
            return match[0]
        if not index or before == "[" or after == "]":
            problems.append("Answer contains an unverified or malformed source identifier.")
            return match[0]
        return render(index)

    normalized = _NAMED.sub(bare, normalized)
    normalized = _DUPLICATE.sub(r"\1", normalized)
    if _UNFINISHED_RE.search(normalized):
        problems.append("Answer contains an unfinished citation marker.")
    return normalized, problems
