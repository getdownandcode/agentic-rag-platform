"""Extract explicitly dated changes to weekly hours, without assuming today's date.

This narrow fallback recognizes two adjacent source statements: a new window
with an effective date, and an explicit previous window until that date. It
does not infer precedence from filenames, upload order or calendar recency.
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime

from agentic_rag.workspace_evidence import _is_injection_sentence
from agentic_rag.workspace_retrieval import extract_query_terms, normalize_token
from agentic_rag.workspace_store import WorkspaceChunkHit

_MONTH = "(?:" + "|".join((*list(calendar.month_name)[1:], *list(calendar.month_abbr)[1:])) + ")"
_DATE = rf"(?:\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}} +{_MONTH} +\d{{4}}|{_MONTH} +\d{{1,2}},? +\d{{4}})"
_DAY = re.compile(r"\b(mon|tues|wednes|thurs|fri|satur|sun)days?\b", re.I)
_CLOCK = r"(?:[01]?\d|2[0-3]):[0-5]\d"
_WINDOW = re.compile(rf"(?<![\d:]){_CLOCK}\s*(?:to|until|[-–])\s*{_CLOCK}(?![\d:])", re.I)
_UPDATE = re.compile(
    rf"(?:^|(?<=[.!?\n]))[ \t]*(?:effective|starting|beginning) +(?P<cutoff>{_DATE})\b"
    r"(?P<new>[^.!?\n]{1,260})\.\s+"
    r"(?P<old>(?:until (?:then|that date)|before (?:then|that date))\b[^.!?\n]{1,260}\.)",
    re.I,
)
_QUERY_DATE = re.compile(rf"\b(?P<relation>as of|as at|on|after|before) +(?P<date>{_DATE})\b", re.I)
_EXCEPTION = re.compile(
    r"\b(?:if|unless|except|excluding|holidays?|only|not (?:apply|valid|approved|effective)|proposed|tentative|pending|"
    r"subject to|suspended|superseded|cancelled|canceled|withdrawn|no longer|a\.?m\.?|p\.?m\.?)\b",
    re.I,
)


@dataclass(frozen=True)
class ScheduleEvidence:
    answer: str
    # Verbatim excerpts refer only to existing, scope-checked source chunks.
    sources: tuple[tuple[WorkspaceChunkHit, str], ...]


def _date(value: str) -> date | None:
    for fmt in ("%Y-%m-%d", "%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y"):
        try:
            return datetime.strptime(value.replace(",", ""), fmt).date()
        except ValueError:
            pass
    return None


def _terms(text: str) -> set[str]:
    return {normalize_token(t) for t in extract_query_terms(text)}


def _family(hit: WorkspaceChunkHit) -> str:
    heading = (hit.heading_path or "").split(" > ", 1)[0].strip().casefold()
    return re.sub(r"\s+(?:amendment|addendum|revision|update)$", "", heading)


def resolve_schedule(question: str, hits: Sequence[WorkspaceChunkHit]) -> ScheduleEvidence | None:
    days = {d.casefold() for d in _DAY.findall(question)}
    if len(days) != 1 or not re.search(r"\b(?:hours|schedule)\b", question, re.I):
        return None
    if re.search(r"\b(?:and|or|except|during|between|compare|why)\b", question, re.I):
        return None
    dates = list(_QUERY_DATE.finditer(question))
    if len(dates) > 1:
        return None
    asked = dates[0] if dates else None
    plain = _QUERY_DATE.sub("", question)
    when = _date(asked["date"]) if asked else None
    if (asked and when is None) or re.search(r"\d|\b(?:today|tomorrow|yesterday)\b", plain, re.I):
        return None
    topics = _terms(plain)
    choices = []
    for h in hits:
        if h.format == "csv" or _is_injection_sentence(h.text) or _EXCEPTION.search(h.text):
            continue
        for change in _UPDATE.finditer(h.text):
            if re.search(r"\b(?:not|may|might|would|could)\b", change["new"] + change["old"], re.I):
                continue
            if days != {d.casefold() for d in _DAY.findall(change["new"])}:
                continue
            old_days = {d.casefold() for d in _DAY.findall(change["old"])}
            if old_days and old_days != days:
                continue
            old = _WINDOW.findall(change["old"])
            new = _WINDOW.findall(change["new"])
            cutoff = _date(change["cutoff"])
            if len(old) == len(new) == 1 and old != new and cutoff:
                choices.append((h, change, cutoff, old[0]))
    if len(choices) != 1:
        return None
    hit, change, cutoff, old = choices[0]
    if len(re.findall(_DATE, hit.text, re.I)) != 1:
        return None
    base = None
    covered = _terms(f"{change[0]} {hit.heading_path or ''}")
    for other in hits:
        if other.chunk_id == hit.chunk_id:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", other.text):
            if days != {d.casefold() for d in _DAY.findall(sentence)}:
                continue
            windows = _WINDOW.findall(sentence)
            if not windows:
                continue
            # A second competing timetable must not silently disappear, even
            # when its file title differs. Use the ordinary multi-source answer.
            if (
                windows != [old]
                or _EXCEPTION.search(sentence)
                or _is_injection_sentence(other.text)
            ):
                return None
            if _family(hit) and _family(other) == _family(hit):
                base = (other, sentence)
                covered |= _terms(other.text)
    if not topics <= covered:
        return None
    sources = [(hit, change[0].strip())]
    label = change["cutoff"]
    relation = asked["relation"].casefold() if asked else None
    # An open interval spanning the cutoff cannot have a single correct answer.
    earlier = f"Before {label}: {change['old']} [1]"
    current = change[0][: change.start("old") - change.start()].strip() + " [1]"
    if when and (when < cutoff or when == cutoff and relation == "before") and relation != "after":
        answer = earlier
    elif when and when >= cutoff and relation != "before":
        answer = current
    else:
        answer = f"{earlier} {current}"
        if base:
            answer += " The earlier schedule is also documented in [2]."
            sources.append(base)
    return ScheduleEvidence(answer, tuple(sources))
