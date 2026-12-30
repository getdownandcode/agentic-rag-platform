"""Shared live-answer contracts are stricter than the offline draft fixture model."""

import pytest

from agentic_rag.answer_validation import is_uncited_abstention, parse_live_draft


@pytest.mark.parametrize(
    "raw",
    [
        None,
        {"answer": "", "citations": [], "abstained": True},
        {"answer": "Unknown", "abstained": True},
        {"answer": "Unknown", "citations": []},
        {"answer": "Unknown", "citations": [], "abstained": "true"},
    ],
)
def test_live_draft_fields_are_never_invented_by_schema_defaults(raw):
    with pytest.raises(ValueError):
        parse_live_draft(raw)


@pytest.mark.parametrize("reference", ["[99]", "doc-99", "[fin-9]", "tbl-1"])
def test_abstention_rejects_all_marker_types(reference):
    draft = parse_live_draft(
        {"answer": f"No evidence {reference}", "citations": [], "abstained": True}
    )
    assert not is_uncited_abstention(draft)


def test_explicit_uncited_abstention_is_valid():
    draft = parse_live_draft(
        {"answer": "The source has no relevant evidence.", "citations": [], "abstained": True}
    )
    assert is_uncited_abstention(draft)
