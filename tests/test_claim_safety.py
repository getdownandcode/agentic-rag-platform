"""Explicit-date checks accept equivalent formats without guessing ambiguous ones."""

import pytest

from agentic_rag.answer_validation import is_uncited_abstention, parse_live_draft
from agentic_rag.claim_safety import has_new_uncited_number, has_unsupported_cited_date


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("2027-04-15", False),
        ("April 15, 2027", False),
        ("15th Apr. 2027", False),
        ("15/04/2027", False),
        ("04/15/2027", False),
        ("೨೦೨೭-೦೪-೧೫", False),
        ("2027-05-15", True),
        ("May 15, 2027", True),
        ("February 30, 2027", True),
        ("04/05/2027", True),
    ],
)
def test_explicit_full_date_matching(answer, expected):
    assert has_unsupported_cited_date(answer, ["The inventory audit is on 2027-04-15."]) is expected


def test_ambiguous_numeric_date_does_not_select_a_locale():
    quote = ["The old register says 04/05/2027."]
    assert not has_unsupported_cited_date("04/05/2027", quote)
    assert has_unsupported_cited_date("May 4, 2027", quote)
    assert has_unsupported_cited_date("April 5, 2027", quote)


@pytest.mark.parametrize(
    ("answer", "context", "expected"),
    [
        ("I cannot find FY2027.", "What are the FY2027 results?", False),
        ("The postmortem is due within 999 days.", "When is it due?", True),
        ("೯೯೯ ದಿನಗಳು", "When is it due?", True),
        ("I cannot verify 1,000 seats.", "Does the plan have 1000 seats?", False),
        ("There is no evidence of 1,000,000.", "What is the number?", True),
        ("ಮಾಹಿತಿ ದೊರಕಲಿಲ್ಲ.", "ಯಾವಾಗ?", False),
    ],
)
def test_numeric_references_in_abstentions(answer, context, expected):
    assert has_new_uncited_number(answer, context) is expected
    draft = parse_live_draft({"answer": answer, "citations": [], "abstained": True})
    assert is_uncited_abstention(draft, supplied_context=context) is not expected


@pytest.mark.parametrize(
    ("answer", "question", "expected"),
    [
        (
            "As of January 16, 2027, the refund window is 30 days.",
            "What applies as of 2027-01-16?",
            False,
        ),
        (
            "**As of 2027-01-16**, the refund window is 30 days.",
            "What applies as of January 16, 2027?",
            False,
        ),
        (
            "As of January 17, 2027, the refund window is 30 days.",
            "What applies as of January 16, 2027?",
            True,
        ),
        ("The policy cutoff is January 16, 2027.", "What applies as of January 16, 2027?", True),
        (
            "As of January 16, 2027, the cutoff date is January 16, 2027.",
            "What applies as of January 16, 2027?",
            True,
        ),
        (
            "As of January 16, 2027, the refund window is 30 days.",
            "Is January 16, 2027 the cutoff?",
            True,
        ),
        (
            "As of 04/05/2027, the refund window is 30 days.",
            "What applies as of 04/05/2027?",
            False,
        ),
        (
            "As of May 4, 2027, the refund window is 30 days.",
            "What applies as of 04/05/2027?",
            True,
        ),
        (
            "As of January 16, 2027, the new policy starts February 1, 2027.",
            "What applies as of January 16, 2027?",
            False,
        ),
    ],
)
def test_as_of_context_only_exempts_the_exact_leading_occurrence(answer, question, expected):
    assert (
        has_unsupported_cited_date(
            answer,
            ["Until the new policy starts February 1, 2027, the refund window is 30 days."],
            question=question,
        )
        is expected
    )
