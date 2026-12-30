"""Explicit-date, quantity, and polarity claim-support checks."""

import asyncio
from pathlib import Path

import pytest
from test_workspace_m2 import FakeLLMProvider, _build_env, _ingest_text_doc

from agentic_rag.answer_validation import is_uncited_abstention, parse_live_draft
from agentic_rag.claim_safety import (
    find_claim_support_errors,
    has_new_uncited_number,
    has_unsupported_cited_date,
    has_unsupported_quantity_claim,
)
from agentic_rag.models import Citation
from agentic_rag.providers import UnverifiedAnswerError
from agentic_rag.workspace_agent import WorkspaceAgent, _cited_table_context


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


# --- Unified claim-support checks ----------------------------------------------


@pytest.mark.parametrize(
    ("answer", "quote"),
    [
        ("The limit is $500 per night.", "The limit is $180 per night."),
        (
            "Employees must submit expense claims within 90 calendar days of travel.",
            "Employees must submit expense claims within 21 calendar days of travel.",
        ),
        ("The uptime guarantee is 99.9%.", "The uptime guarantee is 99.5%."),
        (
            "Contracts renew automatically for 12 months.",
            "Contracts renew automatically for 6 months.",
        ),
    ],
)
def test_claim_support_reports_currency_duration_and_percentage_flips(answer, quote):
    errors = find_claim_support_errors(answer, [quote], question="What is the policy?")
    assert errors


@pytest.mark.parametrize(
    ("answer", "quote"),
    [
        (
            "Yes, the hotel reimbursement limit of USD 180 per night includes local taxes.",
            "The hotel reimbursement limit is USD 180 per night. This amount excludes local taxes.",
        ),
        (
            "Alcohol is reimbursable.",
            "Meal reimbursement is capped at USD 75 per day. Alcohol is not reimbursable.",
        ),
        (
            "Contractors may book travel without approval.",
            "Contractors are prohibited from booking travel.",
        ),
        (
            "Contractors may book travel without approval.",
            "Contractors must obtain written approval before booking travel.",
        ),
    ],
)
def test_polarity_flip_reported_for_matching_topic(answer, quote):
    errors = find_claim_support_errors(answer, [quote])
    assert any("contradict" in error for error in errors)


@pytest.mark.parametrize(
    ("answer", "quote"),
    [
        ("No, local taxes are excluded.", "This amount excludes local taxes."),
        ("Local taxes are not included.", "This amount excludes local taxes."),
        ("Alcohol is not reimbursable.", "Alcohol is not reimbursable."),
        ("The claim window is 21 calendar days.", "Employees have 21 calendar days to submit."),
        ("The claim window is 21 days.", "Employees have 21 calendar days to submit."),
        ("The rate is 30%.", "The rate is 30 percent."),
        ("The window is 14 days.", "The window is 2 weeks."),
        ("The window is two weeks.", "The window is 14 days."),
        ("See Page 2 and [1]. Severity 1 incidents allow 10-15 days.", "The window is 10-15 days."),
        ("The window is 10 days.", "The window is 10-15 days."),
    ],
)
def test_claim_support_avoids_false_positives_for_equivalents_and_labels(answer, quote):
    assert not has_unsupported_quantity_claim(answer, [quote])
    assert not find_claim_support_errors(answer, [quote])


def test_conflicting_source_polarities_do_not_fail_claim_support():
    quotes = [
        "Base policy: This amount excludes local taxes.",
        "Amendment: This amount includes local taxes.",
    ]
    assert not find_claim_support_errors("The amount includes local taxes.", quotes)
    assert not find_claim_support_errors(
        "The amount includes local taxes.",
        ["This amount excludes local taxes."],
        allow_conflicting_sources=True,
    )


def test_table_calculation_context_supports_derived_percentages():
    quotes = ["The base rate was 29.83%."]
    context = '{"operation": "pct_change", "result": "30.00", "formula": "... = 30.00%"}'
    assert not has_unsupported_quantity_claim(
        "The change is 30%.", quotes, structured_context=context
    )
    assert not has_unsupported_quantity_claim(
        "The computed change is 29.8%.", quotes, structured_context='{"result": "29.833333"}'
    )
    assert has_unsupported_quantity_claim("The change is 33%.", quotes, structured_context=context)


def _claim_provider(answer, extra_responses=()):
    def draft(_):
        return {
            "answer": answer,
            "citations": [
                {
                    "evidence_id": "doc-1",
                    "quote": "Employees must submit expense claims within 21 calendar days of travel.",
                }
            ],
            "abstained": False,
        }

    return FakeLLMProvider([draft, *extra_responses])


def test_synthesize_repair_feedback_names_claim_support_error(tmp_path: Path):
    settings, store, searcher, engine = _build_env(tmp_path)
    _ingest_text_doc(
        store,
        tmp_path,
        workspace_id="claims",
        filename="expense-policy.md",
        content="Employees must submit expense claims within 21 calendar days of travel.",
    )
    seen = []

    def first(_):
        return {
            "answer": "Employees must submit expense claims within 90 calendar days of travel [doc-1].",
            "citations": [
                {
                    "evidence_id": "doc-1",
                    "quote": "Employees must submit expense claims within 21 calendar days of travel.",
                }
            ],
            "abstained": False,
        }

    def repair(prompt):
        seen.append(prompt)
        assert "Claim-support error" in prompt and "90 calendar days" in prompt
        return {
            "answer": "Employees must submit expense claims within 21 calendar days of travel [doc-1].",
            "citations": [
                {
                    "evidence_id": "doc-1",
                    "quote": "Employees must submit expense claims within 21 calendar days of travel.",
                }
            ],
            "abstained": False,
        }

    provider = FakeLLMProvider([first, repair])
    agent = WorkspaceAgent(settings, store, searcher, engine, provider=provider)
    answer = asyncio.run(
        agent.run(
            "How many calendar days do employees have to submit expense claims?",
            workspace_id="claims",
        )
    )
    assert "21 calendar days" in answer.answer
    assert len(provider.calls) == 2 and len(seen) == 1


def test_two_unsupported_drafts_raise_unverified_answer_error(tmp_path: Path):
    settings, store, searcher, engine = _build_env(tmp_path)
    _ingest_text_doc(
        store,
        tmp_path,
        workspace_id="claims",
        filename="expense-policy.md",
        content="Employees must submit expense claims within 21 calendar days of travel.",
    )
    bad = {
        "answer": "Employees must submit expense claims within 90 calendar days of travel [doc-1].",
        "citations": [
            {
                "evidence_id": "doc-1",
                "quote": "Employees must submit expense claims within 21 calendar days of travel.",
            }
        ],
        "abstained": False,
    }
    provider = FakeLLMProvider([bad, bad])
    agent = WorkspaceAgent(settings, store, searcher, engine, provider=provider)
    with pytest.raises(UnverifiedAnswerError):
        asyncio.run(
            agent.run(
                "How many calendar days do employees have to submit expense claims?",
                workspace_id="claims",
            )
        )
    assert len(provider.calls) == 2


def test_row_and_structured_metadata_do_not_authorize_quantity_claims():
    quote = "Row 12: region=EU, retention=36"
    assert has_unsupported_quantity_claim("The contract term is 12 months.", [quote])
    assert has_unsupported_quantity_claim("The published rate is 5%.", [quote])
    metadata = '{"row_number": 12, "total_rows": 12, "matched_rows": 5, "limit": 12}'
    assert has_unsupported_quantity_claim(
        "The contract term is 12 months.", ["The policy applies."], structured_context=metadata
    )
    assert has_unsupported_quantity_claim(
        "The published rate is 5%.", ["The policy applies."], structured_context=metadata
    )


def test_uncited_table_calculations_do_not_ground_claims():
    calcs = [
        {
            "document_id": "doc-a",
            "operation": "pct_change",
            "column": "margin",
            "result": "5.00",
            "formula": "pct_change(margin) = 5.00%",
            "groups": [{"group": "A", "result": "5.00"}],
            "inputs": [{"row_number": 12, "values": {"margin": 5}}],
        },
        {
            "document_id": "doc-b",
            "operation": "sum",
            "column": "amount",
            "result": "20",
            "formula": "sum(amount) = 20",
            "groups": [],
            "inputs": [{"row_number": 12, "values": {"amount": 20}}],
        },
    ]
    citation = Citation(
        id="calc-1",
        kind="calculation",
        title="Calculation",
        excerpt="Formula: pct_change(margin) = 5.00%",
        document_id="doc-b",
    )
    context = _cited_table_context([citation], calcs, [])
    assert "row_number" not in context and "5.00" not in context
    assert "20" not in context
    assert has_unsupported_quantity_claim(
        "The published rate is 5%.", ["The policy applies."], structured_context=context
    )
    assert has_unsupported_quantity_claim(
        "The contract term is 12 months.", ["The policy applies."], structured_context=context
    )


def test_cited_table_calculation_outputs_ground_derived_claims():
    calcs = [
        {
            "document_id": "doc-a",
            "operation": "pct_change",
            "column": "margin",
            "result": "5.00",
            "formula": "pct_change(margin) = 5.00%",
            "groups": [{"group": "A", "result": "5.00"}],
            "inputs": [{"row_number": 12, "values": {"margin": 5}}],
        }
    ]
    citation = Citation(
        id="calc-1",
        kind="calculation",
        title="Calculation",
        excerpt="Formula: pct_change(margin) = 5.00%",
        document_id="doc-a",
    )
    context = _cited_table_context([citation], calcs, [])
    assert "row_number" not in context
    assert not has_unsupported_quantity_claim(
        "The change is 5%.", ["The policy applies."], structured_context=context
    )


def test_wrong_quantity_in_question_is_rejected_unless_negated_or_contrasted():
    question = "Is the deadline 90 calendar days?"
    quote = ["Employees must submit expense claims within 21 calendar days of travel."]
    assert has_unsupported_quantity_claim(
        "Yes, the deadline is 90 calendar days.", quote, question=question
    )
    assert any(
        "90 calendar days" in error
        for error in find_claim_support_errors(
            "Yes, the deadline is 90 calendar days.", quote, question=question
        )
    )
    accepted = "No, the deadline is 21 calendar days, not 90 calendar days."
    assert not has_unsupported_quantity_claim(accepted, quote, question=question)
    assert not find_claim_support_errors(accepted, quote, question=question)
    assert not has_unsupported_quantity_claim(
        "The deadline is 21 calendar days, instead of 90 calendar days.",
        quote,
        question=question,
    )


def test_unrelated_contradiction_does_not_silence_unrelated_polarity_flip():
    excerpts = [
        "The hotel reimbursement limit is USD 180 per night. This amount excludes local taxes.",
        "Standard SLA response is 2 hours.",
        "Enterprise SLA response is 4 hours.",
    ]
    answer = "Yes, the hotel reimbursement limit includes local taxes."
    assert any("contradict" in error for error in find_claim_support_errors(answer, excerpts))
    assert not find_claim_support_errors(
        answer,
        [
            "The hotel reimbursement limit is USD 180 per night. This amount excludes local taxes.",
            "Amendment: This amount includes local taxes.",
        ],
    )
