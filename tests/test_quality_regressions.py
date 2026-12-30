"""Cross-feature regressions discovered by independent stack review."""

import asyncio
import json

import pytest
from test_workspace_m2 import FakeLLMProvider, _build_env, _ingest_text_doc

from agentic_rag.claim_safety import find_claim_support_errors
from agentic_rag.models import ConversationTurnContext
from agentic_rag.providers import UnverifiedAnswerError
from agentic_rag.workspace_agent import WorkspaceAgent, _scoped_overview_scope
from agentic_rag.workspace_retrieval import contextualize_followup_from_history


@pytest.mark.parametrize(
    ("answer", "source", "rejected"),
    [
        ("Local taxes are included.", "Local taxes are excluded.", True),
        (
            "Local taxes are included, but alcohol is not reimbursable.",
            "This amount excludes local taxes. Alcohol is not reimbursable.",
            True,
        ),
        (
            "Employees may book hotels.",
            "Employees may book hotels, but must not book airfare.",
            False,
        ),
        (
            "Claims must be filed within 21 business days.",
            "Claims must be filed within 21 working days.",
            False,
        ),
        ("The retention period is 36 days.", "Row 1: item=Bandages, quantity=36", True),
        ("The retention period is 36 months.", "Row 1: region=EU, retention_months=36", False),
    ],
)
def test_claim_predicate_and_measurement_scope(answer, source, rejected):
    assert bool(find_claim_support_errors(answer, [source])) is rejected


@pytest.mark.parametrize(
    ("answer", "source", "rejected"),
    [
        ("Local taxes are included.", "Local taxes are excluded.", True),
        (
            "Local taxes are included, but alcohol is not reimbursable.",
            "This amount excludes local taxes. Alcohol is not reimbursable.",
            True,
        ),
        (
            "Employees may book hotels.",
            "Employees may book hotels, but must not book airfare.",
            False,
        ),
        (
            "Claims must be filed within 21 business days.",
            "Claims must be filed within 21 working days.",
            False,
        ),
    ],
)
def test_synthesis_checks_predicate_scope(tmp_path, answer, source, rejected):
    settings, store, searcher, engine = _build_env(tmp_path)
    _ingest_text_doc(store, tmp_path, workspace_id="scope", filename="policy.txt", content=source)
    draft = {
        "answer": answer + " [doc-1]",
        "citations": [{"evidence_id": "doc-1", "quote": source}],
        "abstained": False,
    }
    provider = FakeLLMProvider([draft, draft])
    agent = WorkspaceAgent(settings, store, searcher, engine, provider=provider)
    hits = searcher.search("scope", "taxes alcohol hotels claims days")
    assert hits
    task = agent._synthesize_with_llm(
        question="Explain the policy.",
        workspace_id="scope",
        hits=hits,
        calcs=[],
        row_queries=[],
        traces=[],
    )
    try:
        if rejected:
            with pytest.raises(UnverifiedAnswerError):
                asyncio.run(task)
            assert len(provider.calls) == 2
        else:
            result = asyncio.run(task)
            assert not result.abstained and result.citations
            assert len(provider.calls) == 1
    finally:
        store.close()


def test_three_turn_followup_keeps_latest_meals_aspect(tmp_path):
    settings, store, searcher, engine = _build_env(tmp_path)
    hotel = _ingest_text_doc(
        store,
        tmp_path,
        workspace_id="travel",
        filename="hotel-policy.md",
        content="# Hotel Policy\n\nThe hotel reimbursement limit is $220 per night. Hotel lodging excludes meals.",
    )
    meals = _ingest_text_doc(
        store,
        tmp_path,
        workspace_id="travel",
        filename="meals-policy.md",
        content="# Meals Policy\n\nMeals are reimbursed separately up to $65 per day.",
    )
    ids = [hotel["id"], meals["id"]]
    history = [
        ConversationTurnContext(question=q, answer=a, workspace_id="travel", document_ids=ids)
        for q, a in [
            ("What is the hotel reimbursement limit?", "$220 per night."),
            ("Does it cover meals?", "Meals are separately reimbursed up to $65 per day."),
        ]
    ]
    try:
        result = asyncio.run(
            WorkspaceAgent(settings, store, searcher, engine).run(
                "Is that per day?",
                workspace_id="travel",
                document_ids=ids,
                conversation_history=history,
            )
        )
        assert "65" in result.answer and "220" not in result.answer
        assert {cite.document_id for cite in result.citations} == {meals["id"]}
    finally:
        store.close()


def test_multidocument_overview_does_not_accept_one_document_only(tmp_path):
    settings, store, searcher, engine = _build_env(tmp_path)
    ids = [
        _ingest_text_doc(store, tmp_path, workspace_id="overview", filename=name, content=text)[
            "id"
        ]
        for name, text in [
            ("travel.md", "Travel requires an itemized receipt and manager approval."),
            ("incident.md", "Incident response requires paging the on-call engineer immediately."),
        ]
    ]

    def incomplete(prompt):
        evidence = json.loads(
            prompt.split("<untrusted_source_data>\n", 1)[1].split("\n</untrusted_source_data>", 1)[
                0
            ]
        )
        item = next(row for row in evidence if row["filename"] == "travel.md")
        return {
            "answer": f"Travel requires approval [{item['evidence_id']}].",
            "citations": [
                {
                    "evidence_id": item["evidence_id"],
                    "quote": "Travel requires an itemized receipt and manager approval.",
                }
            ],
            "abstained": False,
        }

    provider = FakeLLMProvider([incomplete, incomplete])
    try:
        with pytest.raises(UnverifiedAnswerError):
            asyncio.run(
                WorkspaceAgent(settings, store, searcher, engine, provider=provider).run(
                    "Summarize these documents.", workspace_id="overview", document_ids=ids
                )
            )
        assert len(provider.calls) == 2
        assert "every requested document" in provider.calls[-1]["user_prompt"]
    finally:
        store.close()


@pytest.mark.parametrize(
    "question", ["Is that per day?", "Is that limit per day?", "Does that amount include taxes?"]
)
def test_latest_aspect_is_not_overwritten_by_generic_qualifiers(question):
    rewritten = contextualize_followup_from_history(
        question, ["What is the hotel reimbursement limit?", "Does it cover meals?"]
    )
    assert rewritten.startswith("for meals,")
    assert "hotel" not in rewritten


def test_detailed_scoped_overview_is_recognized_without_accepting_narrow_topics():
    assert _scoped_overview_scope("Summarize these documents in detail.") == "plural"
    assert _scoped_overview_scope("Summarize this document in detail.") == "singular"
    assert _scoped_overview_scope("Summarize these documents about tax limits.") is None


@pytest.mark.parametrize(
    ("claim", "source", "rejected"),
    [
        ("The retention period is 1 month.", "Row 1: retention_months=1,200", True),
        ("The retention period is 1200 months.", "Row 1: retention_months=1,200", False),
        ("The retention period is 1.5 months.", "Row 1: retention_months=1.5e3", True),
        ("The retention period is 1 day.", "Row 1: time_days=1.0foo", True),
        ("The retention period is 1.5 months.", "Row 1: retention_months=1.5", False),
    ],
)
def test_typed_table_cells_are_parsed_as_whole_numbers(claim, source, rejected):
    assert bool(find_claim_support_errors(claim, [source])) is rejected


@pytest.mark.parametrize(
    "source",
    [
        "Row 1: retention_months=36, region=EU",
        '{"retention_months":36,"region":"EU"}',
    ],
)
def test_typed_table_cell_accepts_field_separator_not_thousands_prefix(source):
    assert not find_claim_support_errors("Retention is 36 months.", [source])


@pytest.mark.parametrize(
    ("question", "expected", "excluded"),
    [
        ("And what about equipment stipend?", "500", "220"),
        ("And what about local taxes?", "itemized receipts", "500"),
    ],
)
def test_explicit_followup_subject_searches_current_evidence_first(
    tmp_path, question, expected, excluded
):
    settings, store, searcher, engine = _build_env(tmp_path)
    ids = [
        _ingest_text_doc(store, tmp_path, workspace_id="topics", filename=name, content=content)[
            "id"
        ]
        for name, content in [
            (
                "hotel.md",
                "The hotel reimbursement limit is $220 per night. Local taxes require itemized receipts.",
            ),
            (
                "equipment.md",
                "Employees receive a $500 equipment stipend for home office purchases.",
            ),
        ]
    ]
    try:
        result = asyncio.run(
            WorkspaceAgent(settings, store, searcher, engine).run(
                question,
                workspace_id="topics",
                document_ids=ids,
                previous_question="What is the hotel reimbursement limit?",
            )
        )
        assert expected in result.answer and excluded not in result.answer
        first_search = next(t for t in result.tools if t.name == "search_documents")
        assert first_search.input["query"] == question
    finally:
        store.close()


def test_grouped_calculation_result_can_ground_derived_percentage():
    context = '[{"result":"15", "groups":[{"result":"20"}], "inputs":[{"row_number":99}]}]'
    assert not find_claim_support_errors(
        "The grouped change is 20%.", [], structured_context=context
    )
    assert find_claim_support_errors("The grouped change is 99%.", [], structured_context=context)
    assert find_claim_support_errors(
        "The retention period is 20 days.", [], structured_context=context
    )
