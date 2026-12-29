"""Tests for agentic_rag.models."""

from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError

from agentic_rag.models import (
    AnswerEvent,
    ChatRequest,
    Citation,
    DraftAnswer,
    FinancialRow,
    HealthResponse,
    PlannerDecision,
    ToolTrace,
)


def test_chat_request_strips_and_normalizes_optional_fields() -> None:
    req = ChatRequest(question="  What changed in FY25?  ", company="   ", year="2025")
    assert req.question == "What changed in FY25?"
    assert req.company is None
    assert req.year == 2025


def test_chat_request_rejects_blank_question_and_boolean_year() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(question="   ")

    with pytest.raises(ValidationError):
        ChatRequest(question="Operating margin?", year=True)  # type: ignore[arg-type]


def test_chat_request_accepts_blank_year_string_as_none() -> None:
    req = ChatRequest(question="Margin?", company="Northstar Components", year="")  # type: ignore[arg-type]
    assert req.year is None


def test_citation_forbids_extra_fields() -> None:
    citation = Citation(
        id="doc-1",
        kind="document",
        title="Northstar FY25 Report",
        excerpt="Revenue rose 25%.",
        url="/demo/northstar-fy25.md",
        company="Northstar Components",
        year=2025,
        page=4,
    )
    assert citation.page == 4

    with pytest.raises(ValidationError):
        Citation(
            id="doc-1",
            kind="document",
            title="Title",
            excerpt="Quote",
            unexpected="nope",  # type: ignore[call-arg]
        )


def test_answer_event_serializes_expected_shape() -> None:
    event = AnswerEvent(
        answer="Margin expanded by 3.00 pp.",
        answer_model="report-model",
        citations=[
            Citation(
                id="calc-1",
                kind="calculation",
                title="Operating Margin YoY",
                excerpt="Margin expanded by 3.00 pp.",
                url="/demo/financials.csv",
                company="Northstar Components",
                year=2025,
            )
        ],
        tools=[
            ToolTrace(
                name="compute_margin",
                input={"company": "Northstar Components", "years": [2024, 2025]},
                status="ok",
                summary="Computed YoY margin change.",
                duration_ms=1.2,
            )
        ],
    )
    dumped = event.model_dump(mode="json")
    assert set(dumped.keys()) == {
        "answer",
        "answer_model",
        "answer_mode",
        "answer_provider",
        "abstained",
        "retrieval_mode",
        "citations",
        "tools",
        "retrieved_sources",
    }
    assert dumped["answer_model"] == "report-model"
    assert dumped["citations"][0]["id"] == "calc-1"
    assert dumped["citations"][0]["page"] is None
    assert dumped["tools"][0]["name"] == "compute_margin"


def test_financial_row_preserves_decimal_values() -> None:
    row = FinancialRow(
        company="Northstar Components",
        year=2024,
        revenue=Decimal("400.00"),
        operating_profit=Decimal("60.00"),
        currency="USD",
        unit="millions",
    )
    assert row.revenue == Decimal("400.00")
    assert row.source_url == "/demo/financials.csv"


def test_planner_decision_ignores_extra_fields_and_validates_action() -> None:
    decision = PlannerDecision(
        action="search_documents",
        query="margin drivers",
        years=[2024, 2025],
        extra_key="ignored",  # type: ignore[call-arg]
    )
    assert decision.action == "search_documents"
    assert decision.limit == 5

    with pytest.raises(ValidationError):
        PlannerDecision(action="delete_everything")  # type: ignore[arg-type]


def test_health_response_defaults_status_ok() -> None:
    health = HealthResponse(
        retrieval_mode="demo",
        orchestrator="plain",
        provider="extractive",
    )
    assert health.status == "ok"


def test_draft_answer_accepts_empty_answer_only_when_abstained() -> None:
    abstained = DraftAnswer(answer="", citations=[], abstained=True)
    assert abstained.abstained is True
    assert abstained.answer.strip()

    with pytest.raises(ValidationError):
        DraftAnswer(answer="", citations=[], abstained=False)


def test_previous_question_context_is_bounded_and_scope_checked() -> None:
    context = {
        "question": "What was Enterprise's monthly price?",
        "workspace_id": "sample",
        "document_ids": ["price", "terms"],
    }
    req = ChatRequest(
        question="What is the total?",
        workspace_id="sample",
        document_ids=["terms", "price"],
        previous_context=context,
    )
    assert req.scoped_previous_question("sample") == context["question"]
    assert req.scoped_previous_question("other") is None
    assert (
        req.model_copy(update={"document_ids": ["price"]}).scoped_previous_question("sample")
        is None
    )
    assert req.model_copy(update={"document_ids": None}).scoped_previous_question("sample") is None
    with pytest.raises(ValidationError):
        ChatRequest(
            question="What is the total?", previous_context={**context, "question": "a" * 1001}
        )
    with pytest.raises(ValidationError):
        ChatRequest(
            question="What is the total?", previous_context={**context, "answer": "not a source"}
        )
