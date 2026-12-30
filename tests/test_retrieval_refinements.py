"""Independent fictional corpus for general retrieval refinements."""

from __future__ import annotations

import asyncio

import pytest

from agentic_rag.config import Settings
from agentic_rag.table_tools import WorkspaceTableEngine
from agentic_rag.workspace_agent import WorkspaceAgent
from agentic_rag.workspace_retrieval import WorkspaceSearcher
from agentic_rag.workspace_store import StoredChunkInput, WorkspaceStore

PASSAGES = {
    "membership": (
        "Orion Membership Rates\nBasic Package: £20 per person per month, up to 12 participants. "
        "Standard Package: £48 per person per month, up to 80 participants. "
        "Premium Package: £99 per person per month, minimum 60 participants."
    ),
    "billing": (
        "Orion Billing Policy\nMonthly invoices are paid by invoice holders. "
        "Credits and refunds follow cancellation rules. Payment terms and renewals are defined "
        "by the membership agreement."
    ),
    "runbook": (
        "## Orion Incident Procedure\nEvery major security incident requires a written incident "
        "review published within 48 hours of recovery."
    ),
    "records": "## Orion Payment Records\n| Region | retention_days |\n| --- | --- |\n| APAC | 90 |\n| EU | 180 |",
    "security": "Orion Account Security\nUsers enroll in multifactor authentication. Access tokens expire after 30 days.",
    "title": "ORION INCIDENT RESPONSE GUIDE",
    "addons": "Orion Membership Extras\nCloud audit briefing service is billed monthly. Dedicated storage is available for sensitive records.",
}


def _index(store: WorkspaceStore, doc_id: str, text: str):
    store.create_document(
        workspace_id="demo",
        document_id=doc_id,
        filename=f"{doc_id}.pdf",
        file_format="pdf",
        media_type="application/pdf",
        sha256=doc_id,
        size_bytes=len(text),
        storage_path=None,
    )
    store.replace_document_content("demo", doc_id, [StoredChunkInput(id=doc_id, text=text, page=1)])


@pytest.fixture
def demo_store():
    store = WorkspaceStore(":memory:")
    store.ensure_workspace("demo", "Demo")
    try:
        for doc, text in PASSAGES.items():
            _index(store, doc, text)
        yield store
    finally:
        store.close()


def _answer(store, question):
    agent = WorkspaceAgent(
        Settings(_env_file=None, llm_provider="none"),
        store,
        WorkspaceSearcher(store),
        WorkspaceTableEngine(store),
    )
    return asyncio.run(agent.run(question, workspace_id="demo"))


def test_dependent_property_corroborates_same_source(demo_store):
    question = "What is the cheapest package, its monthly charge for an individual, and maximum group size?"
    hits = WorkspaceSearcher(demo_store).search("demo", question)
    assert hits[0].document_id == "membership"
    assert hits[0].metadata.get("corroborated_by_property")
    assert not hits[0].metadata.get("semantic_rescue")
    result = _answer(demo_store, question)
    assert {c.document_id for c in result.citations} == {"membership"}
    assert "Basic Package: £20" in result.answer
    assert "12 participants" in result.answer


def test_timing_question_scaffolding_retains_both_subjects(demo_store):
    question = (
        "How long are APAC payment records kept and how soon after a major incident "
        "is the incident review due?"
    )
    result = _answer(demo_store, question)
    assert {c.document_id for c in result.citations} == {"records", "runbook"}
    assert "APAC | 90" in result.answer
    assert "48 hours" in result.answer


def test_paid_leave_requires_cohesive_policy_not_billing_words(demo_store):
    questions = [
        "How long is paid bereavement leave for Orion staff?",
        "How long is paid parental leave for Orion employees?",
    ]
    for question in questions:
        hits = WorkspaceSearcher(demo_store).search("demo", question)
        assert all(h.metadata.get("semantic_rescue") for h in hits)
        result = _answer(demo_store, question)
        assert not result.citations
        assert "could not find relevant evidence" in result.answer
    _index(
        demo_store,
        "staff-policy",
        "Orion staff are entitled to paid bereavement leave for 5 business days.",
    )
    result = _answer(demo_store, questions[0])
    assert {c.document_id for c in result.citations} == {"staff-policy"}
    assert "5 business days" in result.answer
