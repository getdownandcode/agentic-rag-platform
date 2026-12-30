"""Held-out, fictional passages that exercise compositional semantic recall."""

from __future__ import annotations

import asyncio
import json

import pytest

from agentic_rag.config import Settings
from agentic_rag.table_tools import WorkspaceTableEngine
from agentic_rag.workspace_agent import WorkspaceAgent
from agentic_rag.workspace_retrieval import WorkspaceSearcher
from agentic_rag.workspace_store import StoredChunkInput, WorkspaceStore

PASSAGES = {
    "membership": "The yearly membership fee is 240 euros. Eligible charitable organizations receive a 20 percent reduction.",
    "parental": "Employees qualify for 16 weeks of parental leave following childbirth or adoption.",
    "credentials": "Staff may reset credentials via the identity portal using recovery codes.",
    "support": "Emergency customer assistance is available via a 24-hour hotline.",
    "incident": "Notify the incident coordinator within 45 minutes of a suspected compromise.",
    "records": "Payment transaction ledgers are purged after 90 days.",
    "replicas": "Off-site replicas are hosted in two separate regions. Nightly backup archives are deleted after 60 days.",
    "exit": "Early termination incurs a one-month subscription penalty. The agreement renews automatically every 12 months.",
    "engineering": "The embedded SDK requires C++ 20. Rust bindings are experimental. The package is licensed under MIT.",
    "tier": "The Pro subscription is priced at $89 per month. The Standard subscription is priced at $39 per month.",
    "education": "The annual training allowance is 600 dollars per full-time worker.",
    "policy": "Audit controls require security personnel to verify access to the building. Visitor passes must be returned at exit.",
    "medical": "Annual dental examinations are reimbursable for registered employees. Prescription eyeglasses are reimbursable up to $120.",
}


@pytest.fixture
def heldout_store():
    store = WorkspaceStore(":memory:")
    store.ensure_workspace("heldout", "Held-out evidence")
    try:
        for name, passage in PASSAGES.items():
            doc = store.create_document(
                workspace_id="heldout",
                filename=f"{name}.pdf",
                document_id=name,
                file_format="pdf",
                media_type="application/pdf",
                sha256=name,
                size_bytes=len(passage),
                storage_path=None,
            )
            store.replace_document_content(
                "heldout",
                doc["id"],
                [StoredChunkInput(id=name, text=passage, page=1, location_label="Page 1")],
            )
        yield store
    finally:
        store.close()


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What's the price to join the program?", {"membership"}),
        ("Could a mother take time away after giving birth?", {"parental"}),
        ("How can workers regain access if they forgot sign-in secrets?", {"credentials"}),
        ("Where can I find help outside working hours?", {"support"}),
        ("How quickly must a security breach be escalated?", {"incident"}),
        ("How long are transaction records kept?", {"records"}),
        ("Where are duplicate copies located?", {"replicas"}),
        ("How much for Pro and how long do they keep copies?", {"tier", "replicas"}),
        ("Can non-profits get a discount?", {"membership"}),
        ("What are charges for cancelling service before contract ends?", {"exit"}),
        ("What dental expenses can be claimed?", {"medical"}),
        ("Which language standard does the SDK need?", {"engineering"}),
        ("What is C++ version?", {"engineering"}),
        ("What is the duration of leave for adoptive parents?", {"parental"}),
        ("What is the fee for canceling membership early?", {"exit"}),
        ("How long is archived data stored?", {"replicas"}),
    ],
)
def test_real_embedding_heldout_recall(heldout_store, question, expected):
    hits = WorkspaceSearcher(heldout_store).search("heldout", question, limit=5)
    assert expected <= {hit.document_id for hit in hits}
    assert all(hit.workspace_id == "heldout" and hit.page == 1 for hit in hits)


@pytest.mark.parametrize(
    "question",
    [
        "How many hours of sleep are ideal for a toddler?",
        "What is the maximum orbital velocity of Mercury?",
        "What is cost of Platinum?",
    ],
)
def test_unrelated_or_missing_named_subject_has_no_hits(heldout_store, question):
    assert not WorkspaceSearcher(heldout_store).search("heldout", question)


def test_rescue_is_model_context_not_extractive_proof(heldout_store):
    q = "Could a mother take time away after giving birth?"
    expected_quote = (
        "Employees qualify for 16 weeks of parental leave following childbirth or adoption."
    )

    class Provider:
        name = "test"
        model = "test"

        async def generate_json(self, *, system_prompt, user_prompt, **kwargs):
            assert "similarity alone is not proof" in system_prompt
            evidence = json.loads(
                user_prompt.split("<untrusted_source_data>\n", 1)[1].split(
                    "\n</untrusted_source_data>", 1
                )[0]
            )
            item = next(row for row in evidence if expected_quote == row["text"])
            assert item["retrieval_confidence"] == "candidate"
            return {
                "answer": f"Eligible employees qualify for 16 weeks [{item['evidence_id']}].",
                "citations": [{"evidence_id": item["evidence_id"], "quote": expected_quote}],
                "abstained": False,
            }

    settings = Settings(_env_file=None, llm_provider="none")
    search = WorkspaceSearcher(heldout_store)
    engine = WorkspaceTableEngine(heldout_store)
    offline = asyncio.run(
        WorkspaceAgent(settings, heldout_store, search, engine).run(q, workspace_id="heldout")
    )
    assert not offline.citations
    live_flow = asyncio.run(
        WorkspaceAgent(settings, heldout_store, search, engine, provider=Provider()).run(
            q, workspace_id="heldout"
        )
    )
    assert "16 weeks" in live_flow.answer and live_flow.answer_model == "test"
    assert live_flow.citations[0].excerpt == expected_quote
    assert live_flow.citations[0].document_id == "parental"
