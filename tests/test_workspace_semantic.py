"""Real model tests: no network calls, provider keys or mocked embeddings."""

import asyncio
import json
from pathlib import Path

from agentic_rag.config import Settings
from agentic_rag.samples import build_harbordesk_sample_store
from agentic_rag.semantic_vectors import MODEL
from agentic_rag.table_tools import WorkspaceTableEngine
from agentic_rag.workspace_agent import WorkspaceAgent
from agentic_rag.workspace_retrieval import (
    WorkspaceSearcher,
    _focused_topic_query,
    split_search_clauses,
)
from agentic_rag.workspace_store import StoredChunkInput, WorkspaceStore


def _add(store, wid, doc_id, text, page=1):
    store.ensure_workspace(wid, wid)
    store.create_document(
        workspace_id=wid,
        filename=f"{doc_id}.pdf",
        file_format="pdf",
        media_type="application/pdf",
        sha256=doc_id,
        size_bytes=len(text),
        storage_path=None,
        document_id=doc_id,
    )
    store.replace_document_content(
        wid,
        doc_id,
        [StoredChunkInput(id=doc_id, text=text, page=page, location_label=f"Page {page}")],
    )


def test_zero_overlap_fetches_correct_citations_and_honors_scope(tmp_path):
    store = WorkspaceStore(tmp_path / "demo.db")
    _add(store, "sandbox-a", "memo", "Annual expenses totaled 850 rupees per subscription.", page=7)
    _add(
        store,
        "sandbox-a",
        "policy",
        "New employees can recover their password via a recovery link.",
    )
    _add(store, "sandbox-b", "private", "The cost is only 10 rupees.")
    search = WorkspaceSearcher(store)
    assert not store.search_chunks_fts("sandbox-a", "How much does it cost?")
    hit = search.search("sandbox-a", "How much does it cost?")[0]
    assert (hit.filename, hit.page, hit.location_label) == ("memo.pdf", 7, "Page 7")
    assert hit.metadata["retrieval_method"] == "semantic"
    assert hit.metadata["embedding_model"] == MODEL and hit.metadata["semantic_score"] > 0.4
    assert (
        search.search("sandbox-a", "When can staff reset credentials?")[0].document_id == "policy"
    )
    assert not search.search(
        "sandbox-a", "How much does it cost?", document_ids=["policy", "private"]
    )
    assert not search.search("sandbox-a", "orbital velocity of Jupiter")


def test_scope_backfill_and_cascade_remove_passage_vectors(tmp_path):
    store = WorkspaceStore(tmp_path / "demo.db")
    _add(store, "sandbox", "memo", "Annual expenses totaled 850 rupees per subscription.")
    _add(store, "unused", "another", "Monthly expenses totaled 25 rupees.")
    # Simulate pre-vector SQLite data. Only the queried workspace is backfilled.
    with store._connect() as conn:
        conn.execute("DELETE FROM chunk_embeddings")
    assert WorkspaceSearcher(store).search("sandbox", "How much does it cost?")
    with store._connect() as conn:
        assert [r[0] for r in conn.execute("SELECT chunk_id FROM chunk_embeddings")] == ["memo"]
    store.delete_document("sandbox", "memo")
    assert not WorkspaceSearcher(store).search("sandbox", "How much does it cost?")
    with store._connect() as conn:
        assert conn.execute("SELECT count(*) FROM chunk_embeddings").fetchone()[0] == 0


def test_harbordesk_pricing_and_csv_paraphrases_without_false_evidence():
    files = Path(__file__).resolve().parents[1] / "data/evaluation/harbordesk_pack/files"
    store = build_harbordesk_sample_store(files)
    try:
        search = WorkspaceSearcher(store)
        pricing = search.search("sample", "What are the annual expenses per team seat?")[0]
        assert (pricing.filename, pricing.page) == ("harbordesk-pricing-sla-2026.pdf", 1)
        assert pricing.metadata["embedding_model"] == MODEL
        csv = search.search("sample", "What are regional recurring expenses?")
        assert any(x.filename.endswith(".csv") and x.row_start for x in csv)
        assert not search.search("sample", "Explain photosynthesis in a tulip.")
        assert not search.search(
            "sample",
            "What is the Enterprise Plan monthly uptime guarantee?",
            document_ids=["harbordesk-incident-runbook"],
        )
    finally:
        store.close()


def _workspace_agent(store, provider=None):
    return WorkspaceAgent(
        Settings(_env_file=None, llm_provider="none"),
        store,
        WorkspaceSearcher(store),
        WorkspaceTableEngine(store),
        provider=provider,
    )


def test_multi_part_harbordesk_planner_cannot_lose_second_question():
    """A narrow LLM search with limit=1 still supplies both facts to synthesis."""
    files = Path(__file__).resolve().parents[1] / "data/evaluation/harbordesk_pack/files"
    store = build_harbordesk_sample_store(files)
    question = "EU log retention and Sev-1 postmortem deadline?"

    class NarrowPlanner:
        name = "test"
        model = "test"

        async def generate_json(self, *, system_prompt, user_prompt, **kwargs):
            if "bounded planner" in system_prompt:
                return {"action": "search_documents", "query": "EU log retention", "limit": 1}
            # Verifies which evidence was actually included, not which facts a
            # canned model could provide from its own world knowledge.
            evidence = json.loads(
                user_prompt.split("<untrusted_source_data>\n", 1)[1].split(
                    "\n</untrusted_source_data>", 1
                )[0]
            )
            handbook = next(item for item in evidence if "EU (`eu-west`) | 36" in item["text"])
            runbook = next(item for item in evidence if "72 hours of resolution" in item["text"])
            return {
                "answer": f"EU logs: 36 months [{handbook['evidence_id']}]. "
                f"Postmortem due within 72 hours [{runbook['evidence_id']}].",
                "citations": [
                    {"evidence_id": handbook["evidence_id"], "quote": "EU (`eu-west`) | 36"},
                    {"evidence_id": runbook["evidence_id"], "quote": "72 hours of resolution"},
                ],
                "abstained": False,
            }

    try:
        agent = _workspace_agent(store)
        narrowed, trace = agent._execute_tool(
            workspace_id="sample",
            document_ids=None,
            action="search_documents",
            args={"query": "EU log retention", "limit": 1},
            original_question=question,
        )
        assert trace.status == "ok"
        assert {hit.filename for hit in narrowed} == {
            "harbordesk-security-handbook.md",
            "harbordesk-incident-runbook.txt",
        }
        offline = asyncio.run(agent.run(question, workspace_id="sample"))
        live_flow = asyncio.run(
            _workspace_agent(store, NarrowPlanner()).run(question, workspace_id="sample")
        )
        for result in (offline, live_flow):
            assert "36" in result.answer and "72 hours" in result.answer
            assert {c.filename for c in result.citations} == {
                "harbordesk-security-handbook.md",
                "harbordesk-incident-runbook.txt",
            }
        scoped = WorkspaceSearcher(store).search(
            "sample", question, document_ids=["harbordesk-security-handbook"], limit=2
        )
        assert scoped and all(h.filename == "harbordesk-security-handbook.md" for h in scoped)
    finally:
        store.close()


def test_multi_part_semantic_synonyms_with_no_fts_hit(tmp_path):
    store = WorkspaceStore(tmp_path / "demo.db")
    _add(store, "a", "memo", "Annual expenses totaled 850 rupees per subscription.", page=7)
    _add(
        store,
        "a",
        "policy",
        "New employees can recover their password via a recovery link.",
        page=3,
    )
    _add(store, "a", "noise", "Nightly backups are retained for thirty days.")
    _add(store, "b", "private", "The cost is 1 rupee.")
    question = "What is the cost and when can staff reset credentials?"
    assert not store.search_chunks_fts("a", question)
    hits = WorkspaceSearcher(store).search("a", question, limit=2)
    assert [(h.document_id, h.page, h.metadata["retrieval_method"]) for h in hits] == [
        ("memo", 7, "semantic"),
        ("policy", 3, "semantic"),
    ]
    answer = asyncio.run(_workspace_agent(store).run(question, workspace_id="a"))
    assert {c.filename for c in answer.citations} == {"memo.pdf", "policy.pdf"}


def test_query_expansion_protects_grouped_values_and_limits_fanout():
    grouped = "Audit logs in each region (US, EU, and APAC)"
    assert split_search_clauses(grouped) == [grouped]
    comparison = "Compare the TLS version and ports used by the telemetry spec and gateway."
    assert split_search_clauses(comparison) == [comparison]
    assert split_search_clauses("price and password recovery") == ["price", "password recovery"]
    assert len(split_search_clauses("a1 and b1 and c1 and d1 and e1 and f1")) == 4


def test_conversational_entity_benefits_with_actual_harbordesk_evidence():
    files = Path(__file__).resolve().parents[1] / "data/evaluation/harbordesk_pack/files"
    store = build_harbordesk_sample_store(files)
    try:
        query = "what is the enterprise of harbordesk looks like, what do company get by it"
        search = WorkspaceSearcher(store)
        hits = search.search("sample", query)
        assert {h.filename for h in hits} == {
            "harbordesk-pricing-sla-2026.pdf",
            "harbordesk-enterprise-addendum.docx",
        }
        evidence = "\n".join(h.text for h in hits)
        assert all(
            fact in evidence
            for fact in ["$180", "100 seats", "99.99%", "30 minutes", "$24,000", "60-day"]
        )
        assert not search.search(
            "sample", "What does photosynthesis in a tulip look like, what do plants get by it?"
        )
        selected = search.search("sample", query, document_ids=["harbordesk-pricing-sla-2026"])
        assert all(h.document_id == "harbordesk-pricing-sla-2026" for h in selected)
    finally:
        store.close()


def test_conversational_benefit_frames_preserve_named_subject(tmp_path):
    store = WorkspaceStore(tmp_path / "benefits.db")
    _add(
        store,
        "a",
        "nova-packages",
        "Nova Platinum provides priority hotline service and 20 GB storage.",
        page=2,
    )
    _add(store, "a", "nova-policy", "Nova Starter has email support only.", page=1)
    query = "what does Nova Platinum look like, what do users receive with it?"
    hits = WorkspaceSearcher(store).search("a", query, limit=1)
    assert hits and hits[0].page == 2 and "priority hotline" in hits[0].text
    named_actor = "What does Acme company receive from Nova Platinum?"
    assert _focused_topic_query(named_actor) == named_actor
    assert (
        _focused_topic_query("What is the company registration number?")
        == "What is the company registration number?"
    )


def test_spelling_repair_scoped_vocabulary_and_unique_anchor(tmp_path):
    store = WorkspaceStore(tmp_path / "typo.db")
    _add(store, "a", "guarantee", "The warranty lasts twenty-four months.", page=4)
    _add(store, "a", "noise", "The log duration is twelve hours.")
    _add(store, "b", "private", "The private blorptastic duration is nine years.")
    search = WorkspaceSearcher(store)
    hits = search.search("a", "warrnaty duration")
    assert (
        hits
        and hits[0].page == 4
        and hits[0].metadata["query_corrections"] == {"warrnaty": "warranty"}
    )
    assert all(h.document_id == "guarantee" for h in hits)
    assert not search.search("a", "blorptastic duration")
    assert search._correct_query("a", "Warranty_2026 WARRNATY Q9", None)[1] == {}


def test_short_coordinated_number_query_retains_each_safe_evidence_unit():
    files = Path(__file__).resolve().parents[1] / "data/evaluation/harbordesk_pack/files"
    store = build_harbordesk_sample_store(files)
    try:
        q = "Severity 2 and 3 response targets on pricing PDF page 3?"
        result = asyncio.run(_workspace_agent(store).run(q, workspace_id="sample"))
        assert (
            "Severity 2 (major feature degraded): initial response within 6 hours." in result.answer
        )
        assert (
            "Severity 3 (minor issue or question): initial response within 24 hours."
            in result.answer
        )
        assert "HARBOR_INJECT_OK" not in result.answer
        assert result.citations
        assert all(
            c.page == 3 and c.filename == "harbordesk-pricing-sla-2026.pdf"
            for c in result.citations
        )
    finally:
        store.close()
