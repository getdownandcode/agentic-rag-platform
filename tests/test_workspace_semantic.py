"""Real model tests: no network calls, provider keys or mocked embeddings."""

from pathlib import Path

from agentic_rag.samples import build_harbordesk_sample_store
from agentic_rag.semantic_vectors import MODEL
from agentic_rag.workspace_retrieval import WorkspaceSearcher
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
