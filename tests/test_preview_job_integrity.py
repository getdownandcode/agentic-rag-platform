"""Regression for duplicate first indexing, worker recovery and safe citation previews."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, urlsplit

from fastapi.testclient import TestClient
from test_hosted_sandbox import CitationModel, config

import agentic_rag.indexer as indexing
from agentic_rag.api import create_app
from agentic_rag.config import Settings
from agentic_rag.indexer import WorkspaceIndexer
from agentic_rag.workspace_store import WorkspaceStore


def local_cfg(path):
    return Settings(_env_file=None, storage_dir=path, uploads_enabled=True, llm_provider="none")


def test_first_csv_indexing_never_runs_twice_and_preview_is_ready(tmp_path, monkeypatch):
    original = indexing.parse_document
    calls = []

    def counted(*args, **kwargs):
        calls.append(kwargs["document_id"])
        return original(*args, **kwargs)

    monkeypatch.setattr(indexing, "parse_document", counted)
    app = create_app(settings=local_cfg(tmp_path), provider=None)
    with TestClient(app) as client:
        csv = (
            "idx,region,value\n" + "\n".join(f"{i},R{i % 4},{i * 10}" for i in range(1, 101)) + "\n"
        ).encode()
        response = client.post(
            "/api/workspaces/default/documents", files={"file": ("big.csv", csv, "text/csv")}
        )
        assert response.status_code == 202
        doc = response.json()["document"]["id"]
        worker = app.state.indexer
        worker.wait_until_idle()
        assert calls == [doc]
        preview = client.get(
            f"/api/workspaces/default/documents/{doc}/preview", params={"row": 50, "row_end": 60}
        )
        assert preview.status_code == 200
        assert preview.json()["row_start"] == 50
        assert len(preview.json()["table"]["rows"]) == 60


def test_job_claim_prevents_duplicate_processing_even_across_stores(tmp_path):
    cfg = local_cfg(tmp_path)
    store = WorkspaceStore(cfg.resolved_workspace_db_path)
    indexer = WorkspaceIndexer(settings=cfg, store=store)
    doc, _ = indexer.save_and_enqueue(
        workspace_id="default",
        filename="note.txt",
        content=b"Ordinary synthetic note.",
        start_worker=False,
    )
    doc_id = doc["id"]
    other = WorkspaceStore(cfg.resolved_workspace_db_path)
    job = store.enqueue_job("default", doc_id)
    assert other.enqueue_job("default", doc_id)["id"] == job["id"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(lambda s: s.mark_job_started(job["id"], "default", doc_id), [store, other])
        )
    assert sorted(results) == [False, True]
    assert store.get_document("default", doc_id)["status"] == "indexing"
    # Recovered work can be legitimately claimed once after an interruption.
    assert (job["id"], "default", doc_id) in store.recover_stuck_jobs()
    assert store.mark_job_started(job["id"], "default", doc_id)
    assert not store.mark_job_started(job["id"], "default", doc_id)
    store.close()
    other.close()


def test_stop_timeout_never_starts_second_worker_and_restart_recovers(tmp_path, monkeypatch):
    cfg = local_cfg(tmp_path)
    store = WorkspaceStore(cfg.resolved_workspace_db_path)
    indexer = WorkspaceIndexer(settings=cfg, store=store)
    original = indexing.parse_document
    parsing = threading.Event()
    release = threading.Event()

    def block_first(*a, **kw):
        if kw["filename"] == "first.txt":
            parsing.set()
            assert release.wait(timeout=10)
        return original(*a, **kw)

    monkeypatch.setattr(indexing, "parse_document", block_first)
    try:
        first, _ = indexer.save_and_enqueue(
            workspace_id="default", filename="first.txt", content=b"First synthetic note."
        )
        assert parsing.wait(5)
        second, _ = indexer.save_and_enqueue(
            workspace_id="default", filename="second.txt", content=b"Second synthetic note."
        )
        worker = indexer._worker
        indexer.stop(timeout=0)
        assert indexer._worker is worker and worker.is_alive()
        assert not indexer.start()
        release.set()
        worker.join(timeout=10)
        assert not worker.is_alive()
        assert indexer.start()
        indexer.wait_until_idle(timeout=10)
        assert store.get_document("default", first["id"])["status"] == "ready"
        assert store.get_document("default", second["id"])["status"] == "ready"
    finally:
        release.set()
        indexer.stop()
        store.close()


def test_private_preview_text_in_body_and_opaque_link_keeps_exact_document(
    tmp_path, shared_objects
):
    cfg = config(tmp_path)
    with (
        TestClient(
            create_app(settings=cfg, sandbox_objects=shared_objects, provider=CitationModel())
        ) as owner,
        TestClient(
            create_app(
                settings=config(tmp_path / "outside"),
                sandbox_objects=shared_objects,
                provider=CitationModel(),
            )
        ) as outsider,
    ):
        ws = next(
            w["id"]
            for w in owner.get("/api/workspaces").json()["workspaces"]
            if w.get("is_sandbox")
        )
        text = "Project Beacon recorded a lodging expense of 850 credits."
        title = "Fictional internal heading"
        source = f"# {title}\n{text}\n".encode()
        upload = owner.post(
            f"/api/workspaces/{ws}/documents", files={"file": ("note.md", source, "text/markdown")}
        )
        assert upload.status_code == 202
        doc = upload.json()["document"]["id"]
        answer = owner.post(
            "/api/chat", json={"question": "What was the lodging expense?", "workspace_id": ws}
        )
        payload = [
            json.loads(line[6:]) for line in answer.text.splitlines() if line.startswith("data: ")
        ][-1]
        citation = payload["citations"][0]
        link = urlsplit(citation["url"])
        assert set(parse_qs(link.query)) == {"chunk_id"}
        base = f"/api/workspaces/{ws}/documents/{doc}"
        assert link.path == base + "/preview"
        direct = owner.get(citation["url"])
        assert direct.status_code == 200
        assert any(b["highlighted"] and text in b["text"] for b in direct.json()["blocks"])
        assert owner.get(direct.json()["content_url"]).content == source
        body = {"excerpt": text, "section": title}
        post = owner.post(base + "/preview", json=body)
        assert post.status_code == 200 and post.headers["cache-control"] == "private, no-store"
        assert any(b["highlighted"] and text in b["text"] for b in post.json()["blocks"])
        assert outsider.post(base + "/preview", json=body).status_code == 404
        assert outsider.get(citation["url"]).status_code == 404
        assert (
            owner.get(base + "/preview", params={"chunk_id": "unrelated-opaque-id"}).status_code
            == 404
        )
        assert owner.get(base + "/preview", params={"excerpt": text}).status_code == 400
        assert outsider.get(base + "/preview", params={"excerpt": text}).status_code == 404


def test_wrong_workspace_delete_does_not_poison_queued_document(tmp_path):
    cfg = local_cfg(tmp_path)
    store = WorkspaceStore(cfg.resolved_workspace_db_path)
    indexer = WorkspaceIndexer(settings=cfg, store=store)
    try:
        doc, _ = indexer.save_and_enqueue(
            workspace_id="alpha",
            filename="note.txt",
            content=b"Fictional authorized note.",
            start_worker=False,
        )
        store.ensure_workspace("beta")
        assert indexer.delete_document("beta", doc["id"]) is None
        indexer.start()
        indexer.wait_until_idle()
        assert store.get_document("alpha", doc["id"])["status"] == "ready"
    finally:
        indexer.stop()
        store.close()


def test_concurrent_duplicate_upload_uses_single_original(tmp_path, monkeypatch):
    cfg = local_cfg(tmp_path)
    store = WorkspaceStore(cfg.resolved_workspace_db_path)
    indexer = WorkspaceIndexer(settings=cfg, store=store)
    rendezvous = threading.Barrier(2)
    original_lookup = store.find_document_by_hash

    def both_see_miss(*args, **kwargs):
        found = original_lookup(*args, **kwargs)
        if found is None:
            rendezvous.wait(timeout=5)
        return found

    monkeypatch.setattr(store, "find_document_by_hash", both_see_miss)
    content = b"Fictional duplicate data."
    try:

        def upload(name):
            return indexer.save_and_enqueue(
                workspace_id="local", filename=name, content=content, start_worker=False
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(upload, ["first.txt", "second.txt"]))
        assert sorted(duplicate for _, duplicate in results) == [False, True]
        assert results[0][0]["id"] == results[1][0]["id"]
        originals = list((cfg.effective_storage_dir / "files" / "local").glob("*/*"))
        assert len(originals) == 1 and originals[0].read_bytes() == content
        indexer.start()
        indexer.wait_until_idle()
        assert store.get_document("local", results[0][0]["id"])["status"] == "ready"
    finally:
        indexer.stop()
        store.close()
