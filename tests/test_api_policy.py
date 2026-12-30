"""Request-validation, legacy-record and workspace-authorization regressions."""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient
from test_hosted_sandbox import CitationModel, config

from agentic_rag.api import create_app
from agentic_rag.api_policy import MAX_METADATA_CHARS
from agentic_rag.config import Settings
from agentic_rag.indexer import WorkspaceIndexer
from agentic_rag.workspace_store import WorkspaceStore


@pytest.mark.parametrize(
    "metadata,status",
    [
        ('{"score":NaN}', 400),
        ('{"nested":[Infinity]}', 400),
        ('{"score":1e999}', 400),
        ('{"value":"\\ud800"}', 400),
        ('{"a":' + "[" * 1500 + "null" + "]" * 1500 + "}", 400),
        ('["not an object"]', 400),
        (" " * (MAX_METADATA_CHARS + 1), 413),
    ],
)
def test_invalid_upload_metadata_leaves_no_document_or_original(tmp_path, metadata, status):
    cfg = Settings(_env_file=None, storage_dir=tmp_path, uploads_enabled=True, llm_provider="none")
    with TestClient(create_app(settings=cfg, provider=None)) as client:
        path = "/api/workspaces/default/documents"
        response = client.post(
            path, files={"file": ("note.txt", b"Synthetic note.")}, data={"metadata": metadata}
        )
        assert response.status_code == status
        assert client.get(path).json() == {"documents": []}
        root = cfg.effective_storage_dir / "files"
        assert not any(path.is_file() for path in root.rglob("*"))


def test_historical_nonfinite_metadata_no_longer_breaks_preview(tmp_path):
    cfg = Settings(_env_file=None, storage_dir=tmp_path, uploads_enabled=True, llm_provider="none")
    store = WorkspaceStore(cfg.resolved_workspace_db_path)
    worker = WorkspaceIndexer(settings=cfg, store=store)
    doc, _ = worker.save_and_enqueue(
        workspace_id="default",
        filename="old.txt",
        content=b"Historic synthetic note.",
        metadata={"score": float("nan"), "nested": [1, float("inf"), {"lost": float("-inf")}]},
        run_sync=True,
    )
    with TestClient(create_app(settings=cfg, workspace_store=store, provider=None)) as client:
        path = f"/api/workspaces/default/documents/{doc['id']}/preview"
        for response in (client.get(path), client.post(path, json={})):
            assert response.status_code == 200
            metadata = response.json()["document"]["metadata"]
            assert metadata == {"score": None, "nested": [1, None, {"lost": None}]}
        assert math.isnan(store.get_document("default", doc["id"])["metadata"]["score"])
    store.close()


def test_preview_shared_model_validates_selectors_and_keeps_cookie_scope(tmp_path, shared_objects):
    with (
        TestClient(
            create_app(
                settings=config(tmp_path / "owner"),
                sandbox_objects=shared_objects,
                provider=CitationModel(),
            )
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
        base = f"/api/workspaces/{ws}/documents"
        response = owner.post(
            base,
            files={"file": ("note.md", b"# Section\nSynthetic note.")},
            data={"metadata": '{"team":"example","source_url":"https://example.com/unrelated"}'},
        )
        assert response.status_code == 202
        assert response.json()["document"]["metadata"] == {"team": "example"}
        doc = response.json()["document"]["id"]
        preview = f"{base}/{doc}/preview"
        for invalid in (
            {"page": 0},
            {"row": -1},
            {"chunk_id": "invalid/locator"},
            {"page": 10**30},
            {"row": 10**30},
            {"row_end": 10**30},
        ):
            assert owner.get(preview, params=invalid).status_code == 422
            assert owner.post(preview, json=invalid).status_code == 422
        assert owner.get(preview).status_code == 200
        assert owner.post(preview, json={"excerpt": "Synthetic note."}).status_code == 200
        assert outsider.get(preview).status_code == 404
        assert outsider.post(preview, json={"excerpt": "Synthetic note."}).status_code == 404
