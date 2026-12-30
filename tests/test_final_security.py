"""Final hosted API request bounds and private-response cache regressions."""

import pytest
from fastapi.testclient import TestClient
from test_hosted_sandbox import CitationModel, config

from agentic_rag.api import create_app
from agentic_rag.models import ChatRequest


@pytest.mark.parametrize("ids", [["a"] * 201, ["a" * 129], [""]])
def test_invalid_document_scope_is_rejected_before_admission(tmp_path, shared_objects, ids):
    app = create_app(
        settings=config(tmp_path), sandbox_objects=shared_objects, provider=CitationModel()
    )
    with TestClient(app) as client:
        result = client.post(
            "/api/chat",
            json={"workspace_id": "sample", "question": "What plans exist?", "document_ids": ids},
        )
        assert result.status_code == 422
        assert not any("/quota/" in key for key in shared_objects.items)


def test_document_scope_keeps_context_compatible_boundaries():
    allowed = [str(i) for i in range(200)]
    request = ChatRequest(question="What plans exist?", document_ids=allowed)
    assert request.document_ids == allowed
    assert ChatRequest(question="What plans exist?").document_ids is None
    assert ChatRequest(question="What plans exist?", document_ids=[]).document_ids == []


def test_private_api_responses_are_not_cached_even_between_clients(tmp_path, shared_objects):
    def visitor(name):
        return TestClient(
            create_app(
                settings=config(tmp_path / name),
                sandbox_objects=shared_objects,
                provider=CitationModel(),
            )
        )

    with visitor("owner") as owner, visitor("outside") as outsider:
        workspaces = owner.get("/api/workspaces")
        ws = next(w["id"] for w in workspaces.json()["workspaces"] if w.get("is_sandbox"))
        base = f"/api/workspaces/{ws}/documents"
        upload = owner.post(
            base,
            files={
                "file": ("note.txt", b"Project Beacon recorded a lodging expense of 850 credits.")
            },
        )
        assert upload.status_code == 202
        doc_url = f"{base}/{upload.json()['document']['id']}"
        assert (owner.get(base)).json()["documents"]
        chat = owner.post(
            "/api/chat", json={"workspace_id": ws, "question": "What was the lodging expense?"}
        )
        assert "event: answer" in chat.text
        unauthorized = outsider.get(doc_url)
        assert unauthorized.status_code == 404
        for response in (
            workspaces,
            upload,
            owner.get(base),
            owner.get(doc_url),
            owner.get(doc_url + "/preview"),
            owner.get(doc_url + "/content"),
            chat,
            unauthorized,
        ):
            assert "private" in response.headers.get("cache-control", "")
            assert "no-store" in response.headers.get("cache-control", "")
        reset = owner.post("/api/sandbox/reset")
        assert reset.status_code == 200
        assert "no-store" in reset.headers.get("cache-control", "")
        assert owner.get(doc_url).status_code == 404
