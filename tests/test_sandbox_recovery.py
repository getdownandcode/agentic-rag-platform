"""Synthetic recovery and admission regressions for the public sandbox."""

from __future__ import annotations

import io
import time
import zipfile

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from test_hosted_sandbox import CitationModel, config

from agentic_rag.api import create_app
from agentic_rag.sandbox import SANDBOX_COOKIE_NAME
from agentic_rag.sandbox_blob import Budget, PrivateBlob
from agentic_rag.sandbox_snapshot import Snapshot


def client_for(tmp_path, store, **overrides):
    return TestClient(
        create_app(
            settings=config(tmp_path, **overrides), sandbox_objects=store, provider=CitationModel()
        ),
        raise_server_exceptions=False,
    )


def sandbox(client):
    return next(
        w["id"] for w in client.get("/api/workspaces").json()["workspaces"] if w.get("is_sandbox")
    )


def upload(client, ws, content=b"Project Beacon recorded a lodging expense of 850 credits."):
    response = client.post(
        f"/api/workspaces/{ws}/documents", files={"file": ("note.txt", content, "text/plain")}
    )
    assert response.status_code == 202, response.text
    return response.json()["document"]["id"]


def test_exhausted_requests_do_not_restore_any_document_snapshot(
    tmp_path, shared_objects, monkeypatch
):
    with client_for(
        tmp_path, shared_objects, sandbox_model_attempts_per_day=1, sandbox_uploads_per_day=1
    ) as client:
        ws = sandbox(client)
        doc = upload(client, ws)
        budget = Budget(shared_objects, 10, 1, 1)
        assert budget.consume("attempt").allowed

        def unexpected(*args, **kwargs):
            pytest.fail("quota-denied request must not restore the document snapshot")

        monkeypatch.setattr(Snapshot, "open", unexpected)
        answer = client.post(
            "/api/chat", json={"question": "What was the expense?", "workspace_id": ws}
        )
        assert answer.status_code == 429 and answer.headers["x-rag-quota-reason"] == "daily_model"
        up = client.post(
            f"/api/workspaces/{ws}/documents", files={"file": ("other.txt", b"Other note.")}
        )
        assert up.status_code == 429 and up.headers["x-rag-quota-reason"] == "daily_upload"
        retry = client.post(f"/api/workspaces/{ws}/documents/{doc}/retry")
        assert retry.status_code == 429
        # Existing workspace's Wipe is not blocked by exhausted upload/model quotas.
        assert client.post("/api/sandbox/reset").status_code == 200


def test_corrupt_snapshot_can_be_wiped_without_decoding_it(tmp_path, shared_objects):
    with client_for(tmp_path, shared_objects) as client:
        ws = sandbox(client)
        doc = upload(client, ws)
        key = f"rag-v1/sessions/{ws}"
        original = shared_objects.read(key)
        shared_objects.put(key, b"corrupt synthetic snapshot", original.etag)
        assert client.get(f"/api/workspaces/{ws}/documents").status_code == 503
        assert client.post("/api/sandbox/reset").status_code == 200
        with zipfile.ZipFile(io.BytesIO(shared_objects.read(key).data)) as archive:
            assert archive.namelist() == ["manifest"]
        assert client.get(f"/api/workspaces/{ws}/documents").json() == {"documents": []}
        assert client.get(f"/api/workspaces/{ws}/documents/{doc}/content").status_code == 404


def test_citation_bytes_must_match_the_indexed_document_digest(tmp_path, shared_objects):
    with client_for(tmp_path, shared_objects) as client:
        ws = sandbox(client)
        doc = upload(client, ws, b"Original synthetic note number 12.")
        key = f"rag-v1/sessions/{ws}"
        original = shared_objects.read(key)
        modified = io.BytesIO()
        with (
            zipfile.ZipFile(io.BytesIO(original.data)) as old,
            zipfile.ZipFile(modified, "w") as replacement,
        ):
            for name in old.namelist():
                replacement.writestr(
                    name,
                    b"Original synthetic note number 99."
                    if name.startswith("files/")
                    else old.read(name),
                )
        shared_objects.put(key, modified.getvalue(), original.etag)
        assert client.get(f"/api/workspaces/{ws}/documents/{doc}/content").status_code == 503
        assert client.post("/api/sandbox/reset").status_code == 200


@pytest.mark.parametrize(
    "bad_counter",
    [
        b"not json",
        b"[]",
        b'{"total":-1,"bucket":0,"counts":{}}',
        b'{"total":1,"bucket":0,"counts":{"ip:fictional":"one"}}',
    ],
)
def test_invalid_counter_fails_closed_with_503(tmp_path, shared_objects, bad_counter):
    key = f"rag-v1/quota/attempt/{int(time.time()) // 86400}"
    shared_objects.put(key, bad_counter, None)
    with client_for(tmp_path, shared_objects) as client:
        blocked = client.post(
            "/api/chat", json={"workspace_id": "sample", "question": "What plans exist?"}
        )
        assert blocked.status_code == 503
        assert "storage is unavailable" in blocked.json()["detail"]
        assert not any("/quota/chat/" in k for k in shared_objects.items)
    with pytest.raises(HTTPException) as caught:
        Budget(shared_objects, 10, 8, 35).consume("attempt")
    assert caught.value.status_code == 503
    assert shared_objects.read(key).data == bad_counter


def test_blob_invalid_success_receipt_is_safe_unavailability(monkeypatch):
    monkeypatch.setattr(
        httpx, "put", lambda *a, **kw: httpx.Response(200, content=b"not a receipt")
    )
    with pytest.raises(HTTPException) as caught:
        PrivateBlob("vercel_blob_rw_fictional_test").put("synthetic", b"fixture", None)
    assert caught.value.status_code == 503


def test_preexisting_write_cannot_resurrect_a_cas_tombstone(tmp_path, shared_objects):
    cfg = config(tmp_path)
    wid = "sb-0123456789abcdef"
    initial, stale, reset = (
        Snapshot(cfg, shared_objects),
        Snapshot(cfg, shared_objects),
        Snapshot(cfg, shared_objects),
    )
    try:
        initial.open(wid, mutate=True)
        initial.indexer.save_and_enqueue(
            workspace_id=wid,
            filename="initial.txt",
            content=b"First synthetic note.",
            run_sync=True,
        )
        initial.commit()
        stale.open(wid, mutate=True)
        stale.indexer.save_and_enqueue(
            workspace_id=wid, filename="new.txt", content=b"Second synthetic note.", run_sync=True
        )
        reset.begin_reset(wid)
        reset.commit()
        with pytest.raises(HTTPException) as caught:
            stale.commit()
        assert caught.value.status_code == 409
        with zipfile.ZipFile(
            io.BytesIO(shared_objects.read(f"rag-v1/sessions/{wid}").data)
        ) as archive:
            assert archive.namelist() == ["manifest"]
    finally:
        initial.close()
        stale.close()
        reset.close()


def test_expired_signed_cookie_cannot_restore_old_documents(tmp_path, shared_objects, monkeypatch):
    import agentic_rag.sandbox_snapshot as module

    with client_for(tmp_path, shared_objects, sandbox_ttl_seconds=60) as client:
        ws = sandbox(client)
        doc = upload(client, ws)
        original_cookie = client.cookies.get(SANDBOX_COOKIE_NAME)
        current = module.time.time()
        monkeypatch.setattr(module.time, "time", lambda: current + 61)
        cookie = {"Cookie": f"{SANDBOX_COOKIE_NAME}={original_cookie}"}
        base = f"/api/workspaces/{ws}/documents/{doc}"
        assert client.get(base, headers=cookie).status_code == 404
        assert client.get(base + "/preview", headers=cookie).status_code == 404
        assert client.get(base + "/content", headers=cookie).status_code == 404


def test_hosted_browser_cross_origin_cannot_mutate_even_with_cookie(tmp_path, shared_objects):
    with client_for(tmp_path, shared_objects) as client:
        ws = sandbox(client)
        doc = upload(client, ws)
        path = f"/api/workspaces/{ws}/documents/{doc}"
        alien = {
            "Origin": "http://other.example.test",
            "Sec-Fetch-Site": "same-site",
            "X-Forwarded-Host": "other.example.test",
        }
        assert client.delete(path, headers=alien).status_code == 403
        assert client.post("/api/sandbox/reset", headers=alien).status_code == 403
        assert client.get(path + "/content").status_code == 200
        assert (
            client.post(
                "/api/sandbox/reset",
                headers={"Origin": "http://testserver", "Sec-Fetch-Site": "same-origin"},
            ).status_code
            == 200
        )
        assert client.get(path + "/content").status_code == 404
