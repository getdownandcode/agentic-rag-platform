import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from agentic_rag.api import create_app
from agentic_rag.config import Settings
from agentic_rag.sandbox_blob import Budget, ModelBudgetExhausted
from agentic_rag.sandbox_snapshot import Snapshot


def config(path: Path, **overrides):
    return Settings(
        _env_file=None,
        storage_dir=path,
        uploads_enabled=False,
        sandbox_mode=True,
        sandbox_secret="fictional-shared-demo-test-secret",
        **overrides,
    )


class CitationModel:
    name = "fixture"
    model = "grounded-test-double"

    async def generate_json(self, *, system_prompt, user_prompt, **kwargs):
        if "citations" not in system_prompt:
            return {"action": "answer"}
        items = json.loads(
            user_prompt.split("<untrusted_source_data>")[1].split("</untrusted_source_data>")[0]
        )
        item = next(i for i in items if "850 credits" in i["text"])
        return {
            "answer": "The expense was 850 credits.",
            "abstained": False,
            "citations": [{"evidence_id": item["evidence_id"], "quote": "850 credits"}],
        }


def fictional_pdf():
    writer = PdfWriter()
    page = writer.add_blank_page(width=620, height=300)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})}
    )
    stream = DecodedStreamObject()
    stream.set_data(
        b"BT /F1 12 Tf 25 250 Td (Project Beacon recorded a lodging expense of 850 credits.) Tj ET"
    )
    page[NameObject("/Contents")] = writer._add_object(stream)
    data = io.BytesIO()
    writer.write(data)
    return data.getvalue()


def exercise_two_instances(tmp_path, objects):
    def client(name):
        return TestClient(
            create_app(
                settings=config(tmp_path / name), sandbox_objects=objects, provider=CitationModel()
            )
        )

    with client("worker-a") as a, client("worker-b") as b, client("outsider") as outsider:
        ws = next(
            w["id"] for w in a.get("/api/workspaces").json()["workspaces"] if w.get("is_sandbox")
        )
        b.cookies.update(a.cookies)
        url = f"/api/workspaces/{ws}/documents"
        file = fictional_pdf()
        post = a.post(url, files={"file": ("beacon.pdf", file, "application/pdf")})
        assert post.status_code == 202, post.text
        doc = post.json()["document"]
        assert doc["status"] == "ready"
        assert [d["id"] for d in b.get(url).json()["documents"]] == [doc["id"]]
        assert b.get(f"{url}/{doc['id']}/content").content == file
        assert outsider.get(f"{url}/{doc['id']}/content").status_code == 404
        assert outsider.delete(f"{url}/{doc['id']}").status_code == 404
        response = b.post(
            "/api/chat",
            json={"workspace_id": ws, "question": "What was Project Beacon's lodging expense?"},
        )
        assert response.status_code == 200, response.text
        parts = [
            json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
        ]
        answer = parts[-1]
        assert answer["answer_provider"] == "fixture", answer
        cite = answer["citations"][0]
        assert cite["document_id"] == doc["id"] and "850" in answer["answer"]
        assert a.get(cite["url"]).status_code == 200
        assert a.post("/api/sandbox/reset").status_code == 200
        assert b.get(url).json()["documents"] == []
        assert b.get(f"{url}/{doc['id']}/content").status_code == 404
        raw = objects.read(f"rag-v1/sessions/{ws}")
        assert zipfile.ZipFile(io.BytesIO(raw.data)).namelist() == ["manifest"]
    for f in tmp_path.rglob("files"):
        assert not list(f.iterdir())


def test_two_instances_upload_pdf_query_citation_wipe(tmp_path, shared_objects):
    exercise_two_instances(tmp_path, shared_objects)


def test_stale_upload_cannot_resurrect_after_reset(tmp_path, shared_objects):
    cfg = config(tmp_path)
    first, reset = Snapshot(cfg, shared_objects), Snapshot(cfg, shared_objects)
    try:
        for state in (first, reset):
            state.open("sb-0123456789abcdef", mutate=True)
        reset.commit()
        with pytest.raises(HTTPException) as caught:
            first.commit()
        assert caught.value.status_code == 409
    finally:
        first.close()
        reset.close()


def test_budget_two_workers_concurrent_and_next_utc_day(shared_objects):
    budgets = [Budget(shared_objects, 4, 2, 3), Budget(shared_objects, 4, 2, 3)]

    def consume(i):
        return budgets[i % 2].consume("attempt", now=1200)[0]

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(consume, range(12))) == 3
    assert budgets[1].consume("attempt", now=86401)[0]
    assert budgets[0].consume("chat", ip="a", workspace="b", limit=1, now=1200)[0]
    assert not budgets[1].consume("chat", ip="a", workspace="c", limit=1, now=1201)[0]
    assert budgets[1].consume("chat", ip="a", workspace="c", limit=1, now=2200)[0]


def test_production_fails_closed_without_shared_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("BLOB_READ_WRITE_TOKEN", raising=False)
    with TestClient(create_app(settings=config(tmp_path), provider=CitationModel())) as c:
        assert c.get("/api/config").json()["allow_uploads"] is False
        r = c.post(
            "/api/chat", json={"workspace_id": "sample", "question": "Tell me about expenses"}
        )
        assert r.status_code == 503 and "storage" in r.json()["detail"].lower()


def test_origin_requests_uncompressed_representation_for_strong_etag(monkeypatch):
    import httpx

    from agentic_rag.sandbox_blob import PrivateBlob

    def origin(url, *, headers, **kwargs):
        assert headers["Accept-Encoding"] == "identity" and kwargs["params"]["cache"] == "0"
        return httpx.Response(200, content=b"example", headers={"etag": '"revision"'})

    monkeypatch.setattr(httpx, "get", origin)
    assert PrivateBlob("vercel_blob_rw_fictional_test").read("fixture").etag == '"revision"'


def test_model_budget_stops_provider_before_transport(shared_objects):
    import asyncio

    import httpx

    from agentic_rag.providers import GroqProvider
    from agentic_rag.sandbox_blob import current_budget

    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "example"}}]})

    async def check():
        token = current_budget.set(Budget(shared_objects, 10, 8, 1))
        try:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
                llm = GroqProvider(api_key="fictional", http_client=client)
                assert await llm.generate_text(system_prompt="a", user_prompt="b") == "example"
                with pytest.raises(ModelBudgetExhausted) as exc:
                    await llm.generate_text(system_prompt="a", user_prompt="b")
                assert exc.value.status_code == 429 and len(calls) == 1
        finally:
            current_budget.reset(token)

    asyncio.run(check())


def test_expired_snapshot_never_materializes_old_originals(tmp_path, shared_objects, monkeypatch):
    import agentic_rag.sandbox_snapshot as module

    cfg = config(tmp_path)
    first, later = Snapshot(cfg, shared_objects), Snapshot(cfg, shared_objects)
    wid = "sb-0123456789abcdef"
    try:
        now = module.time.time()
        first.open(wid, mutate=True)
        first.indexer.save_and_enqueue(
            workspace_id=wid,
            filename="old.txt",
            content=b"An old synthetic test note.",
            run_sync=True,
        )
        first.commit()
        monkeypatch.setattr(module.time, "time", lambda: now + cfg.sandbox_ttl_seconds + 1)
        later.open(wid, mutate=False)
        assert later.store.list_documents(wid) == []
        assert not (Path(later.tmp.name) / "files").exists()
    finally:
        first.close()
        later.close()


def test_daily_chat_and_visitor_window_are_distinct(tmp_path, shared_objects):
    cfg = config(tmp_path, sandbox_chats_per_day=2, sandbox_chats_per_window=1)
    with TestClient(
        create_app(settings=cfg, sandbox_objects=shared_objects, provider=CitationModel())
    ) as client:
        # Sample questions count across visitor sessions. No external model calls.
        question = {"workspace_id": "sample", "question": "What is the available evidence?"}
        assert client.post("/api/chat", json=question).status_code == 200
        window = client.post("/api/chat", json=question)
        assert window.status_code == 429
        assert window.headers["x-rag-quota-reason"] == "visitor_window"
        assert 0 < int(window.headers["retry-after"]) <= 900
        assert "browser or network" in window.json()["detail"]
        with TestClient(
            create_app(settings=cfg, sandbox_objects=shared_objects, provider=CitationModel())
        ) as other:
            assert (
                other.post(
                    "/api/chat", json=question, headers={"x-forwarded-for": "203.0.113.8"}
                ).status_code
                == 200
            )
            daily = other.post("/api/chat", json=question)
            assert daily.status_code == 429
            assert daily.headers["x-rag-quota-reason"] == "daily_chat"
            assert "shared daily chat allowance" in daily.json()["detail"]
            assert "05:30 IST" in daily.json()["detail"]
            assert int(daily.headers["retry-after"]) > 0


def test_exhausted_model_budget_rejects_before_charging_chat(tmp_path, shared_objects):
    budget = Budget(shared_objects, 5, 8, 1)
    assert budget.consume("attempt").allowed
    cfg = config(tmp_path, sandbox_chats_per_day=5, sandbox_model_attempts_per_day=1)
    with TestClient(
        create_app(settings=cfg, sandbox_objects=shared_objects, provider=CitationModel())
    ) as client:
        result = client.post(
            "/api/chat", json={"workspace_id": "sample", "question": "Can I ask a question?"}
        )
        assert result.status_code == 429
        assert result.headers["x-rag-quota-reason"] == "daily_model"
        assert "AI model-call allowance" in result.json()["detail"]
        assert int(result.headers["retry-after"]) > 0
        assert not any("/quota/chat/" in k for k in shared_objects.items)


def test_extractive_opt_in_does_not_bypass_exhausted_model_admission(tmp_path, shared_objects):
    from agentic_rag.sandbox import SandboxManager
    from agentic_rag.sandbox_blob import current_budget, reserve_model_attempt
    from agentic_rag.workspace_store import WorkspaceStore

    cfg = config(tmp_path, allow_extractive_fallback=True)
    assert cfg.allow_extractive_fallback is True
    budget = Budget(shared_objects, 1, 8, 1)
    assert budget.consume("attempt").allowed
    token = current_budget.set(budget)
    store = WorkspaceStore(":memory:")
    try:
        manager = SandboxManager(settings=cfg, store=store)
        decision = manager.check_chat_rate("synthetic", "sb-0123456789abcdef")
        assert not decision.allowed
        with pytest.raises(ModelBudgetExhausted):
            decision.require_allowed("chat")
        with pytest.raises(ModelBudgetExhausted):
            reserve_model_attempt()
        assert not any("/quota/chat/" in k for k in shared_objects.items)
    finally:
        store.close()
        current_budget.reset(token)
