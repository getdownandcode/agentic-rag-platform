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
from agentic_rag.sandbox_blob import Budget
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
                with pytest.raises(HTTPException) as exc:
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
