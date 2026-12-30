"""ASGI streaming and per-request routing regressions; no actual provider calls."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from agentic_rag.api import create_app
from agentic_rag.config import Settings
from agentic_rag.providers import FallbackProvider, ProviderResponseError

PAYLOAD = {
    "question": "What is the HarborDesk Enterprise Plan price?",
    "workspace_id": "sample",
    "document_ids": ["harbordesk-pricing-sla-2026"],
}


class SlowProvider:
    name, model, key_slot = "gemini", "fixture-slow-model", 3

    def __init__(self):
        self.started = False
        self.cancelled = False
        self.closed = False

    async def generate_json(self, **_):
        self.started = True
        try:
            await asyncio.Event().wait()  # An upstream stall has no ordinary completion.
        except asyncio.CancelledError:
            self.cancelled = True
            raise

    async def aclose(self):
        self.closed = True


def make_settings(tmp_path: Path, monkeypatch, timeout=90.0):
    monkeypatch.delenv("VERCEL", raising=False)
    return Settings(
        _env_file=None,
        uploads_enabled=False,
        sandbox_mode=False,
        storage_dir=tmp_path,
        allow_extractive_fallback=True,
        chat_timeout_seconds=timeout,
    )


def sse_payloads(text, event):
    return [
        json.loads(block.split("data: ", 1)[1])
        for block in text.strip().split("\n\n")
        if block.startswith(f"event: {event}\n")
    ]


def valid_draft(prompt):
    items = json.loads(
        prompt.split("<untrusted_source_data>", 1)[1].split("</untrusted_source_data>", 1)[0]
    )
    item = next(i for i in items if "$180" in i["text"])
    return {
        "answer": f"The minimum is 100 seats at $180 per seat per month [{item['evidence_id']}].",
        "citations": [
            {
                "evidence_id": item["evidence_id"],
                "quote": "$180 per seat per month, minimum 100 seats",
            }
        ],
        "abstained": False,
    }


def isolate_provider_wait(monkeypatch):
    """Test the API's SSE/cancellation lifecycle separately from embedding/retrieval latency."""

    async def run(agent, question, **_):
        assert agent.provider is not None, "a timeout/disconnect must not invoke offline synthesis"
        await agent.provider.generate_json(system_prompt="JSON", user_prompt=question)
        raise AssertionError("the slow model should only exit by cancellation")

    monkeypatch.setattr("agentic_rag.api.WorkspaceAgent.run", run)


def test_overall_deadline_cancels_inflight_chat_and_never_calls_offline(tmp_path, monkeypatch):
    first, second = SlowProvider(), SlowProvider()
    isolate_provider_wait(monkeypatch)
    monkeypatch.setattr(
        "agentic_rag.api.build_provider", lambda _: FallbackProvider([first, second])
    )
    app = create_app(settings=make_settings(tmp_path, monkeypatch, timeout=1.0))
    with TestClient(app) as client:
        assert client.get("/api/workspaces/sample/documents").status_code == 200
        response = client.post("/api/chat", json=PAYLOAD)
    assert response.status_code == 200
    assert sse_payloads(response.text, "error")[0]["code"] == "CHAT_TIMEOUT"
    assert not sse_payloads(response.text, "answer")
    assert not any(e.get("phase") == "fallback" for e in sse_payloads(response.text, "status"))
    assert first.started and first.cancelled and not second.started
    assert first.closed and second.closed


def test_asgi_disconnect_cancels_active_provider_without_starting_backup(tmp_path, monkeypatch):
    first, second = SlowProvider(), SlowProvider()
    isolate_provider_wait(monkeypatch)
    monkeypatch.setattr("agentic_rag.api._SSE_HEARTBEAT_SECONDS", 0.02)
    observed_heartbeat = False
    monkeypatch.setattr(
        "agentic_rag.api.build_provider", lambda _: FallbackProvider([first, second])
    )
    app = create_app(settings=make_settings(tmp_path, monkeypatch))

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            assert (await client.get("/api/workspaces/sample/documents")).status_code == 200
        disconnect = asyncio.Event()
        received = False

        async def receive():
            nonlocal received
            if not received:
                received = True
                return {
                    "type": "http.request",
                    "body": json.dumps(PAYLOAD).encode(),
                    "more_body": False,
                }
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            nonlocal observed_heartbeat
            if (
                message["type"] == "http.response.body"
                and b": keepalive" in message.get("body", b"")
                and first.started
            ):
                # The client disconnects only after an actual heartbeat while inference is pending.
                observed_heartbeat = True
                disconnect.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "scheme": "http",
            "method": "POST",
            "path": "/api/chat",
            "raw_path": b"/api/chat",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 10000),
            "server": ("test", 80),
        }
        await asyncio.wait_for(app(scope, receive, send), timeout=4.0)

    asyncio.run(run())
    assert observed_heartbeat
    assert first.started and first.cancelled and not second.started
    assert first.closed and second.closed


def test_concurrent_chats_do_not_share_failed_primary_or_answer_provenance(tmp_path, monkeypatch):
    class Account:
        def __init__(self, name):
            self.name = name
            self.model = name + "-fixture"

        async def generate_json(self, *, user_prompt, **_):
            await asyncio.sleep(0.01)
            if self.name == "gemini" and "price per seat" in user_prompt:
                raise ProviderResponseError("fixture rate limit", status_code=429)
            return valid_draft(user_prompt)

        async def aclose(self):
            pass

    monkeypatch.setattr(
        "agentic_rag.api.build_provider",
        lambda _: FallbackProvider([Account("gemini"), Account("groq")]),
    )
    app = create_app(settings=make_settings(tmp_path, monkeypatch))

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            assert (await client.get("/api/workspaces/sample/documents")).status_code == 200
            price, quantity = await asyncio.gather(
                client.post(
                    "/api/chat",
                    json={**PAYLOAD, "question": "What is the Enterprise Plan price per seat?"},
                ),
                client.post(
                    "/api/chat",
                    json={**PAYLOAD, "question": "What is the Enterprise Plan minimum seat count?"},
                ),
            )
            return price.text, quantity.text

    price, quantity = asyncio.run(run())
    assert sse_payloads(price, "answer")[0]["answer_provider"] == "groq"
    assert sse_payloads(quantity, "answer")[0]["answer_provider"] == "gemini"
    assert [
        e["provider"] for e in sse_payloads(quantity, "status") if e.get("phase") == "trying"
    ] == ["gemini"]
    assert not sse_payloads(price, "error") and not sse_payloads(quantity, "error")
