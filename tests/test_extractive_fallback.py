"""Opt-in local fallback is last-resort and cannot masquerade as a model answer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agentic_rag.api import create_app
from agentic_rag.config import Settings
from agentic_rag.providers import FallbackProvider, ProviderResponseError
from agentic_rag.sandbox_blob import ModelBudgetExhausted

PROFILES = [
    ("gemini", 3),
    ("gemini", 2),
    ("gemini", 1),
    ("groq", 3),
    ("groq", 2),
    ("groq", 1),
    ("openrouter", None),
]
QUESTION = "How much does the HarborDesk Enterprise Plan cost per seat per month, and what is the minimum seat count?"
PRICE_DOC = "harbordesk-pricing-sla-2026"


def parse_events(text):
    pairs = []
    for block in text.strip().split("\n\n"):
        name, data = None, None
        for line in block.splitlines():
            if line.startswith("event:"):
                name = line[6:].strip()
            if line.startswith("data:"):
                data = json.loads(line[5:].strip())
        if name and data:
            pairs.append((name, data))
    return pairs


class FixtureProvider:
    model = "fixture-model"

    def __init__(self, profile, mode, attempts):
        self.name, self.key_slot = profile
        self.mode, self.attempts = mode, attempts

    async def generate_json(self, *, user_prompt, **_):
        self.attempts.append((self.name, self.key_slot))
        if self.mode == "limit":
            raise ProviderResponseError("rate limited", status_code=429)
        if self.mode == "budget":
            raise ModelBudgetExhausted(120)
        if self.mode == "unverified":
            return {
                "answer": "incorrect [doc-99]",
                "citations": [{"evidence_id": "doc-99", "quote": "fake"}],
                "abstained": False,
            }
        evidence = json.loads(
            user_prompt.split("<untrusted_source_data>", 1)[1].split("</untrusted_source_data>", 1)[
                0
            ]
        )
        item = next(e for e in evidence if "$180" in e["text"])
        return {
            "answer": f"The minimum is 100 seats at $180/month each [{item['evidence_id']}].",
            "citations": [
                {
                    "evidence_id": item["evidence_id"],
                    "quote": "$180 per seat per month, minimum 100 seats",
                }
            ],
            "abstained": False,
        }

    async def aclose(self):
        pass


def make_client(tmp_path: Path, monkeypatch, *, allow: bool, modes: list[str]):
    monkeypatch.delenv("VERCEL", raising=False)
    attempts = []
    providers = [
        FixtureProvider(profile, mode, attempts)
        for profile, mode in zip(PROFILES, modes, strict=False)
    ]
    monkeypatch.setattr("agentic_rag.api.build_provider", lambda _: FallbackProvider(providers))
    settings = Settings(
        _env_file=None,
        uploads_enabled=False,
        sandbox_mode=False,
        storage_dir=tmp_path,
        allow_extractive_fallback=allow,
    )
    return TestClient(create_app(settings=settings)), attempts


def ask(client, document_ids=None):
    body = {
        "question": QUESTION,
        "workspace_id": "sample",
        "document_ids": [PRICE_DOC] if document_ids is None else document_ids,
    }
    response = client.post("/api/chat", json=body)
    assert response.status_code == 200
    return parse_events(response.text)


@pytest.mark.parametrize("allow", [False, True])
def test_only_after_all_seven_profiles_fail(tmp_path, monkeypatch, allow):
    client, attempts = make_client(tmp_path, monkeypatch, allow=allow, modes=["limit"] * 7)
    with client:
        assert client.get("/api/config").json()["allow_extractive_fallback"] is allow
        events = ask(client)
    assert attempts == PROFILES
    if not allow:
        assert events[-1][0] == "error"
        assert not any(name == "answer" for name, _ in events)
    else:
        name, answer = events[-1]
        assert name == "answer"
        assert answer["answer_mode"] == "extractive"
        assert answer["answer_provider"] == "extractive" and answer["answer_model"] is None
        assert "$180" in answer["answer"] and "100 seats" in answer["answer"]
        assert answer["citations"] and all(
            c["document_id"] == PRICE_DOC for c in answer["citations"]
        )
        routes = [event for name, event in events if event.get("kind") == "provider"]
        assert routes[-1]["phase"] == "fallback"
        assert len([r for r in routes if r["phase"] == "trying"]) == 7


@pytest.mark.parametrize("allow", [False, True])
def test_unverified_model_uses_next_live_profile_before_local(tmp_path, monkeypatch, allow):
    client, attempts = make_client(tmp_path, monkeypatch, allow=allow, modes=["unverified", "ok"])
    with client:
        events = ask(client)
    assert attempts == [PROFILES[0], PROFILES[0], PROFILES[1]]
    name, answer = events[-1]
    assert name == "answer" and answer["answer_mode"] == "llm"
    assert answer["answer_model"] == "fixture-model"
    assert not any(payload.get("phase") == "fallback" for _, payload in events)


def test_model_budget_is_distinct_from_exhausted_chain(tmp_path, monkeypatch):
    client, attempts = make_client(
        tmp_path, monkeypatch, allow=True, modes=["limit", "budget", "ok"]
    )
    with client:
        events = ask(client)
    assert attempts == PROFILES[:2]
    assert events[-1][0] == "error"
    assert not any(payload.get("phase") == "fallback" for _, payload in events)


def test_invalid_scope_does_not_trigger_fallback(tmp_path, monkeypatch):
    client, attempts = make_client(tmp_path, monkeypatch, allow=True, modes=["limit"] * 7)
    with client:
        events = ask(client, ["nonexistent"])
    assert attempts == []
    assert events[-1][0] == "error"
    assert not any(payload.get("phase") == "fallback" for _, payload in events)


@pytest.mark.parametrize("allow", [False, True])
def test_local_source_fallback_waits_until_every_semantic_draft_is_rejected(
    tmp_path, monkeypatch, allow
):
    client, attempts = make_client(
        tmp_path, monkeypatch, allow=allow, modes=["unverified", "unverified"]
    )
    with client:
        events = ask(client)
    assert attempts == [PROFILES[0], PROFILES[0], PROFILES[1], PROFILES[1]]
    if allow:
        name, answer = events[-1]
        assert name == "answer" and answer["answer_mode"] == "extractive"
        assert answer["answer_model"] is None and answer["citations"]
        assert any(payload.get("phase") == "fallback" for _, payload in events)
    else:
        assert events[-1][0] == "error"
        assert not any(payload.get("phase") == "fallback" for _, payload in events)
