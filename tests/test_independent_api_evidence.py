"""Independent API regression: source scope, follow-up, and candidate evidence."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from agentic_rag.api import create_app
from agentic_rag.config import Settings
from scripts.evaluate_independent_holdout import CORPUS, _parse_sse_events, _upload_and_wait


def _settings(tmp_path):
    return Settings(
        _env_file=None,
        retrieval_mode="demo",
        llm_provider="none",
        storage_dir=tmp_path / "storage",
        uploads_enabled=True,
        sandbox_mode=False,
    )


def _index(client, tmp_path):
    corpus_dir = tmp_path / "files"
    corpus_dir.mkdir()
    for name, text in CORPUS.items():
        (corpus_dir / name).write_text(text, encoding="utf-8")
    ws = client.post("/api/workspaces", json={"name": "Independent evidence"})
    ws.raise_for_status()
    wid = ws.json()["workspace"]["id"]
    return wid, list(_upload_and_wait(client, wid, corpus_dir).values())


def _ask(client, wid, ids, question, previous=None):
    payload = {"workspace_id": wid, "document_ids": ids, "question": question}
    if previous:
        payload["previous_context"] = {
            "workspace_id": wid,
            "document_ids": ids,
            "question": previous,
        }
    response = client.post("/api/chat", json=payload)
    response.raise_for_status()
    return next(data for name, data in _parse_sse_events(response.text) if name == "answer")


def test_named_location_followup_and_specific_policy_through_api(tmp_path):
    with TestClient(create_app(settings=_settings(tmp_path), provider=None)) as client:
        wid, ids = _index(client, tmp_path)
        assert not _ask(client, wid, ids, "What are the Tokyo branch reading room hours?")[
            "citations"
        ]
        assert not _ask(
            client, wid, ids, "How long is paid parental leave for Lakebridge employees?"
        )["citations"]
        answer = _ask(
            client,
            wid,
            ids,
            "And how many complimentary guest passes?",
            previous="What does the Maker pass include?",
        )
        assert "two complimentary guest passes" in answer["answer"]
        assert {c["filename"] for c in answer["citations"]} == {"membership-catalog.md"}
        changed = _ask(
            client,
            wid,
            ids,
            "And what about Gold pass?",
            previous="What does the Maker pass include?",
        )
        assert "Gold pass costs $45" in changed["answer"]
        answer = _ask(
            client,
            wid,
            ids,
            "How often are recovery snapshots made and when is a post-incident review due?",
        )
        assert "2 hours" in answer["answer"] and "48 hours" in answer["answer"]
        assert {c["filename"] for c in answer["citations"]} == {
            "operations-runbook.txt",
            "incident-response.md",
        }


def test_secondary_semantic_candidate_reaches_grounded_model_context(tmp_path):
    quote = (
        "Employees who forget their password recover access through the identity recovery portal."
    )

    class EvidenceProbe:
        name = "mock"
        model = "mock"
        calls = 0

        async def generate_json(self, *, system_prompt, user_prompt, **kwargs):
            self.calls += 1
            assert "grounded document analyst" in system_prompt
            payload = json.loads(
                user_prompt.split("<untrusted_source_data>\n", 1)[1].split(
                    "\n</untrusted_source_data>", 1
                )[0]
            )
            evidence = next(row for row in payload if quote in row["text"])
            assert evidence["filename"] == "operations-runbook.txt"
            assert evidence["retrieval_confidence"] == "candidate"
            return {
                "answer": f"Use the identity recovery portal [{evidence['evidence_id']}].",
                "citations": [{"evidence_id": evidence["evidence_id"], "quote": quote}],
                "abstained": False,
            }

        async def aclose(self):
            pass

    probe = EvidenceProbe()
    with TestClient(create_app(settings=_settings(tmp_path), provider=probe)) as client:
        wid, ids = _index(client, tmp_path)
        result = _ask(
            client, wid, ids, "What can workers do if they cannot recall their login secret?"
        )
        assert probe.calls == 1
        assert result["answer_model"] == "mock"
        assert "identity recovery portal" in result["answer"]
        assert {c["filename"] for c in result["citations"]} == {"operations-runbook.txt"}
        assert result["citations"][0]["excerpt"] == quote
