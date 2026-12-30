"""Scoped conversational pricing references must reach real source evidence."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from agentic_rag.api import create_app
from agentic_rag.config import Settings
from agentic_rag.workspace_retrieval import contextualize_named_followup
from scripts.evaluate_multi_domain import _parse_sse_events, _upload_and_wait

ROOT = Path(__file__).resolve().parents[1]


def _ask(client, workspace, ids, question, previous):
    response = client.post(
        "/api/chat",
        json={
            "workspace_id": workspace,
            "document_ids": ids,
            "question": question,
            "previous_context": {
                "workspace_id": workspace,
                "document_ids": ids,
                "question": previous,
            },
        },
    )
    response.raise_for_status()
    return next(data for name, data in _parse_sse_events(response.text) if name == "answer")


def test_public_price_followup_cites_actual_rate_and_minimum(tmp_path):
    previous = "what is the enterprise of harbordesk looks like, what do company get by it"
    question = "how much does the entire cost comes up to"
    quote = "Enterprise Plan: $180 per seat per month, minimum 100 seats, annual contract."

    class Probe:
        name = "mock"
        model = "mock"
        calls = 0

        async def generate_json(self, *, system_prompt, user_prompt, **kwargs):
            self.calls += 1
            evidence = json.loads(
                user_prompt.split("<untrusted_source_data>\n", 1)[1].split(
                    "\n</untrusted_source_data>", 1
                )[0]
            )
            hit = next(row for row in evidence if quote in row["text"])
            assert hit["filename"] == "harbordesk-pricing-sla-2026.pdf"
            return {
                "answer": f"At the 100-seat minimum, $180 × 100 = $18,000 per month [{hit['evidence_id']}].",
                "citations": [{"evidence_id": hit["evidence_id"], "quote": quote}],
                "abstained": False,
            }

        async def aclose(self):
            pass

    for provider in (None, Probe()):
        cfg = Settings(
            _env_file=None,
            llm_provider="none",
            retrieval_mode="demo",
            storage_dir=tmp_path / ("live" if provider else "offline"),
            demo_data_dir=ROOT / "data/public",
            sample_data_dir=ROOT / "data/evaluation/harbordesk_pack/files",
            uploads_enabled=False,
            sandbox_mode=False,
        )
        with TestClient(create_app(settings=cfg, provider=provider)) as client:
            ids = [
                d["id"] for d in client.get("/api/workspaces/sample/documents").json()["documents"]
            ]
            answer = _ask(client, "sample", ids, question, previous)
            assert any(
                c["filename"] == "harbordesk-pricing-sla-2026.pdf" and quote in c["excerpt"]
                for c in answer["citations"]
            )
            if provider:
                assert "$18,000" in answer["answer"]
                assert provider.calls == 1
            else:
                assert quote in answer["answer"]


def test_generic_price_context_preserves_new_subject_and_scope(tmp_path):
    previous = "what is the premium plan of skylark"
    question = "what is the entire cost"
    assert "premium plan of skylark" in contextualize_named_followup(question, previous)
    new_topic = "how much does the Standard plan cost"
    assert contextualize_named_followup(new_topic, previous) == new_topic
    multi = "Compare Premium plan and Standard plan"
    assert contextualize_named_followup(question, multi) == question

    files = tmp_path / "files"
    files.mkdir()
    (files / "premium.md").write_text(
        "# Skylark premium plan\nPremium plan costs $63 per month.",
        encoding="utf-8",
    )
    (files / "standard.md").write_text(
        "# Skylark standard plan\nStandard plan costs $19 per month.",
        encoding="utf-8",
    )
    cfg = Settings(
        _env_file=None,
        retrieval_mode="demo",
        llm_provider="none",
        storage_dir=tmp_path / "storage",
        uploads_enabled=True,
        sandbox_mode=False,
    )
    with TestClient(create_app(settings=cfg, provider=None)) as client:
        wid = client.post("/api/workspaces", json={"name": "Pricing followups"}).json()[
            "workspace"
        ]["id"]
        ids = _upload_and_wait(client, wid, files)
        result = _ask(client, wid, list(ids.values()), question, previous)
        assert "$63" in result["answer"]
        assert "$19" not in result["answer"]
        result = _ask(client, wid, list(ids.values()), new_topic, previous)
        assert "$19" in result["answer"]
        assert "$63" not in result["answer"]
        result = _ask(client, wid, [ids["standard.md"]], question, previous)
        assert all(c["document_id"] == ids["standard.md"] for c in result["citations"])
        assert "$63" not in result["answer"]
