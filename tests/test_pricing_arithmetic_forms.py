"""Verify realistic model arithmetic at the actual workspace chat API boundary."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agentic_rag.api import create_app
from agentic_rag.config import Settings
from agentic_rag.numeric_grounding import has_unsupported_currency_claim
from scripts.evaluate_multi_domain import _parse_sse_events

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = "what is the enterprise of harbordesk looks like, what do company get by it"
QUESTION = "how much does the entire cost comes up to"
QUOTE = "Enterprise Plan: $180 per seat per month, minimum 100 seats, annual contract."

# Realistic ways model providers might express the same rate and annual term.
VALID = (
    "Monthly minimum: $180 × 100 seats = $18,000 per month.",
    "Minimum annual total: $180 × 100 seats × 12 months = $216,000.",
    "At 100 seats, the minimum is $18,000 per month ($180 x 100 seats).",
    "Minimum monthly base cost: 100 seats × $180/seat/month = $18,000/month.",
    "100 seats at $180 per seat per month equals $18,000/month.",
    "100 seats × 180 = $18,000/month.",
    "Monthly minimum: $180 × 100 = $18,000. Annual minimum: $18,000 × 12 months = $216,000.",
)
INVALID = (
    "$181 × 100 seats = $18,100/month.",  # unquoted rate
    "$180 × 100 seats = $18,001/month.",  # wrong result
    "$180 × 100 seats = €18,000/month.",  # wrong currency
    "$180 × 100 months = $18,000/month.",  # wrong quantity unit
    "180 × 100 months = $18,000/month.",  # implied monetary operand must not bypass proof
    "$180 × 100 seats = $18,000/year.",  # wrong result period
    "$180 × 100 seats × 13 months = $234,000.",
    "$180 × 12 months = $2,160/year.",  # drops remaining seat denominator
    "Annual minimum: $180 × 100 seats = $18,000.",
    "$18,001 per month ($180 × 100 seats).",
    "100 seats at €180 per seat per month equals $18,000/month.",
)


@pytest.mark.parametrize("answer", VALID)
def test_realistic_price_form_is_verified(answer):
    assert not has_unsupported_currency_claim(answer, [QUOTE], QUESTION)


@pytest.mark.parametrize("answer", INVALID)
def test_bad_price_formula_is_not_verified(answer):
    assert has_unsupported_currency_claim(answer, [QUOTE], QUESTION)


def test_annual_projection_is_not_a_global_magic_multiplier():
    monthly = "Premium rate: $80/user/month, minimum 25 users."
    annual = "The separate storage backup is an annual contract."
    formula = "$80 × 25 users × 12 months = $24,000/year."
    assert has_unsupported_currency_claim(formula, [monthly, annual], "Total price?")
    assert not has_unsupported_currency_claim(formula, [monthly], "Annual total price?")
    assert not has_unsupported_currency_claim(
        formula, ["Premium rate: $80/user/month, 25 users, billed annually."], "Total price?"
    )
    assert has_unsupported_currency_claim(
        "$80 × 12 users = $960/month.",
        ["Premium rate: $80/user/month, 25 users, billed annually."],
        "Total price?",
    )
    assert has_unsupported_currency_claim(
        "$80 × 25 hours = $2,000/month.",
        [monthly, "Other service charge covers 25 hours."],
        "Total price?",
    )
    # A different plan's count is not a quantity for this rate, even if the
    # unit and the number look plausible.
    bare_rate = "Premium rate: $80/user/month."
    other_plan = "Standard rate applies to 25 users."
    assert has_unsupported_currency_claim(
        "$80 × 25 users = $2,000/month.",
        [bare_rate, other_plan],
        "Premium total price?",
    )
    assert has_unsupported_currency_claim(
        "$80 × 25 users = $2,000/month.",
        [f"{bare_rate} {other_plan}"],
        "Premium total price?",
    )
    assert not has_unsupported_currency_claim(
        "$80 × 25 users = $2,000/month.", [bare_rate], "Premium for 25 users?"
    )
    assert has_unsupported_currency_claim(
        "80 × 25 users = $2,000/month.", [bare_rate, other_plan], "Premium total?"
    )
    # Competing conversational quantities are ambiguous without source support.
    assert has_unsupported_currency_claim(
        "$80 × 25 users = $2,000/month.",
        [bare_rate],
        "Compare Premium for 30 users and Standard for 25 users",
    )
    # A non-monetary x in otherwise grounded prose is not a price equation.
    assert not has_unsupported_currency_claim(
        "The 2 x 3 layout has a $80/user/month rate.", [bare_rate], "Premium rate?"
    )
    assert has_unsupported_currency_claim(
        "$80 × 30 users = $2,400/month.", [monthly], "Total price?"
    )
    assert not has_unsupported_currency_claim(
        "$80 × 30 users = $2,400/month.", [monthly], "What is the price for 30 users?"
    )


def test_implicit_rate_and_scalar_ambiguity_and_raw_rate_units():
    same_number = "Premium costs $80/user/month, minimum 80 users."
    assert has_unsupported_currency_claim(
        "80 × 80 = $6,400/month.", [same_number], "Minimum monthly total?"
    )
    assert not has_unsupported_currency_claim(
        "$80 × 80 users = $6,400/month.", [same_number], "Minimum monthly total?"
    )
    assert has_unsupported_currency_claim(
        "Enterprise costs $180 per seat per year.", [QUOTE], QUESTION
    )
    assert has_unsupported_currency_claim("Enterprise costs $180/month.", [QUOTE], QUESTION)
    assert not has_unsupported_currency_claim(
        "Enterprise costs $180 per seat per month.", [QUOTE], QUESTION
    )

    # "Each" can retain the per-seat denominator only if it is locally bound
    # to the actual quoted count and unit, rather than an unrelated noun.
    assert not has_unsupported_currency_claim(
        "The minimum is 100 seats at $180/month each.", [QUOTE], QUESTION
    )
    assert not has_unsupported_currency_claim("$180/month each for 100 seats.", [QUOTE], QUESTION)
    for unsupported in (
        "$180/month each.",
        "100 months at $180/month each.",
        "99 seats at $180/month each.",
        "100 seats at $180/month.",
        "100 seats are available. The entire price is $180/month each.",
        "100 seats at $180/month each. The entire total is $180/month.",
    ):
        assert has_unsupported_currency_claim(unsupported, [QUOTE], QUESTION)


@pytest.mark.parametrize(
    "answer,accepted", [(a, True) for a in VALID] + [("$180 × 100 months = $18,000/month.", False)]
)
def test_exact_followup_provider_drafts_are_checked_through_chat(tmp_path, answer, accepted):
    class Provider:
        name = "mock"
        model = "mock"
        calls = 0

        async def generate_json(self, *, user_prompt, **kwargs):
            self.calls += 1
            evidence = json.loads(
                user_prompt.split("<untrusted_source_data>\n", 1)[1].split(
                    "\n</untrusted_source_data>", 1
                )[0]
            )
            item = next(row for row in evidence if QUOTE in row["text"])
            assert item["filename"] == "harbordesk-pricing-sla-2026.pdf"
            return {
                "answer": f"{answer} [{item['evidence_id']}]",
                "citations": [{"evidence_id": item["evidence_id"], "quote": QUOTE}],
                "abstained": False,
            }

        async def aclose(self):
            pass

    provider = Provider()
    settings = Settings(
        _env_file=None,
        llm_provider="none",
        retrieval_mode="demo",
        storage_dir=tmp_path,
        demo_data_dir=ROOT / "data/public",
        sample_data_dir=ROOT / "data/evaluation/harbordesk_pack/files",
        uploads_enabled=False,
        sandbox_mode=False,
        allow_extractive_fallback=False,
    )
    with TestClient(create_app(settings=settings, provider=provider)) as client:
        ids = [
            doc["id"] for doc in client.get("/api/workspaces/sample/documents").json()["documents"]
        ]
        response = client.post(
            "/api/chat",
            json={
                "workspace_id": "sample",
                "document_ids": ids,
                "question": QUESTION,
                "previous_context": {
                    "workspace_id": "sample",
                    "document_ids": ids,
                    "question": PREVIOUS,
                },
            },
        )
        response.raise_for_status()
        events = _parse_sse_events(response.text)
    if accepted:
        result = next(value for name, value in events if name == "answer")
        assert answer in result["answer"]
        assert result["citations"][0]["excerpt"] == QUOTE
        assert result["answer_model"] == "mock"
        assert provider.calls == 1
    else:
        assert not any(name == "answer" for name, _ in events)
        assert any(name == "error" for name, _ in events)
