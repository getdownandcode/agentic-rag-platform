"""Regression tests for record-count grounding and unit-safe table math."""

from __future__ import annotations

import asyncio

from test_workspace_m2 import FakeLLMProvider, _build_env, _ingest_text_doc

from agentic_rag.table_units import UNIT_AGGREGATION_WARNING
from agentic_rag.workspace_agent import WorkspaceAgent
from agentic_rag.workspace_table_intents import _detect_table_intents


def seed_table(store, tmp_path, filename, csv):
    return _ingest_text_doc(
        store, tmp_path, workspace_id="test", filename=filename, content=csv, file_format="csv"
    )


def test_mixed_currency_blocks_overall_but_per_currency_totals_and_record_count_work(tmp_path):
    _, store, _, engine = _build_env(tmp_path)
    doc = seed_table(
        store,
        tmp_path,
        "receipts.csv",
        "receipt,currency,amount,quantity\na,USD,18,2\nb,EUR,20,3\nc,US dollars,45,4\nd,EUR,35,1\n",
    )
    for op in ("sum", "avg", "min", "max"):
        blocked = engine.calculate("test", doc["id"], op, "amount")
        assert blocked["result"] is None
        assert blocked["blocked_reason"] == "incompatible_units"
        assert UNIT_AGGREGATION_WARNING in blocked["warnings"]
    usd = engine.calculate(
        "test",
        doc["id"],
        "sum",
        "amount",
        filters=[{"column": "currency", "op": "eq", "value": "USD"}],
    )
    assert usd["result"] == "18"
    grouped = engine.calculate("test", doc["id"], "sum", "amount", group_by="currency")
    assert grouped["result"] is None
    assert {g["group"]: g["result"] for g in grouped["groups"]} == {
        "USD": "18",
        "US dollars": "45",
        "EUR": "55",
    }
    assert engine.calculate("test", doc["id"], "sum", "quantity")["result"] == "10"
    assert engine.calculate("test", doc["id"], "count", "*")["result"] == "4"


def test_compatible_currency_aliases_and_scope_are_not_blocked(tmp_path):
    _, store, _, engine = _build_env(tmp_path)
    doc = seed_table(
        store,
        tmp_path,
        "usd-only.csv",
        "receipt,currency,amount_usd\na,USD,18\nb,US dollars,45\nc,,7\n",
    )
    assert engine.calculate("test", doc["id"], "sum", "amount_usd")["result"] == "70"


def test_compared_currency_groups_and_explicit_columns_cannot_be_subtracted(tmp_path):
    _, store, _, engine = _build_env(tmp_path)
    doc = seed_table(
        store,
        tmp_path,
        "amounts.csv",
        "region,currency,amount,amount_usd,amount_eur\nA,USD,18,18,20\nB,EUR,20,30,20\n",
    )
    for op in ("diff", "ratio", "pct_change"):
        comp = engine.compare_groups(
            "test", doc["id"], op, "amount", group_column="region", group_a="A", group_b="B"
        )
        assert comp["result"] is None and comp["blocked_reason"] == "incompatible_units"
        cols = engine.calculate("test", doc["id"], op, "amount_usd", compare_column="amount_eur")
        assert cols["result"] is None and cols["blocked_reason"] == "incompatible_units"


def test_unit_metadata_scales_and_cell_notation_cannot_be_combined(tmp_path):
    _, store, _, engine = _build_env(tmp_path)
    cases = [
        ("measurement.csv", "label,unit,amount\nA,kg,2\nB,liters,3\n", "amount"),
        (
            "scales.csv",
            "label,currency,unit,revenue\nA,USD,USD millions,2\nB,USD,USD thousands,3\n",
            "revenue",
        ),
        ("notation.csv", "label,amount\nA,$2\nB,3%\n", "amount"),
        ("missing.csv", "label,unit,value\nA,kg,2\nB,,3\n", "value"),
    ]
    for name, content, col in cases:
        doc = seed_table(store, tmp_path, name, content)
        refusal = engine.calculate("test", doc["id"], "sum", col)
        assert refusal["result"] is None, name
        assert refusal["blocked_reason"] == "incompatible_units", name


def test_count_intent_distinguishes_scalar_quantity_from_counting_rows(tmp_path):
    settings, store, searcher, engine = _build_env(tmp_path)
    doc = seed_table(
        store,
        tmp_path,
        "studio-inventory.csv",
        "item,category,quantity\nInk,Photography,5\nLens,Photography,2\n",
    )
    _ingest_text_doc(
        store,
        tmp_path,
        workspace_id="test",
        filename="Studio access.md",
        content="# Premium pass\nPremium includes four free photography credits and costs $36 per month.",
    )
    tables = store.list_tables("test")
    q = "How many free photography credits are included in Premium and what is its fee?"
    assert _detect_table_intents(q, tables, store, "test") == []
    event = asyncio.run(
        WorkspaceAgent(settings, store, searcher, engine, provider=None).run(q, workspace_id="test")
    )
    assert "four free photography credits" in event.answer and "$36 per month" in event.answer
    assert not any(t.name == "calculate_from_table" for t in event.tools)
    row_intents = _detect_table_intents(
        "How many rows are in studio-inventory.csv?", tables, store, "test"
    )
    assert row_intents[0]["operation"] == "count" and row_intents[0]["column"] == "*"
    total = _detect_table_intents(
        "What is the total number of quantity across all rows in studio-inventory.csv?",
        tables,
        store,
        "test",
    )
    assert [intent.get("operation") for intent in total] == ["sum"]
    assert engine.calculate("test", doc["id"], "sum", "quantity")["result"] == "7"


def test_live_validation_rejects_unsupported_combined_amount_then_accepts_refusal(tmp_path):
    settings, store, searcher, engine = _build_env(tmp_path)
    doc = seed_table(
        store, tmp_path, "receipts.csv", "receipt,currency,amount\na,USD,63\nb,EUR,55\n"
    )
    blocked = engine.calculate("test", doc["id"], "sum", "amount")
    provider = FakeLLMProvider(
        [
            {"answer": "The total is 118.", "citations": [], "abstained": True},
            {"answer": UNIT_AGGREGATION_WARNING, "citations": [], "abstained": True},
        ]
    )
    agent = WorkspaceAgent(settings, store, searcher, engine, provider=provider)
    event = asyncio.run(
        agent._synthesize_with_llm(
            question="Total amount across both currencies?",
            workspace_id="test",
            hits=[],
            calcs=[blocked],
            row_queries=[],
            traces=[],
        )
    )
    assert event.answer == UNIT_AGGREGATION_WARNING and event.abstained is True
    assert event.answer_provider == "fake"
    assert not event.citations and len(provider.calls) == 2


def test_live_planner_cannot_bypass_unit_guard_by_requesting_raw_rows(tmp_path):
    settings, store, searcher, engine = _build_env(tmp_path)
    doc = seed_table(
        store, tmp_path, "receipts.csv", "receipt,currency,amount\na,USD,63\nb,EUR,55\n"
    )
    provider = FakeLLMProvider(
        [
            {"action": "query_table_rows", "document_id": doc["id"], "limit": 25},
            {"action": "answer"},
            {"answer": "The combined total is 118.", "citations": [], "abstained": True},
            {"answer": UNIT_AGGREGATION_WARNING, "citations": [], "abstained": True},
        ]
    )
    agent = WorkspaceAgent(settings, store, searcher, engine, provider=provider)
    event = asyncio.run(
        agent.run("What is the total amount across all USD and EUR receipts?", workspace_id="test")
    )
    assert event.abstained and event.answer == UNIT_AGGREGATION_WARNING
    assert all(
        "63" not in call["user_prompt"] and "55" not in call["user_prompt"]
        for call in provider.calls
        if "exact safe explanation" in call["system_prompt"]
    )
    assert any(t.name == "calculate_from_table" and t.status == "empty" for t in event.tools)


def test_explicit_grouped_currency_request_reports_separate_totals_not_mixed_total(tmp_path):
    settings, store, searcher, engine = _build_env(tmp_path)
    seed_table(store, tmp_path, "receipts.csv", "receipt,currency,amount\na,USD,63\nb,EUR,55\n")
    question = "What is the total amount grouped by currency in receipts.csv?"
    intents = _detect_table_intents(question, store.list_tables("test"), store, "test")
    assert intents[0]["group_by"] == "currency"
    event = asyncio.run(
        WorkspaceAgent(settings, store, searcher, engine, provider=None).run(
            question, workspace_id="test"
        )
    )
    assert (
        "USD" in event.answer
        and "EUR" in event.answer
        and "63" in event.answer
        and "55" in event.answer
    )
    assert "118" not in event.answer


def test_unit_specific_price_and_unicode_measurements_are_not_conflated(tmp_path):
    _, store, _, engine = _build_env(tmp_path)
    measures = seed_table(store, tmp_path, "measurements.csv", "unit,value\nμg,2\ng,3\n")
    assert engine.calculate("test", measures["id"], "sum", "value")["result"] is None
    prices = seed_table(
        store, tmp_path, "prices.csv", "unit,price_usd,line_total_usd\nkg,2,4\nliters,3,9\n"
    )
    assert engine.calculate("test", prices["id"], "avg", "price_usd")["result"] is None
    assert engine.calculate("test", prices["id"], "sum", "line_total_usd")["result"] == "13"


def test_currency_symbols_in_headers_are_authoritative_units(tmp_path):
    _, store, _, engine = _build_env(tmp_path)
    doc = seed_table(
        store,
        tmp_path,
        "symbol-columns.csv",
        "label,Amount ($),Amount (€)\nA,25,20\nB,4,6\n",
    )
    for op in ("diff", "ratio", "pct_change"):
        result = engine.calculate("test", doc["id"], op, "Amount ($)", compare_column="Amount (€)")
        assert result["result"] is None and result["blocked_reason"] == "incompatible_units"
    assert engine.calculate("test", doc["id"], "sum", "Amount (€)")["result"] == "26"
    wrong = seed_table(
        store,
        tmp_path,
        "contradictory-symbol.csv",
        "label,Currency,Amount (€)\nA,USD,25\n",
    )
    result = engine.calculate("test", wrong["id"], "sum", "Amount (€)")
    assert result["result"] is None and result["blocked_reason"] == "incompatible_units"
    valid = seed_table(
        store,
        tmp_path,
        "consistent-symbol.csv",
        "label,Currency,Amount USD ($)\nA,USD,25\nB,US dollars,6\n",
    )
    assert engine.calculate("test", valid["id"], "sum", "Amount USD ($)")["result"] == "31"
    contradictory = seed_table(
        store,
        tmp_path,
        "ambiguous-header.csv",
        "label,Amount USD (€)\nA,25\n",
    )
    assert (
        engine.calculate("test", contradictory["id"], "sum", "Amount USD (€)")["blocked_reason"]
        == "incompatible_units"
    )
