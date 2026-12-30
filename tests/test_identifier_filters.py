"""Identifier filters must preserve exact source text, not numeric/case coercion."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from test_live_table_regression import ScriptedTableProvider, quote_row, result_event
from test_workspace_m2 import _build_env, _ingest_text_doc

from agentic_rag.api import create_app
from agentic_rag.workspace_table_intents import _detect_table_intents


def sample(tmp_path):
    settings, store, _, engine = _build_env(tmp_path)
    doc = _ingest_text_doc(
        store,
        tmp_path,
        workspace_id="test",
        filename="orders.csv",
        file_format="csv",
        content="orderId,SKU,env,quantity,amount\n00123,Ab-7,staging,1,10\n123,ab-7,STAGING,1.00,20\n98765,Other,prod,2,30\n",
    )
    return settings, store, engine, doc


def answer(items):
    item = next(i for i in items if i["evidence_id"].startswith("tbl-"))
    return {
        "answer": f"Found the selected order [{item['evidence_id']}].",
        "citations": [{"evidence_id": item["evidence_id"], "quote": quote_row(item, 2)}],
        "abstained": False,
    }


@pytest.mark.parametrize("column,value", [("orderId", "00123"), ("SKU", "Ab-7")])
def test_api_lookup_does_not_conflate_distinct_identifiers(tmp_path, column, value):
    settings, store, _, doc = sample(tmp_path)
    provider = ScriptedTableProvider(
        [
            {
                "action": "query_table_rows",
                "document_id": doc["id"],
                "filters": [{"column": column, "op": "eq", "value": value}],
            }
        ],
        answer,
    )
    with TestClient(
        create_app(settings=settings, workspace_store=store, provider=provider)
    ) as client:
        result = result_event(client, f"Show row with {column} {value} in orders.csv.", "test")
    assert not result["abstained"]
    evidence = next(i for i in provider.evidence if i["evidence_id"].startswith("tbl-"))
    assert (
        "Matched rows: 1" in evidence["text"]
        and "Row 2:" in evidence["text"]
        and "Row 3:" not in evidence["text"]
    )
    assert not any("Row 3:" in item["text"] for item in provider.evidence)


def test_numeric_planner_identifier_filter_must_be_rejected_then_recovered(tmp_path):
    settings, store, _, doc = sample(tmp_path)
    provider = ScriptedTableProvider(
        [
            {
                "action": "query_table_rows",
                "document_id": doc["id"],
                "filters": [{"column": "orderId", "op": "eq", "value": 123}],
            },
            {"action": "answer"},
        ],
        answer,
    )
    with TestClient(
        create_app(settings=settings, workspace_store=store, provider=provider)
    ) as client:
        result = result_event(client, "Show row with orderId 00123 in orders.csv.", "test")
    assert any(t["name"] == "query_table_rows" and t["status"] == "error" for t in result["tools"])
    assert any(
        t["name"] == "query_table_rows"
        and t["status"] == "ok"
        and t["input"]["filters"][0]["value"] == "00123"
        for t in result["tools"]
    )
    evidence = next(i for i in provider.evidence if i["evidence_id"].startswith("tbl-"))
    assert "Matched rows: 1" in evidence["text"] and "Row 3:" not in evidence["text"]


def test_ordinary_category_and_quantity_filters_preserve_existing_semantics(tmp_path):
    _, store, engine, doc = sample(tmp_path)
    result = engine.query_rows(
        "test",
        doc["id"],
        filters=[
            {"column": "env", "op": "eq", "value": "Staging"},
            {"column": "quantity", "op": "eq", "value": 1},
        ],
    )
    assert result["matched_rows"] == 2
    assert store.get_table_schema("test", doc["id"])["numeric_columns"] == ["quantity", "amount"]
    intents = _detect_table_intents(
        "Show row with SKU Ab-7 in orders.csv.", store.list_tables("test"), store, "test"
    )
    assert any(
        {"column": "SKU", "op": "eq", "value": "Ab-7"} in intent.get("filters", [])
        for intent in intents
    )


def test_group_comparison_and_arithmetic_preserve_identifier_semantics(tmp_path):
    _, _, engine, doc = sample(tmp_path)
    result = engine.compare_groups(
        "test", doc["id"], "diff", "amount", group_column="SKU", group_a="Ab-7", group_b="ab-7"
    )
    assert result["result"] == "-10"
    with pytest.raises(ValueError, match="Identifier"):
        engine.calculate("test", doc["id"], "sum", "orderId")
    with pytest.raises(ValueError, match="Identifier"):
        engine.query_rows(
            "test", doc["id"], filters=[{"column": "orderId", "op": "gte", "value": "123"}]
        )


def test_wrong_case_from_model_is_rejected_not_silently_coerced(tmp_path):
    settings, store, _, doc = sample(tmp_path)
    provider = ScriptedTableProvider(
        [
            {
                "action": "query_table_rows",
                "document_id": doc["id"],
                "filters": [{"column": "SKU", "op": "eq", "value": "ab-7"}],
            }
        ],
        answer,
    )
    with TestClient(
        create_app(settings=settings, workspace_store=store, provider=provider)
    ) as client:
        result = result_event(client, "Show row with SKU Ab-7 in orders.csv.", "test")
    errors = [t for t in result["tools"] if t["status"] == "error"]
    assert errors and errors[0]["input"]["filters"][0]["value"] == "ab-7"
    assert any(
        t["name"] == "query_table_rows"
        and t["status"] == "ok"
        and t["input"]["filters"][0]["value"] == "Ab-7"
        for t in result["tools"]
    )
    assert all("Row 3:" not in item["text"] for item in provider.evidence)


def test_unknown_literal_identifier_abstains_instead_of_fuzzy_substitution(tmp_path):
    settings, store, _, doc = sample(tmp_path)
    drafts = []

    def missing(items):
        item = next(i for i in items if i["evidence_id"].startswith("tbl-"))
        assert "Matched rows: 0" in item["text"]
        assert all("Row 2:" not in i["text"] and "Row 3:" not in i["text"] for i in items)
        drafts.append(1)
        if len(drafts) == 1:
            return {
                "answer": f"A different record was found [{item['evidence_id']}].",
                "citations": [{"evidence_id": item["evidence_id"], "quote": "Matched rows: 0"}],
                "abstained": False,
            }
        return {
            "answer": "No exact identifier matched. Please check the SKU.",
            "citations": [],
            "abstained": True,
        }

    provider = ScriptedTableProvider(
        [
            {
                "action": "query_table_rows",
                "document_id": doc["id"],
                "filters": [{"column": "SKU", "op": "eq", "value": "Ab-7"}],
            }
        ],
        missing,
    )
    with TestClient(
        create_app(settings=settings, workspace_store=store, provider=provider)
    ) as client:
        result = result_event(client, "Show row with SKU AB-7 in orders.csv.", "test")
    assert result["abstained"] and not result["citations"] and len(drafts) == 2
    assert any(
        t["status"] == "empty" and t["input"]["filters"][0]["value"] == "AB-7"
        for t in result["tools"]
    )


def test_exact_identifier_scope_retains_required_other_document(tmp_path):
    settings, store, _, doc = sample(tmp_path)
    warranty = _ingest_text_doc(
        store,
        tmp_path,
        workspace_id="test",
        filename="warranty.md",
        content="# Warranty\n\nThe warranty period for all orders is 45 days.",
    )

    def multi(items):
        order = next(i for i in items if i["evidence_id"].startswith("tbl-"))
        policy = next(i for i in items if i["filename"] == "warranty.md")
        return {
            "answer": f"Found the selected order [{order['evidence_id']}]. The warranty period is 45 days [{policy['evidence_id']}].",
            "citations": [
                {"evidence_id": order["evidence_id"], "quote": quote_row(order, 2)},
                {
                    "evidence_id": policy["evidence_id"],
                    "quote": "The warranty period for all orders is 45 days.",
                },
            ],
            "abstained": False,
        }

    provider = ScriptedTableProvider(
        [
            {
                "action": "query_table_rows",
                "document_id": doc["id"],
                "filters": [{"column": "SKU", "op": "eq", "value": "Ab-7"}],
            }
        ],
        multi,
    )
    with TestClient(
        create_app(settings=settings, workspace_store=store, provider=provider)
    ) as client:
        result = result_event(
            client, "Show row with SKU Ab-7 in orders.csv and what is the warranty period?", "test"
        )
    assert {c["document_id"] for c in result["citations"]} == {doc["id"], warranty["id"]}
    assert all("Row 3:" not in item["text"] for item in provider.evidence)
