"""Reproduce real hosted calculation-planning/citation failures with scripted model calls."""

import json

import pytest
from fastapi.testclient import TestClient
from test_hosted_sandbox import config
from test_workspace_m2 import _build_env, _ingest_text_doc

from agentic_rag.api import create_app
from agentic_rag.table_units import UNIT_AGGREGATION_WARNING

DOC = "harbordesk-q3-cloud-spend"


class ScriptedTableProvider:
    name = "scripted"
    model = "test-model"

    def __init__(self, choices, answer):
        self.choices = iter(choices)
        self.answer = answer
        self.evidence = []
        self.planner_prompts = []

    async def generate_json(self, *, system_prompt, user_prompt, **kwargs):
        if "bounded planner" in system_prompt:
            self.planner_prompts.append(system_prompt)
            return next(self.choices, {"action": "answer"})
        self.evidence = json.loads(
            user_prompt.split("<untrusted_source_data>")[1].split("</untrusted_source_data>")[0]
        )
        return self.answer(self.evidence)


def result_event(client, question, workspace_id="sample"):
    response = client.post("/api/chat", json={"question": question, "workspace_id": workspace_id})
    assert response.status_code == 200
    events = [
        json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
    ]
    assert "event: answer" in response.text, events
    return events[-1]


def quote_row(item, row):
    return next(line for line in item["text"].splitlines() if line.startswith(f"Row {row}:"))


def grouped_answer(items):
    calc = next(
        (
            item
            for item in items
            if item["kind"] == "calculation" and "Result: 5330\n" in item["text"]
        ),
        None,
    )
    if calc is None:
        return {"answer": UNIT_AGGREGATION_WARNING, "citations": [], "abstained": True}
    ident = calc["evidence_id"]
    return {
        "answer": f"us-east totals $8670.50 and eu-west totals $3340.50, a difference of $5330.00 [{ident}].",
        "citations": [{"evidence_id": ident, "quote": quote_row(calc, 2)}],
        "abstained": False,
    }


@pytest.mark.parametrize(
    "choice", ["malformed", "valid_group", "skipped_calculation", "all_row_calls"]
)
def test_live_group_comparison_reconciles_clear_scope(tmp_path, shared_objects, choice):
    row_query = {
        "action": "query_table_rows",
        "document_id": DOC,
        "filters": [{"column": "region", "op": "eq", "value": "us-east"}],
    }
    base = {
        "action": "calculate_from_table",
        "document_id": DOC,
        "operation": "diff",
        "column": "monthly_cost_usd",
    }
    if choice == "malformed":
        plan = [row_query, {**base, "compare_column": "region"}]
    elif choice == "valid_group":
        plan = [{**base, "group_column": "region", "group_a": "us-east", "group_b": "eu-west"}]
    elif choice == "all_row_calls":
        plan = [{**row_query, "limit": limit} for limit in range(1, 5)]
    else:
        plan = [row_query]
    provider = ScriptedTableProvider(plan, grouped_answer)
    with TestClient(
        create_app(settings=config(tmp_path), sandbox_objects=shared_objects, provider=provider)
    ) as client:
        result = result_event(client, "Difference in monthly_cost_usd totals: us-east vs eu-west?")
    assert not result["abstained"], result
    assert "$5330.00" in result["answer"]
    assert "$8670.50" in result["answer"] and "$3340.50" in result["answer"]
    correct = [
        tool
        for tool in result["tools"]
        if tool["name"] == "calculate_from_table" and tool["status"] == "ok"
    ]
    assert len(correct) == 1
    assert correct[0]["input"]["group_column"] == "region"
    assert correct[0]["input"]["group_a"].casefold() == "us-east"
    assert correct[0]["input"]["group_b"].casefold() == "eu-west"
    assert all(UNIT_AGGREGATION_WARNING not in item["text"] for item in provider.evidence)
    assert len(result["tools"]) <= 6


def maximum_answer(items):
    calc = next(item for item in items if item["kind"] == "calculation")
    row = next(item for item in items if item["kind"] == "table")
    ids = calc["evidence_id"], row["evidence_id"]
    return {
        "answer": f"postgres-primary costs $3100.00 [{ids[0]}], [{ids[1]}].",
        "citations": [
            {"evidence_id": ids[0], "quote": quote_row(calc, 4)},
            {"evidence_id": ids[1], "quote": quote_row(row, 4)},
        ],
        "abstained": False,
    }


def test_model_quoted_extreme_calculation_has_winning_row_locator(tmp_path, shared_objects):
    provider = ScriptedTableProvider(
        [
            {
                "action": "calculate_from_table",
                "document_id": DOC,
                "operation": "max",
                "column": "monthly_cost_usd",
            },
            {
                "action": "query_table_rows",
                "document_id": DOC,
                "filters": [{"column": "service", "op": "eq", "value": "postgres-primary"}],
            },
        ],
        maximum_answer,
    )
    with TestClient(
        create_app(settings=config(tmp_path), sandbox_objects=shared_objects, provider=provider)
    ) as client:
        result = result_event(client, "Which service has maximum monthly_cost_usd, and how much?")
    assert not result["abstained"]
    assert "$3100.00" in result["answer"]
    assert len(result["citations"]) >= 1
    assert all(c["row_start"] == c["row_end"] == 4 for c in result["citations"])
    calc = next(item for item in provider.evidence if item["kind"] == "calculation")
    assert "Row 4:" in calc["text"] and "Row 2:" not in calc["text"]


def test_mixed_currency_group_comparison_remains_blocked_with_live_planner(tmp_path):
    settings, store, _, _ = _build_env(tmp_path)
    doc = _ingest_text_doc(
        store,
        tmp_path,
        workspace_id="test",
        filename="receipts.csv",
        file_format="csv",
        content="region,currency,amount\neast,USD,18\nwest,EUR,35\n",
    )
    provider = ScriptedTableProvider(
        [
            {"action": "query_table_rows", "document_id": doc["id"]},
            {
                "action": "calculate_from_table",
                "document_id": doc["id"],
                "operation": "diff",
                "column": "amount",
                "compare_column": "region",
            },
        ],
        lambda items: {"answer": UNIT_AGGREGATION_WARNING, "citations": [], "abstained": True},
    )
    with TestClient(
        create_app(settings=settings, workspace_store=store, provider=provider)
    ) as client:
        result = result_event(
            client, "Difference in amount totals: east vs west in receipts.csv?", "test"
        )
    assert result["abstained"] and result["answer"] == UNIT_AGGREGATION_WARNING
    assert not result["citations"]
    assert all("Row " not in item["text"] for item in provider.evidence)
    assert any(
        t["name"] == "calculate_from_table"
        and t["status"] == "empty"
        and t["input"].get("group_column") == "region"
        for t in result["tools"]
    )


def staging_sum_answer(items):
    calc = next(item for item in items if item["kind"] == "calculation")
    table = next(item for item in items if item["kind"] == "table" and "Row 5:" in item["text"])
    ids = calc["evidence_id"], table["evidence_id"]
    return {
        "answer": f"The staging sum is 420 + 310 + 199 = 929 [{ids[0]}], including the row for worker-queue [{ids[1]}].",
        "citations": [
            {
                "evidence_id": ids[0],
                "quote": next(
                    line for line in calc["text"].splitlines() if line.startswith("Formula:")
                ),
            },
            {"evidence_id": ids[1], "quote": quote_row(table, 5)},
        ],
        "abstained": False,
    }


def test_live_filtered_aggregate_uses_exact_category_and_precise_quoted_row(
    tmp_path, shared_objects
):
    provider = ScriptedTableProvider(
        [
            {
                "action": "calculate_from_table",
                "document_id": DOC,
                "operation": "sum",
                "column": "monthly_cost_usd",
                "filters": [{"column": "env", "op": "contains", "value": "STAGING"}],
            }
        ],
        staging_sum_answer,
    )
    with TestClient(
        create_app(settings=config(tmp_path), sandbox_objects=shared_objects, provider=provider)
    ) as client:
        result = result_event(
            client,
            "What is the sum of monthly_cost_usd for all staging rows, including uppercase STAGING?",
        )
    assert not result["abstained"] and "929" in result["answer"]
    calc = next(t for t in result["tools"] if t["name"] == "calculate_from_table")
    assert calc["input"]["filters"] == [{"column": "env", "op": "eq", "value": "staging"}]
    assert (
        "Row 5" in result["answer"] and "Row 9" in result["answer"] and "Row 12" in result["answer"]
    )
    citation = next(c for c in result["citations"] if c["kind"] == "table")
    assert citation["row_start"] == citation["row_end"] == 5
    assert citation["location"] == "Row 5" and citation["url"].endswith("?row=5")


def test_explicit_substring_filter_is_not_narrowed_to_exact_category(tmp_path):
    settings, store, _, _ = _build_env(tmp_path)
    doc = _ingest_text_doc(
        store,
        tmp_path,
        workspace_id="test",
        filename="expenses.csv",
        file_format="csv",
        content="env,amount\nstaging,3\npre-staging,4\n",
    )

    def answer(items):
        calc = next(i for i in items if i["kind"] == "calculation")
        return {
            "answer": f"The sum is 7 [{calc['evidence_id']}].",
            "citations": [{"evidence_id": calc["evidence_id"], "quote": quote_row(calc, 2)}],
            "abstained": False,
        }

    provider = ScriptedTableProvider(
        [
            {
                "action": "calculate_from_table",
                "document_id": doc["id"],
                "operation": "sum",
                "column": "amount",
                "filters": [{"column": "env", "op": "contains", "value": "staging"}],
            }
        ],
        answer,
    )
    with TestClient(
        create_app(settings=settings, workspace_store=store, provider=provider)
    ) as client:
        result = result_event(
            client, "Sum amount for rows whose env contains staging in expenses.csv?", "test"
        )
    assert "3 + 4 = 7" in result["answer"]
    assert (
        next(t for t in result["tools"] if t["name"] == "calculate_from_table")["input"]["filters"][
            0
        ]["op"]
        == "contains"
    )


def test_explicit_extremum_survives_model_only_querying_rows(tmp_path, shared_objects):
    def answer(items):
        calc = next((i for i in items if i["kind"] == "calculation"), None)
        item = calc or next(i for i in items if i["kind"] == "table")
        return {
            "answer": f"postgres-primary costs $3100.00 [{item['evidence_id']}].",
            "citations": [{"evidence_id": item["evidence_id"], "quote": quote_row(item, 4)}],
            "abstained": False,
        }

    provider = ScriptedTableProvider(
        [
            {"action": "query_table_rows", "document_id": DOC},
            {
                "action": "query_table_rows",
                "document_id": DOC,
                "filters": [{"column": "region", "op": "eq", "value": "us-east"}],
            },
        ],
        answer,
    )
    with TestClient(
        create_app(settings=config(tmp_path), sandbox_objects=shared_objects, provider=provider)
    ) as c:
        result = result_event(
            c, "Which service has the largest monthly cost and how much does it cost?"
        )
    assert any(
        t["name"] == "calculate_from_table"
        and t["status"] == "ok"
        and t["input"]["operation"] == "max"
        and t["input"]["column"] == "monthly_cost_usd"
        for t in result["tools"]
    )
    assert len(result["tools"]) <= 6
    assert all(c["row_start"] == c["row_end"] == 4 for c in result["citations"])
    assert "$3100.00" in result["answer"]


def test_explicit_row_projection_reconciles_planner_filter_and_displays_checked_fields(
    tmp_path, shared_objects
):
    def answer(items):
        row = next(i for i in items if i["evidence_id"].startswith("tbl-"))
        return {
            "answer": f"postgres-primary is in US-EAST, costs $3100.00 and has a node count of 2 [{row['evidence_id']}].",
            "citations": [{"evidence_id": row["evidence_id"], "quote": quote_row(row, 4)}],
            "abstained": False,
        }

    provider = ScriptedTableProvider(
        [
            {
                "action": "query_table_rows",
                "document_id": DOC,
                "filters": [{"column": "service", "op": "contains", "value": "postgres-primary"}],
            }
        ],
        answer,
    )
    with TestClient(
        create_app(settings=config(tmp_path), sandbox_objects=shared_objects, provider=provider)
    ) as c:
        result = result_event(
            c,
            "Show the postgres-primary row with service, region, monthly_cost_usd and node count.",
        )
    assert any(
        t["name"] == "query_table_rows"
        and t["input"]["filters"]
        == [{"column": "service", "op": "eq", "value": "postgres-primary"}]
        for t in result["tools"]
    )
    assert "| 2 |" in result["answer"] and "US-EAST" in result["answer"]
    assert all(c["row_start"] == c["row_end"] == 4 for c in result["citations"])


def test_contextual_search_reserves_total_authoritative_tool_budget(tmp_path, shared_objects):
    def answer(items):
        calc = next(i for i in items if i["kind"] == "calculation")
        return {
            "answer": f"postgres-primary costs $3100.00 [{calc['evidence_id']}].",
            "citations": [{"evidence_id": calc["evidence_id"], "quote": quote_row(calc, 4)}],
            "abstained": False,
        }

    provider = ScriptedTableProvider(
        [{"action": "query_table_rows", "document_id": DOC, "limit": n} for n in range(1, 5)],
        answer,
    )
    with TestClient(
        create_app(settings=config(tmp_path), sandbox_objects=shared_objects, provider=provider)
    ) as client:
        response = client.post(
            "/api/chat",
            json={
                "workspace_id": "sample",
                "document_ids": [DOC],
                "question": "Which service has the largest monthly cost and how much does it cost?",
                "previous_context": {
                    "workspace_id": "sample",
                    "document_ids": [DOC],
                    "question": "What regions are listed?",
                },
            },
        )
    assert "event: answer" in response.text
    result = [
        json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
    ][-1]
    assert sum(t["name"] == "search_documents" for t in result["tools"]) == 2
    assert len(result["tools"]) <= 6
    assert any(t["name"] == "calculate_from_table" and t["status"] == "ok" for t in result["tools"])


def test_multirow_projection_citation_covers_all_verified_display_rows(tmp_path, shared_objects):
    def answer(items):
        item = next(i for i in items if i["evidence_id"].startswith("tbl-"))
        return {
            "answer": f"The us-east rows include compute-api [{item['evidence_id']}].",
            "citations": [{"evidence_id": item["evidence_id"], "quote": quote_row(item, 2)}],
            "abstained": False,
        }

    provider = ScriptedTableProvider(
        [
            {
                "action": "query_table_rows",
                "document_id": DOC,
                "filters": [{"column": "region", "op": "eq", "value": "us-east"}],
            }
        ],
        answer,
    )
    with TestClient(
        create_app(settings=config(tmp_path), sandbox_objects=shared_objects, provider=provider)
    ) as c:
        result = result_event(
            c, "Show the us-east rows with service, region, monthly_cost_usd and node count."
        )
    assert "Matched rows" in result["answer"]
    assert any(c["row_start"] == 2 and c["row_end"] == 2 for c in result["citations"])
    assert any(c["row_start"] == 2 and c["row_end"] > 2 for c in result["citations"])
