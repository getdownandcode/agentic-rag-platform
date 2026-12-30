"""Named document overviews must read the source, not search for its filename."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agentic_rag.api import create_app
from agentic_rag.config import Settings
from agentic_rag.parsers import FORMAT_MEDIA_TYPES, parse_document
from agentic_rag.providers import FallbackProvider
from agentic_rag.samples import build_harbordesk_sample_store
from agentic_rag.table_tools import WorkspaceTableEngine
from agentic_rag.workspace_agent import (
    WorkspaceAgent,
    WorkspaceInputError,
    _named_overview_document,
    _scoped_overview_scope,
)
from agentic_rag.workspace_retrieval import WorkspaceSearcher
from agentic_rag.workspace_store import WorkspaceStore


class OverviewProvider:
    """Fake synthesis asserts that the real scoped tool read supplied evidence."""

    name = "test"
    model = "test"

    def __init__(self, filename, expected_text):
        self.filename = filename
        self.expected_text = expected_text
        self.calls = 0

    async def generate_json(self, *, system_prompt, user_prompt, **kwargs):
        assert "grounded document analyst" in system_prompt
        if self.filename.endswith(".csv"):
            assert "do not reproduce the full table" in system_prompt
            assert "do not present preview-only arithmetic as full-table totals" in system_prompt
            assert kwargs["max_tokens"] == 1536
        else:
            assert kwargs["max_tokens"] == 1024
        self.calls += 1
        evidence = json.loads(
            user_prompt.split("<untrusted_source_data>\n", 1)[1].split(
                "\n</untrusted_source_data>", 1
            )[0]
        )
        assert {item["filename"] for item in evidence} == {self.filename}
        text = "\n".join(item["text"] for item in evidence)
        for expected in self.expected_text:
            assert expected in text
        item = next(item for item in evidence if self.expected_text[-1] in item["text"])
        return {
            "answer": f"The document contains {self.expected_text[-1]} [{item['evidence_id']}].",
            "citations": [{"evidence_id": item["evidence_id"], "quote": self.expected_text[-1]}],
            "abstained": False,
        }


def _agent(store, provider=None):
    return WorkspaceAgent(
        Settings(_env_file=None, llm_provider="none"),
        store,
        WorkspaceSearcher(store),
        WorkspaceTableEngine(store),
        provider=provider,
    )


def _add(store, tmp_path, filename, file_format, content, workspace="demo"):
    file = tmp_path / filename
    file.write_text(content, encoding="utf-8")
    store.ensure_workspace(workspace, workspace)
    doc = store.create_document(
        workspace_id=workspace,
        filename=filename,
        file_format=file_format,
        media_type=FORMAT_MEDIA_TYPES[file_format],
        sha256=filename,
        size_bytes=len(content),
        storage_path=str(file),
    )
    parsed = parse_document(
        file,
        workspace_id=workspace,
        document_id=doc["id"],
        filename=filename,
        file_format=file_format,
    )
    store.replace_document_content(workspace, doc["id"], parsed.chunks, parsed.table)
    return doc["id"]


def test_harbordesk_cloud_spend_overview_exact_user_question():
    store = build_harbordesk_sample_store(
        Path(__file__).resolve().parents[1] / "data/evaluation/harbordesk_pack/files"
    )
    q = "could you tell what is there in harbordesk cloud spend ?? i want to know in detail"
    try:
        offline = asyncio.run(_agent(store).run(q, workspace_id="sample"))
        assert "12" in offline.answer and "monthly_cost_usd" in offline.answer
        provider = OverviewProvider(
            "harbordesk-q3-cloud-spend.csv",
            [
                "Columns: service, env, region, monthly_cost_usd, nodes, notes",
                "Total rows: 12",
                "Returned rows: 12",
                "postgres-primary",
                "backup-vault",
            ],
        )
        live = asyncio.run(_agent(store, provider).run(q, workspace_id="sample"))
        for result in (offline, live):
            assert len(result.citations) == 1
            citation = result.citations[0]
            assert (citation.filename, citation.row_start, citation.row_end) == (
                "harbordesk-q3-cloud-spend.csv",
                2,
                14,
            )
            assert "query_table_rows" in [t.name for t in result.tools]
        assert provider.calls == 1 and live.answer_model == "test"
    finally:
        store.close()


def test_unrelated_csv_and_prose_overviews_respect_scope(tmp_path):
    store = WorkspaceStore(tmp_path / "overview.db")
    doc_id = _add(
        store, tmp_path, "clinic-q2-stock-2026.csv", "csv", "item,quantity\nBandages,10\nGauze,25\n"
    )
    runbook_id = _add(
        store,
        tmp_path,
        "engineering-v2-runbook.md",
        "md",
        "# Recovery\n\nValidate backup checksum before restoring service.",
    )
    _add(
        store,
        tmp_path,
        "private.md",
        "md",
        "# Private\n\nPrivate unrelated data.",
        workspace="other",
    )
    csv_provider = OverviewProvider(
        "clinic-q2-stock-2026.csv",
        [
            "Columns: item, quantity",
            "Total rows: 2",
            "Gauze",
        ],
    )
    csv_event = asyncio.run(
        _agent(store, csv_provider).run(
            "What is there in clinic stock?", workspace_id="demo", document_ids=[doc_id]
        )
    )
    assert csv_provider.calls == 1 and csv_event.citations[0].document_id == doc_id
    prose_provider = OverviewProvider("engineering-v2-runbook.md", ["Validate backup checksum"])
    prose_event = asyncio.run(
        _agent(store, prose_provider).run(
            "Give me an overview of engineering runbook",
            workspace_id="demo",
            document_ids=[runbook_id],
        )
    )
    assert prose_provider.calls == 1 and prose_event.citations[0].document_id == runbook_id
    assert prose_event.retrieved_sources[0].retrieval_method == "document_read"
    assert not _named_overview_document(
        "Overview of clinic stock",
        [{"filename": "clinic-q2-stock-2026.csv"}, {"filename": "clinic-q3-stock-2026.csv"}],
    )
    # A valid title must not override explicitly selected document scope.
    excluded = asyncio.run(
        _agent(store).run(
            "Overview of clinic stock", workspace_id="demo", document_ids=[runbook_id]
        )
    )
    assert all(c.document_id == runbook_id for c in excluded.citations)


def test_overview_does_not_imply_complete_table_when_preview_truncated(tmp_path):
    store = WorkspaceStore(tmp_path / "large.db")
    filename = "regional-q3-stock.csv"
    doc_id = _add(
        store,
        tmp_path,
        filename,
        "csv",
        "item,quantity\n" + "".join(f"Item{i},{i}\n" for i in range(1, 31)),
    )
    provider = OverviewProvider(
        filename, ["Total rows: 30", "Matched rows: 30", "Returned rows: 25", "item=Item25"]
    )
    result = asyncio.run(
        _agent(store, provider).run(
            "Overview of regional stock", workspace_id="demo", document_ids=[doc_id]
        )
    )
    assert provider.calls == 1 and result.citations[0].row_end == 26


def test_reordered_runbook_overview_and_misspelled_followup():
    store = build_harbordesk_sample_store(
        Path(__file__).resolve().parents[1] / "data/evaluation/harbordesk_pack/files"
    )
    q = "what are the incident runbook tell abot harbordesk"
    try:
        offline = asyncio.run(_agent(store).run(q, workspace_id="sample"))
        assert "72 hours" in offline.answer and "20 minutes" in offline.answer
        provider = OverviewProvider(
            "harbordesk-incident-runbook.txt",
            [
                "20 minutes",
                "72 hours of resolution",
            ],
        )
        result = asyncio.run(_agent(store, provider).run(q, workspace_id="sample"))
        assert provider.calls == 1
        assert "72 hours" in result.answer
        assert result.citations[0].filename == "harbordesk-incident-runbook.txt"
        followup = "psotmoreten time"
        provider = OverviewProvider("harbordesk-incident-runbook.txt", ["72 hours of resolution"])
        result = asyncio.run(
            _agent(store, provider).run(followup, workspace_id="sample", previous_question=q)
        )
        assert provider.calls == 1 and "72 hours" in result.answer
        assert "Postmortem Timeline" in result.citations[0].title
    finally:
        store.close()


TRAVEL_POLICY = """# Travel Policy

## Lodging Allowance
The hotel reimbursement limit is USD 180 per night for domestic business travel.
International lodging is reimbursed up to USD 250 per night with prior approval.

## Meals
Meal reimbursement is capped at USD 75 per day. Alcohol is not reimbursable.

## Airfare
Economy class airfare must be booked at least 14 days in advance.
"""

INCIDENT_RUNBOOK = """Incident Runbook

Page responders within 20 minutes of a Severity 1 alert.
Publish the postmortem within 72 hours of incident resolution.
"""

STOCK_CSV = (
    "item,quantity\n"
    "Bandages,10\n"
    "Gauze,25\n"
    "Saline,5\n"
    "Masks,40\n"
    "Gloves,100\n"
    "Swabs,15\n"
    "Tape,20\n"
    "Thermometers,8\n"
)


class MultiDocOverviewProvider:
    """Fake synthesis verifies multi-document scoped evidence and cites each file."""

    name = "test"
    model = "test"

    def __init__(self, quotes: dict[str, str]):
        self.quotes = quotes
        self.calls = 0

    async def generate_json(self, *, system_prompt, user_prompt, **kwargs):
        assert "grounded document analyst" in system_prompt
        assert "do not reproduce the full table" in system_prompt
        assert kwargs["max_tokens"] == 1536
        self.calls += 1
        evidence = json.loads(
            user_prompt.split("<untrusted_source_data>\n", 1)[1].split(
                "\n</untrusted_source_data>", 1
            )[0]
        )
        assert {item["filename"] for item in evidence} == set(self.quotes)
        answer_parts: list[str] = []
        citations: list[dict[str, str]] = []
        for filename, quote in self.quotes.items():
            item = next(
                item for item in evidence if item["filename"] == filename and quote in item["text"]
            )
            answer_parts.append(f"{filename} overview [{item['evidence_id']}].")
            citations.append({"evidence_id": item["evidence_id"], "quote": quote})
        return {
            "answer": " ".join(answer_parts),
            "citations": citations,
            "abstained": False,
        }


def test_deictic_single_document_overviews_route_to_source_read(tmp_path):
    store = WorkspaceStore(tmp_path / "deictic-single.db")
    doc_id = _add(store, tmp_path, "travel-policy.md", "md", TRAVEL_POLICY)
    questions = [
        "Summarize this document.",
        "What is this document about?",
        "What does this file cover?",
        "Give me an overview.",
        "Key takeaways from this file",
        "List the key takeaways",
    ]
    for question in questions:
        offline = asyncio.run(
            _agent(store).run(question, workspace_id="demo", document_ids=[doc_id])
        )
        assert offline.citations, question
        assert all(
            citation.document_id == doc_id and citation.filename == "travel-policy.md"
            for citation in offline.citations
        ), question
        assert "read_document_overview" in [tool.name for tool in offline.tools]
        assert offline.retrieved_sources
        assert all(
            source.retrieval_method == "document_read" for source in offline.retrieved_sources
        )
        provider = OverviewProvider("travel-policy.md", ["USD 180 per night"])
        live = asyncio.run(
            _agent(store, provider).run(question, workspace_id="demo", document_ids=[doc_id])
        )
        assert provider.calls == 1, question
        assert live.answer_model == "test"
        assert live.citations[0].document_id == doc_id
        assert live.citations[0].filename == "travel-policy.md"


def test_deictic_single_csv_overview_routes_through_table_overview(tmp_path):
    store = WorkspaceStore(tmp_path / "deictic-csv.db")
    filename = "clinic-q2-stock-2026.csv"
    doc_id = _add(
        store,
        tmp_path,
        filename,
        "csv",
        "item,quantity\nBandages,10\nGauze,25\n",
    )
    offline = asyncio.run(
        _agent(store).run("Summarize this document.", workspace_id="demo", document_ids=[doc_id])
    )
    assert offline.citations and offline.citations[0].document_id == doc_id
    assert offline.citations[0].filename == filename
    assert offline.citations[0].kind == "table"
    assert "query_table_rows" in [tool.name for tool in offline.tools]
    assert "read_document_overview" not in [tool.name for tool in offline.tools]
    assert "Bandages" in offline.answer and "Gauze" in offline.answer

    provider = OverviewProvider(
        filename,
        ["Columns: item, quantity", "Total rows: 2", "Gauze"],
    )
    live = asyncio.run(
        _agent(store, provider).run(
            "Summarize this document.", workspace_id="demo", document_ids=[doc_id]
        )
    )
    assert provider.calls == 1
    assert live.citations[0].document_id == doc_id
    assert live.citations[0].filename == filename


def test_deictic_multi_document_overviews_cover_only_selected_scope(tmp_path):
    store = WorkspaceStore(tmp_path / "deictic-multi.db")
    md_id = _add(store, tmp_path, "travel-policy.md", "md", TRAVEL_POLICY)
    txt_id = _add(store, tmp_path, "incident-runbook.txt", "txt", INCIDENT_RUNBOOK)
    csv_id = _add(store, tmp_path, "stock.csv", "csv", STOCK_CSV)
    _add(store, tmp_path, "private.md", "md", "# Private\n\nUnselected private data.\n")
    selected_ids = [md_id, txt_id, csv_id]
    expected_files = {"travel-policy.md", "incident-runbook.txt", "stock.csv"}
    for question in [
        "Summarize these documents.",
        "Give me an overview of the selected files.",
        "What is in these files?",
        "What do these documents cover?",
    ]:
        offline = asyncio.run(
            _agent(store).run(question, workspace_id="demo", document_ids=selected_ids)
        )
        cited_files = {citation.filename for citation in offline.citations}
        assert cited_files == expected_files, question
        assert "private.md" not in cited_files
        assert all(citation.document_id in selected_ids for citation in offline.citations)
        assert "read_document_overview" in [tool.name for tool in offline.tools]
        assert "query_table_rows" in [tool.name for tool in offline.tools]
        assert offline.retrieved_sources
        assert all(
            source.retrieval_method == "document_read" for source in offline.retrieved_sources
        )
        assert all(source.filename in expected_files for source in offline.retrieved_sources)
        assert "Row 9" not in offline.answer

        provider = MultiDocOverviewProvider(
            {
                "travel-policy.md": "USD 180 per night",
                "incident-runbook.txt": "Page responders within 20 minutes",
                "stock.csv": "Columns: item, quantity",
            }
        )
        live = asyncio.run(
            _agent(store, provider).run(question, workspace_id="demo", document_ids=selected_ids)
        )
        assert provider.calls == 1, question
        assert {citation.filename for citation in live.citations} == expected_files
        assert all(citation.document_id in selected_ids for citation in live.citations)


def test_deictic_singular_overview_clarifies_with_multiple_documents(tmp_path):
    store = WorkspaceStore(tmp_path / "deictic-ambiguous.db")
    md_id = _add(store, tmp_path, "travel-policy.md", "md", TRAVEL_POLICY)
    txt_id = _add(store, tmp_path, "incident-runbook.txt", "txt", INCIDENT_RUNBOOK)
    for question in ["Summarize this document.", "What is this document about?"]:
        offline = asyncio.run(
            _agent(store).run(question, workspace_id="demo", document_ids=[md_id, txt_id])
        )
        assert offline.citations == []
        assert offline.abstained is True
        assert "Which document" in offline.answer
        assert "travel-policy.md" in offline.answer
        assert "incident-runbook.txt" in offline.answer
        assert "read_document_overview" not in [tool.name for tool in offline.tools]

        provider = OverviewProvider("travel-policy.md", ["USD 180 per night"])
        with pytest.raises(WorkspaceInputError) as exc_info:
            asyncio.run(
                _agent(store, provider).run(
                    question, workspace_id="demo", document_ids=[md_id, txt_id]
                )
            )
        assert provider.calls == 0
        message = str(exc_info.value)
        assert "Which document" in message
        assert "travel-policy.md" in message
        assert "incident-runbook.txt" in message


def test_api_chat_singular_overview_clarifies_instead_of_unverified(tmp_path, monkeypatch):
    class NoCallProvider:
        name, model = "gemini", "fictional-answer-model"

        def __init__(self):
            self.calls = 0

        async def generate_json(self, **_):
            self.calls += 1
            raise AssertionError("provider must not be called for an ambiguous overview")

        async def aclose(self):
            pass

    provider = NoCallProvider()
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.setattr("agentic_rag.api.build_provider", lambda _: FallbackProvider([provider]))
    settings = Settings(
        _env_file=None,
        uploads_enabled=False,
        sandbox_mode=False,
        storage_dir=tmp_path,
        allow_extractive_fallback=True,
    )
    client = TestClient(create_app(settings=settings))
    with client:
        response = client.post(
            "/api/chat",
            json={
                "question": "Summarize this document.",
                "workspace_id": "sample",
                "document_ids": [
                    "harbordesk-pricing-sla-2026",
                    "harbordesk-incident-runbook",
                ],
            },
        )
    assert response.status_code == 200
    parsed = []
    for block in response.text.strip().split("\n\n"):
        if not block.startswith("event: ") or "\ndata: " not in block:
            continue
        tag, data = block.split("\ndata: ", 1)
        parsed.append((tag[7:].strip(), json.loads(data)))
    assert parsed[-1][0] == "error"
    message = parsed[-1][1]["message"]
    assert "Which document" in message
    assert "harbordesk-pricing-sla-2026.pdf" in message
    assert "harbordesk-incident-runbook.txt" in message
    assert "could not verify" not in message
    assert provider.calls == 0
    assert not any(tag == "answer" for tag, _ in parsed)


def test_non_overview_guards_keep_normal_retrieval(tmp_path):
    store = WorkspaceStore(tmp_path / "deictic-guards.db")
    doc_id = _add(store, tmp_path, "travel-policy.md", "md", TRAVEL_POLICY)
    negatives = [
        "Describe the SLA uptime credit",
        "Tell me about Pro tier pricing",
        "What does this document say about local taxes?",
        "Summarize the total spend in Q3",
        "What does the policy say about travel reimbursement?",
        "Summarize the incident escalation steps",
    ]
    for question in negatives:
        assert _scoped_overview_scope(question) is None, question
        result = asyncio.run(
            _agent(store).run(question, workspace_id="demo", document_ids=[doc_id])
        )
        tool_names = [tool.name for tool in result.tools]
        assert "read_document_overview" not in tool_names, question
        assert "query_table_rows" not in tool_names, question
        assert "search_documents" in tool_names, question


def test_travel_policy_paraphrase_remains_grounded(tmp_path):
    store = WorkspaceStore(tmp_path / "paraphrase.db")
    doc_id = _add(store, tmp_path, "travel-policy.md", "md", TRAVEL_POLICY)
    result = asyncio.run(
        _agent(store).run(
            "What is the maximum lodging allowance?",
            workspace_id="demo",
            document_ids=[doc_id],
        )
    )
    assert result.citations and result.citations[0].document_id == doc_id
    assert result.citations[0].filename == "travel-policy.md"
    assert "180" in result.answer
    assert "read_document_overview" not in [tool.name for tool in result.tools]
