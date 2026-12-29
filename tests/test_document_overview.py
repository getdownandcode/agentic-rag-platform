"""Named document overviews must read the source, not search for its filename."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from agentic_rag.config import Settings
from agentic_rag.parsers import FORMAT_MEDIA_TYPES, parse_document
from agentic_rag.samples import build_harbordesk_sample_store
from agentic_rag.table_tools import WorkspaceTableEngine
from agentic_rag.workspace_agent import WorkspaceAgent, _named_overview_document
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
