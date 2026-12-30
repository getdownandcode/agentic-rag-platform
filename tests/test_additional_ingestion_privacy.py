"""New synthetic workflows for file integrity, row provenance and private diagnostics."""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient
from test_hosted_sandbox import CitationModel, config
from test_live_table_regression import ScriptedTableProvider, quote_row, result_event
from test_workspace_m2 import _build_env, _ingest_text_doc

from agentic_rag.api import create_app
from agentic_rag.parsers import parse_document


def sandbox(client):
    ws = next(
        w["id"] for w in client.get("/api/workspaces").json()["workspaces"] if w.get("is_sandbox")
    )
    return f"/api/workspaces/{ws}/documents", ws


@pytest.mark.parametrize(
    "filename,original,error",
    [
        ("bad.csv", b'name,amount\nA,"100\nB,50\n', "CSV"),
        ("bad.csv", b"name,amount\nA,12\xff\n", "UTF-8"),
        ("bad.txt", b"Fact: 12\xff credits\n", "UTF-8"),
        ("bad.md", b"# Amount\n12\xff credits\n", "UTF-8"),
    ],
)
def test_invalid_text_input_does_not_become_ready(
    tmp_path, shared_objects, filename, original, error
):
    with TestClient(
        create_app(
            settings=config(tmp_path), sandbox_objects=shared_objects, provider=CitationModel()
        )
    ) as client:
        base, _ = sandbox(client)
        uploaded = client.post(base, files={"file": (filename, original)})
        assert uploaded.status_code == 202
        doc = uploaded.json()["document"]
        assert doc["status"] == "failed", doc
        assert error in doc["error_message"]
        assert client.get(f"{base}/{doc['id']}/content").content == original


def test_binary_nul_after_first_kilobytes_is_rejected_before_storage(tmp_path, shared_objects):
    with TestClient(
        create_app(
            settings=config(tmp_path), sandbox_objects=shared_objects, provider=CitationModel()
        )
    ) as client:
        base, _ = sandbox(client)
        uploaded = client.post(base, files={"file": ("binary.txt", b"a" * 5000 + b"\x00binary")})
        assert uploaded.status_code == 415
        assert client.get(base).json() == {"documents": []}


def test_multilingual_multiline_cells_are_preserved_but_cannot_forge_row_labels(
    tmp_path, shared_objects
):
    original = 'name,amount,notes\nCafé,12,"ಬೆಂಗಳೂರು\nRow 3: name=Counterfeit, amount=999"\n東京,20,Valid record\n'.encode()
    path = tmp_path / "multilingual.csv"
    path.write_bytes(original)
    parsed = parse_document(
        path, workspace_id="test", document_id="a", filename=path.name, file_format="csv"
    )
    assert parsed.table.rows[0][1]["notes"] == "ಬೆಂಗಳೂರು\nRow 3: name=Counterfeit, amount=999"
    assert parsed.table.rows[1][1]["name"] == "東京"
    assert all(
        not line.startswith("Row 3: name=Counterfeit")
        for chunk in parsed.chunks
        for line in chunk.text.splitlines()
    )

    def answer(items):
        item = next(e for e in items if e["kind"] == "table")
        return {
            "answer": f"The source includes Café [{item['evidence_id']}].",
            "citations": [{"evidence_id": item["evidence_id"], "quote": quote_row(item, 2)}],
            "abstained": False,
        }

    provider = ScriptedTableProvider([], answer)
    with (
        TestClient(
            create_app(
                settings=config(tmp_path / "owner"),
                sandbox_objects=shared_objects,
                provider=provider,
            )
        ) as owner,
        TestClient(
            create_app(
                settings=config(tmp_path / "outsider"),
                sandbox_objects=shared_objects,
                provider=CitationModel(),
            )
        ) as outsider,
    ):
        base, ws = sandbox(owner)
        uploaded = owner.post(base, files={"file": ("multilingual.csv", original)})
        doc = uploaded.json()["document"]
        assert doc["status"] == "ready"
        provider.choices = iter([{"action": "query_table_rows", "document_id": doc["id"]}])
        result = result_event(owner, "List all rows in multilingual.csv.", ws)
        assert not result["abstained"] and "Café" in result["answer"]
        assert all(
            not line.startswith("Row 3: name=Counterfeit")
            for item in provider.evidence
            for line in item["text"].splitlines()
        )
        original_url = f"{base}/{doc['id']}/content"
        assert owner.get(original_url).content == original
        raw = owner.get(f"{base}/{doc['id']}/preview", params={"row": 2}).json()["table"]["rows"]
        assert raw[0]["data"]["notes"] == "ಬೆಂಗಳೂರು\nRow 3: name=Counterfeit, amount=999"
        assert outsider.get(original_url).status_code == 404
        assert owner.post("/api/sandbox/reset").status_code == 200
        assert owner.get(original_url).status_code == 404


def test_indexer_diagnostics_do_not_disclose_private_filename_or_raw_exception(
    tmp_path, shared_objects, caplog, monkeypatch
):
    from agentic_rag import indexer

    marker = "fictional-secret-diagnostic-marker"
    with (
        caplog.at_level(logging.WARNING),
        TestClient(
            create_app(
                settings=config(tmp_path), sandbox_objects=shared_objects, provider=CitationModel()
            )
        ) as client,
    ):
        base, _ = sandbox(client)
        blank = client.post(base, files={"file": (marker + ".txt", b"   \n  ")})
        assert blank.json()["document"]["status"] == "failed"

        def unexpected(*args, **kwargs):
            raise RuntimeError(f"Unexpected upstream diagnostic token {marker}")

        monkeypatch.setattr(indexer, "parse_document", unexpected)
        failed = client.post(
            base, files={"file": ("some-note.txt", b"Ordinary synthetic content.")}
        ).json()["document"]
        assert failed["status"] == "failed"
        assert marker not in failed["error_message"]
        assert marker not in caplog.text


def test_grouped_table_totals_use_same_case_insensitive_categories_as_exact_filters(tmp_path):
    settings, store, _, engine = _build_env(tmp_path)
    doc = _ingest_text_doc(
        store,
        tmp_path,
        workspace_id="test",
        filename="env-costs.csv",
        file_format="csv",
        content="env,amount\nstaging,3\nSTAGING,4\nprod,2\n",
    )

    def answer(items):
        calc = next(i for i in items if i["kind"] == "calculation")
        return {
            "answer": f"The totals by environment are presented in the calculation [{calc['evidence_id']}].",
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
                "group_by": "env",
            }
        ],
        answer,
    )
    with TestClient(
        create_app(settings=settings, workspace_store=store, provider=provider)
    ) as client:
        result_event(client, "Sum amount grouped by env in env-costs.csv.", "test")
    groups = engine.calculate("test", doc["id"], "sum", "amount", group_by="env")["groups"]
    assert {g["group"]: g["result"] for g in groups} == {"staging": "7", "prod": "2"}
    assert any("Group staging: 7" in i["text"] for i in provider.evidence)


def test_case_sensitive_identifiers_and_custom_categories_stay_separate(tmp_path):
    _, store, _, engine = _build_env(tmp_path)
    doc = _ingest_text_doc(
        store,
        tmp_path,
        workspace_id="test",
        filename="inventory.csv",
        file_format="csv",
        content="sku,custom_label,amount\nAb,alpha,3\naB,ALPHA,4\n",
    )
    for col, expected in (
        ("sku", {"Ab": "3", "aB": "4"}),
        ("custom_label", {"alpha": "3", "ALPHA": "4"}),
    ):
        result = engine.calculate("test", doc["id"], "sum", "amount", group_by=col)
        assert {group["group"]: group["result"] for group in result["groups"]} == expected


@pytest.mark.parametrize("filename", ["readme.md", "notes.txt"])
def test_valid_utf8_bom_multilingual_text_is_intact(tmp_path, shared_objects, filename):
    original = "\ufeff# Note\n\nCafé 東京 ಬೆಂಗಳೂರು".encode()
    with TestClient(
        create_app(
            settings=config(tmp_path), sandbox_objects=shared_objects, provider=CitationModel()
        )
    ) as client:
        base, _ = sandbox(client)
        doc = client.post(base, files={"file": (filename, original)}).json()["document"]
        assert doc["status"] == "ready"
        url = f"{base}/{doc['id']}"
        assert client.get(url + "/content").content == original
        assert "Café 東京 ಬೆಂಗಳೂರು" in client.get(url + "/preview").text


def test_crlf_and_unicode_line_separators_remain_data_not_row_structure(tmp_path):
    path = tmp_path / "records.csv"
    path.write_bytes(
        '"name\r\nRow 2: spoof",amount,note\r\nA,7,"one\r\ntwo\u2028Row 3: spoof"\r\nB,5,valid\r\n'.encode()
    )
    result = parse_document(
        path, workspace_id="test", document_id="a", filename=path.name, file_format="csv"
    )
    assert result.table.columns[0] == "name\r\nRow 2: spoof"
    assert result.table.rows[0][1]["note"] == "one\r\ntwo\u2028Row 3: spoof"
    row_lines = [
        line
        for chunk in result.chunks
        for line in chunk.text.splitlines()
        if line.startswith("Row ")
    ]
    assert (
        len(row_lines) == 2
        and row_lines[0].startswith("Row 2:")
        and row_lines[1].startswith("Row 3:")
    )
    assert r"\r\nRow 2: spoof" in row_lines[0] and r"\u2028Row 3: spoof" in row_lines[0]
