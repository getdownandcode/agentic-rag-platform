"""Tests for agentic_rag.api FastAPI routes and SSE streaming."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from agentic_rag.api import create_app
from agentic_rag.config import Settings
from agentic_rag.finance import CsvFinancialRepository


@dataclass(frozen=True)
class FakeHit:
    company: str
    year: int | None
    page: int | None
    title: str
    text: str
    url: str | None
    score: float


class FakeSearcher:
    def __init__(self, hits: list[FakeHit], *, fail_with: Exception | None = None) -> None:
        self.hits = hits
        self.fail_with = fail_with

    def search(
        self,
        query: str,
        *,
        company: str | None = None,
        year: int | None = None,
        limit: int = 5,
    ) -> list[FakeHit]:
        if self.fail_with is not None:
            raise self.fail_with
        matched = [
            h
            for h in self.hits
            if (company is None or h.company.lower() == company.lower())
            and (year is None or h.year == year)
        ]
        return matched[:limit]


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_line = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_line = line.split(":", 1)[1].strip()
        if event_name and data_line:
            events.append((event_name, json.loads(data_line)))
    return events


def _seed_demo(tmp_path: Path) -> Path:
    csv_path = tmp_path / "financials.csv"
    csv_path.write_text(
        (
            "company,year,revenue,operating_profit,currency,unit\n"
            "Northstar Components,2024,400.00,60.00,USD,millions\n"
            "Northstar Components,2025,500.00,90.00,USD,millions\n"
        ),
        encoding="utf-8",
    )
    (tmp_path / "northstar-fy25.md").write_text(
        "Higher wafer utilization expanded operating margin in FY25.",
        encoding="utf-8",
    )
    return csv_path


def _sample_hits() -> list[FakeHit]:
    return [
        FakeHit(
            company="Northstar Components",
            year=2024,
            page=1,
            title="Northstar FY24 Report",
            text="Automation improved plant yield in FY24.",
            url="/demo/northstar-fy24.md",
            score=0.9,
        ),
        FakeHit(
            company="Northstar Components",
            year=2025,
            page=2,
            title="Northstar FY25 Report",
            text="Higher wafer utilization expanded operating margin in FY25.",
            url="/demo/northstar-fy25.md",
            score=0.95,
        ),
    ]


def test_health_endpoint(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        demo_data_dir=tmp_path,
        retrieval_mode="demo",
        llm_provider="none",
        orchestrator="plain",
    )
    client = TestClient(create_app(settings=settings, provider=None))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "retrieval_mode": "demo",
        "orchestrator": "plain",
        "provider": "disabled",
    }


def test_demo_financials_csv_and_traversal_protection(tmp_path: Path) -> None:
    _seed_demo(tmp_path)
    settings = Settings(_env_file=None, demo_data_dir=tmp_path)
    client = TestClient(create_app(settings=settings, provider=None))

    ok = client.get("/demo/financials.csv")
    assert ok.status_code == 200
    assert "text/csv" in ok.headers["content-type"]
    assert "Northstar Components,2024,400.00,60.00,USD,millions" in ok.text

    assert client.get("/demo/northstar-fy25.md").status_code == 404

    blocked = client.get("/demo/%2e%2e/secret.txt")
    assert blocked.status_code == 404


def test_chat_streams_sse_status_and_answer(tmp_path: Path) -> None:
    csv_path = _seed_demo(tmp_path)
    settings = Settings(_env_file=None, demo_data_dir=tmp_path, llm_provider="none")
    app = create_app(
        settings=settings,
        searcher=FakeSearcher(_sample_hits()),
        finance_repo=CsvFinancialRepository(csv_path),
        provider=None,
    )
    client = TestClient(app)
    response = client.post(
        "/api/chat",
        json={
            "question": "Compare FY24 and FY25 operating margin for Northstar Components.",
            "company": "Northstar Components",
        },
    )
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]

    events = _parse_sse(response.text)
    names = [name for name, _ in events]
    assert "status" in names
    assert names[-1] == "answer"

    status_events = [payload for name, payload in events if name == "status"]
    assert all(set(item.keys()) == {"message"} for item in status_events)

    answer_payload = events[-1][1]
    assert set(answer_payload.keys()) == {
        "answer",
        "answer_model",
        "answer_mode",
        "answer_provider",
        "abstained",
        "retrieval_mode",
        "conversation_id",
        "citations",
        "tools",
        "retrieved_sources",
    }
    assert answer_payload["answer_model"] is None
    assert answer_payload["retrieved_sources"] is None
    assert "+3.00 percentage points (+300 bps)" in answer_payload["answer"]
    assert any(
        c["kind"] == "financial" and c["url"] == "/demo/financials.csv"
        for c in answer_payload["citations"]
    )
    assert len(answer_payload["tools"]) >= 3


def test_chat_streams_sse_error_on_backend_failure(tmp_path: Path) -> None:
    csv_path = _seed_demo(tmp_path)
    settings = Settings(_env_file=None, demo_data_dir=tmp_path, llm_provider="none")
    app = create_app(
        settings=settings,
        searcher=FakeSearcher([], fail_with=RuntimeError("Qdrant unavailable")),
        finance_repo=CsvFinancialRepository(csv_path),
        provider=None,
    )
    client = TestClient(app)
    response = client.post(
        "/api/chat",
        json={"question": "What happened in FY25?", "year": 2025},
    )
    assert response.status_code == 200
    events = _parse_sse(response.text)
    assert events[-1] == ("error", {"message": "Internal error while processing the request."})


def test_chat_fails_explicitly_on_missing_gemini_key(tmp_path: Path) -> None:
    csv_path = _seed_demo(tmp_path)
    settings = Settings(
        _env_file=None,
        demo_data_dir=tmp_path,
        llm_provider="gemini",
        GEMINI_API_KEY=None,
        GROQ_API_KEY=None,
        OPENROUTER_API_KEY=None,
    )
    app = create_app(
        settings=settings,
        searcher=FakeSearcher(_sample_hits()),
        finance_repo=CsvFinancialRepository(csv_path),
    )
    client = TestClient(app)
    response = client.post("/api/chat", json={"question": "Margin?", "year": 2025})
    assert response.status_code == 200
    events = _parse_sse(response.text)
    assert events[-1][0] == "error"
    assert "retry" in events[-1][1]["message"].lower()
    assert not any(name == "answer" for name, _ in events)


def test_root_app_resolves_public_corpus_from_different_cwd(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(repo_root)!r})\n"
        "from fastapi.testclient import TestClient\n"
        "import app as hosted\n"
        "hosted.app.state.provider = None  # Offline corpus path fixture, not production.\n"
        "client = TestClient(hosted.app)\n"
        "csv_resp = client.get('/demo/financials.csv')\n"
        "chat_resp = client.post('/api/chat', json={\n"
        "    'question': \"How did Microsoft's operating margin change from FY24 to FY25?\"\n"
        "})\n"
        "fy27_resp = client.post('/api/chat', json={\n"
        "    'question': 'What were Microsoft FY27 results?'\n"
        "})\n"
        "print(json.dumps({\n"
        "    'demo_data_dir': str(hosted.app.state.settings.demo_data_dir),\n"
        "    'is_absolute': hosted.app.state.settings.demo_data_dir.is_absolute(),\n"
        "    'csv_status': csv_resp.status_code,\n"
        "    'csv_body': csv_resp.text,\n"
        "    'chat_status': chat_resp.status_code,\n"
        "    'chat_body': chat_resp.text,\n"
        "    'fy27_status': fy27_resp.status_code,\n"
        "    'fy27_body': fy27_resp.text,\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(proc.stdout)
    assert result["is_absolute"] is True
    assert Path(result["demo_data_dir"]) == (repo_root / "data" / "public").resolve()
    assert result["csv_status"] == 200
    assert "Microsoft Corporation,2024,245122,109433" in result["csv_body"]
    assert result["chat_status"] == 200
    chat_events = _parse_sse(result["chat_body"])
    assert chat_events[-1][0] == "answer"
    answer_payload = chat_events[-1][1]
    assert "44.64%" in answer_payload["answer"]
    assert "45.62%" in answer_payload["answer"]
    pages = {c["page"] for c in answer_payload["citations"]}
    assert {56, 49}.issubset(pages)
    assert result["fy27_status"] == 200
    fy27_events = _parse_sse(result["fy27_body"])
    assert fy27_events[-1][0] == "answer"
    assert "FY2027" in fy27_events[-1][1]["answer"] or "FY27" in fy27_events[-1][1]["answer"]
    assert "missing" in fy27_events[-1][1]["answer"].lower()
    assert fy27_events[-1][1]["citations"] == []
