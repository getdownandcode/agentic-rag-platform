"""Tests for agentic_rag.evaluate_answers."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from agentic_rag.evaluate_answers import (
    main,
    parse_chat_sse_payload,
    parse_sse_events,
    resolve_chat_endpoint,
    score_case,
)


def _format_sse(event: str, payload: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")


def test_resolve_chat_endpoint() -> None:
    assert resolve_chat_endpoint("http://127.0.0.1:8000/") == "http://127.0.0.1:8000/api/chat"
    assert (
        resolve_chat_endpoint("http://127.0.0.1:8000/api/chat") == "http://127.0.0.1:8000/api/chat"
    )


def test_parse_sse_events_and_payload() -> None:
    raw = (
        "\ufeff: keepalive\r\n"
        "event: status\r\n"
        'data: {"message": "Searching..."}\r\n\r\n'
        "event: answer\r\n"
        'data: {"answer": "Revenue was $281,724M [1].",\r\n'
        'data: "citations": [{"id": "1", "kind": "financial", "year": 2025, "page": 58}],\r\n'
        'data: "tools": [{"name": "query_financials", "status": "ok"}]}\r\n'
    )
    events = parse_sse_events(raw)
    assert [name for name, _ in events] == ["status", "answer"]

    payload = parse_chat_sse_payload(raw)
    assert payload["answer"] == "Revenue was $281,724M [1]."
    assert payload["citations"][0]["page"] == 58
    assert len(payload["tools"]) == 1


def test_score_case_answerable_pass() -> None:
    case = {
        "answerable": True,
        "facts": [
            {"description": "FY25 revenue", "pattern": r"281,724"},
            {"description": "FY25 operating income", "pattern": r"128,528"},
        ],
        "evidence": [{"year": 2025, "pages": [58]}],
    }
    payload = {
        "answer": "Microsoft FY25 revenue was $281,724 million and operating income was $128,528 million [1].",
        "citations": [{"id": "1", "kind": "financial", "year": 2025, "page": 58}],
        "tools": [],
    }
    scores = score_case(case, payload)
    assert scores["passed"] is True
    assert scores["fact_coverage"] == 1.0
    assert scores["page_coverage"] == 1.0
    assert scores["inline_citation_ok"] is True
    assert scores["unknown_inline_refs"] == []
    assert scores["uncited_citation_ids"] == []


def test_score_case_detects_missing_page_and_dangling_ref() -> None:
    case = {
        "answerable": True,
        "facts": [{"description": "FY25 revenue", "pattern": r"281,724"}],
        "evidence": [{"year": 2025, "pages": [58, 60]}],
    }
    payload = {
        "answer": "Revenue was $281,724 million [1] [2].",
        "citations": [{"id": "1", "kind": "document", "year": 2025, "page": 58}],
        "tools": [],
    }
    scores = score_case(case, payload)
    assert scores["passed"] is False
    assert scores["inline_citation_ok"] is False
    assert scores["unknown_inline_refs"] == ["2"]
    assert scores["page_coverage"] == 0.5
    assert scores["missing_pages"] == [{"year": 2025, "page": 60}]


def test_score_case_unanswerable_abstention_vs_false_answer() -> None:
    case = {"answerable": False, "facts": [], "evidence": []}

    good = score_case(
        case,
        {
            "answer": "I cannot answer this question because evidence for FY2027 is missing.",
            "citations": [],
            "tools": [],
        },
    )
    assert good["abstained"] is True
    assert good["false_answer"] is False
    assert good["passed"] is True

    hallucinated = score_case(
        case,
        {
            "answer": "FY27 revenue was $310 billion [1].",
            "citations": [{"id": "1", "kind": "document", "year": 2025, "page": 58}],
            "tools": [],
        },
    )
    assert hallucinated["abstained"] is False
    assert hallucinated["false_answer"] is True
    assert hallucinated["passed"] is False

    stray_ref = score_case(
        case,
        {
            "answer": "I cannot answer because FY27 is missing [1].",
            "citations": [],
            "tools": [],
        },
    )
    assert stray_ref["inline_citation_ok"] is False
    assert stray_ref["passed"] is False


def test_cli_end_to_end_records_scores_and_transport_error(tmp_path: Path) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if "BOOM" in body["question"]:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"detail":"simulated failure"}')
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.end_headers()
            self.wfile.write(_format_sse("status", {"message": "Searching..."}))
            if "FY27" in body["question"]:
                self.wfile.write(
                    _format_sse(
                        "answer",
                        {
                            "answer": "I cannot answer because evidence for FY2027 is missing.",
                            "citations": [],
                            "tools": [],
                        },
                    )
                )
            else:
                self.wfile.write(
                    _format_sse(
                        "answer",
                        {
                            "answer": "Microsoft FY25 revenue was $281,724 million [1].",
                            "citations": [
                                {
                                    "id": "1",
                                    "kind": "financial",
                                    "url": "/demo/msft-fy25.pdf",
                                    "year": 2025,
                                    "page": 58,
                                }
                            ],
                            "tools": [{"name": "query_financials", "status": "ok"}],
                        },
                    )
                )

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        dataset = tmp_path / "labels.jsonl"
        output = tmp_path / "report.json"
        rows = [
            {
                "id": "q1",
                "category": "financial",
                "question": "What was Microsoft FY25 revenue?",
                "company": "Microsoft Corporation",
                "year": 2025,
                "expected_answer": "$281,724 million",
                "facts": [{"description": "FY25 revenue", "pattern": r"281,724"}],
                "evidence": [{"year": 2025, "pages": [58]}],
                "answerable": True,
            },
            {
                "id": "q2",
                "category": "unanswerable",
                "question": "What was Microsoft FY27 revenue?",
                "company": "Microsoft Corporation",
                "facts": [],
                "evidence": [],
                "answerable": False,
            },
            {
                "id": "q3",
                "category": "error",
                "question": "BOOM",
                "company": "Microsoft Corporation",
                "facts": [],
                "evidence": [],
                "answerable": True,
            },
        ]
        dataset.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n",
            encoding="utf-8",
        )

        code = main(
            [
                "--base-url",
                f"http://127.0.0.1:{port}",
                "--dataset",
                str(dataset),
                "--output",
                str(output),
            ]
        )
        assert code == 0

        report = json.loads(output.read_text(encoding="utf-8"))
        agg = report["aggregate"]
        assert agg["total_cases"] == 3
        assert agg["evaluated_cases"] == 2
        assert agg["transport_errors"] == 1
        assert agg["answerable_passed"] == 1
        assert agg["unanswerable_abstained"] == 1
        assert agg["false_answers"] == 0
        assert report["cases"][0]["latency_ms"] >= 0
        assert report["cases"][0]["citations"][0]["page"] == 58
        assert report["cases"][2]["status"] == "transport_error"
        assert report["cases"][2]["http_status"] == 500
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
