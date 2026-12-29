"""Tests for hosted ephemeral sandbox sessions, isolation, TTL expiry, and rate limits."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agentic_rag.api import create_app
from agentic_rag.config import Settings
from agentic_rag.sandbox import SANDBOX_COOKIE_NAME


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


def _seed_sample_dir(base: Path) -> Path:
    demo_dir = base / "public"
    demo_dir.mkdir(parents=True, exist_ok=True)
    (demo_dir / "financials.csv").write_text(
        (
            "company,year,revenue,operating_profit,currency,unit,source_url,source_page\n"
            "Microsoft Corporation,2024,245122,109433,USD,million,"
            "https://annualreports.ai/wp-content/uploads/10k-form-microsoft-2024.pdf#page=56,56\n"
            "Microsoft Corporation,2025,281724,128528,USD,million,"
            "https://annualreports.ai/wp-content/uploads/10k-form-microsoft-2025.pdf#page=49,49\n"
        ),
        encoding="utf-8",
    )
    chunks = [
        {
            "company": "Microsoft Corporation",
            "year": 2024,
            "page": 56,
            "title": "Microsoft FY24 Form 10-K | Consolidated income statement",
            "text": (
                "Microsoft reported FY24 revenue of $245,122 million and operating income of "
                "$109,433 million."
            ),
            "url": "https://annualreports.ai/wp-content/uploads/10k-form-microsoft-2024.pdf#page=56",
        },
        {
            "company": "Microsoft Corporation",
            "year": 2025,
            "page": 49,
            "title": "Microsoft FY25 Form 10-K | Consolidated income statement",
            "text": (
                "Microsoft reported FY25 revenue of $281,724 million and operating income of "
                "$128,528 million."
            ),
            "url": "https://annualreports.ai/wp-content/uploads/10k-form-microsoft-2025.pdf#page=49",
        },
    ]
    (demo_dir / "chunks.jsonl").write_text(
        "\n".join(json.dumps(item) for item in chunks) + "\n",
        encoding="utf-8",
    )
    return demo_dir


def _make_sandbox_settings(tmp_path: Path, demo_dir: Path, **overrides: Any) -> Settings:
    storage_dir = tmp_path / "storage"
    kwargs: dict[str, Any] = {
        "_env_file": None,
        "demo_data_dir": demo_dir,
        "storage_dir": storage_dir,
        "retrieval_mode": "demo",
        "llm_provider": "none",
        "uploads_enabled": False,
        "sandbox_mode": True,
        "sandbox_secret": "test-secret-key-for-hmac-signing",
        "sandbox_ttl_seconds": 900,
        "sandbox_max_docs": 6,
        "sandbox_max_upload_bytes": 4 * 1024 * 1024,
        "sandbox_uploads_per_window": 10,
        "sandbox_chats_per_window": 25,
    }
    kwargs.update(overrides)
    return Settings(**kwargs)


def _count_rows(db_path: Path, sql: str, params: tuple[object, ...] = ()) -> int:
    with sqlite3.connect(str(db_path)) as conn:
        row = conn.execute(sql, params).fetchone()
    assert row is not None
    return int(row[0])


def _get_sandbox_ws_id(client: TestClient, headers: dict[str, str] | None = None) -> str:
    resp = client.get("/api/workspaces", headers=headers or {})
    assert resp.status_code == 200
    data = resp.json()
    assert data["default_workspace_id"] == "sample"
    sb = next(ws for ws in data["workspaces"] if ws.get("is_sandbox") is True)
    return str(sb["id"])


def test_config_sandbox_mode_defaults_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("RAG_UPLOADS_ENABLED", raising=False)
    monkeypatch.delenv("RAG_SANDBOX_MODE", raising=False)

    local_cfg = Settings(_env_file=None)  # type: ignore[call-arg]
    assert local_cfg.effective_uploads_enabled is True
    assert local_cfg.effective_sandbox_mode is False

    monkeypatch.setenv("VERCEL", "1")
    vercel_cfg = Settings(_env_file=None)  # type: ignore[call-arg]
    assert vercel_cfg.effective_uploads_enabled is False
    assert vercel_cfg.effective_sandbox_mode is True
    assert vercel_cfg.effective_storage_dir == Path("/tmp/agentic-rag-storage")

    strict_cfg = Settings(_env_file=None, sandbox_mode=False)  # type: ignore[call-arg]
    assert strict_cfg.effective_sandbox_mode is False

    # Non-isolated local workspaces are never exposed via a misconfigured Vercel deployment.
    assert not Settings(_env_file=None, uploads_enabled=True).effective_uploads_enabled
    monkeypatch.delenv("VERCEL")
    local_with_flag = Settings(_env_file=None, uploads_enabled=True)  # type: ignore[call-arg]
    assert local_with_flag.effective_uploads_enabled is True
    assert local_with_flag.effective_sandbox_mode is False


def test_sandbox_config_endpoint_and_cookie_attributes(tmp_path: Path) -> None:
    demo_dir = _seed_sample_dir(tmp_path)
    app = create_app(settings=_make_sandbox_settings(tmp_path, demo_dir), provider=None)

    with TestClient(app) as client:
        cfg = client.get("/api/config").json()
        assert cfg["uploads_enabled"] is False
        assert cfg["sandbox_mode"] is True
        assert cfg["allow_uploads"] is True
        assert cfg["sample_enabled"] is True
        assert cfg["sandbox_ttl_seconds"] == 900
        assert cfg["sandbox_max_docs"] == 6
        assert cfg["sandbox_max_upload_bytes"] == 4 * 1024 * 1024
        assert cfg["max_upload_bytes"] == 4 * 1024 * 1024

        ws_resp = client.get("/api/workspaces", headers={"x-forwarded-proto": "https"})
        assert ws_resp.status_code == 200
        set_cookie = ws_resp.headers.get("set-cookie", "")
        assert f"{SANDBOX_COOKIE_NAME}=" in set_cookie
        assert "httponly" in set_cookie.lower()
        assert "samesite=lax" in set_cookie.lower()
        assert "secure" in set_cookie.lower()

        workspaces = ws_resp.json()["workspaces"]
        assert len(workspaces) == 2
        assert workspaces[0]["id"] == "sample"
        assert workspaces[0]["is_sample"] is True
        assert workspaces[1]["is_sandbox"] is True
        assert workspaces[1]["id"].startswith("sb-")
        assert workspaces[1]["max_docs"] == 6
        assert workspaces[1]["expires_at"]

        # Extra workspace creation and sample cloning into sandbox are disabled.
        assert client.post("/api/workspaces", json={"name": "Extra"}).status_code == 403
        assert (
            client.post(f"/api/workspaces/{workspaces[1]['id']}/samples/microsoft").status_code
            == 403
        )


def test_sandbox_cookie_tampering_and_cross_visitor_isolation(tmp_path: Path) -> None:
    demo_dir = _seed_sample_dir(tmp_path)
    app = create_app(settings=_make_sandbox_settings(tmp_path, demo_dir), provider=None)

    with TestClient(app) as client_a, TestClient(app) as client_b, TestClient(app) as client_bad:
        headers_a = {"x-forwarded-for": "203.0.113.10"}
        headers_b = {"x-forwarded-for": "203.0.113.20"}
        headers_bad = {"x-forwarded-for": "203.0.113.30"}

        ws_a = _get_sandbox_ws_id(client_a, headers_a)
        ws_b = _get_sandbox_ws_id(client_b, headers_b)
        assert ws_a != ws_b

        up_a = client_a.post(
            f"/api/workspaces/{ws_a}/documents",
            headers=headers_a,
            files={
                "file": (
                    "secret.md",
                    b"# Confidential\n\nProject Zephyr budget is $9.4 million.\n",
                    "text/markdown",
                )
            },
        )
        assert up_a.status_code == 202
        doc_a = up_a.json()["document"]
        assert doc_a["status"] == "ready"
        doc_a_id = doc_a["id"]

        # Visitor B cannot access, modify, preview, chat with, or delete Visitor A's sandbox.
        assert (
            client_b.get(f"/api/workspaces/{ws_a}/documents", headers=headers_b).status_code == 404
        )
        assert (
            client_b.get(
                f"/api/workspaces/{ws_a}/documents/{doc_a_id}", headers=headers_b
            ).status_code
            == 404
        )
        assert (
            client_b.get(
                f"/api/workspaces/{ws_a}/documents/{doc_a_id}/content", headers=headers_b
            ).status_code
            == 404
        )
        assert (
            client_b.get(
                f"/api/workspaces/{ws_a}/documents/{doc_a_id}/preview", headers=headers_b
            ).status_code
            == 404
        )
        assert (
            client_b.post(
                f"/api/workspaces/{ws_a}/documents/{doc_a_id}/retry", headers=headers_b
            ).status_code
            == 404
        )
        assert (
            client_b.delete(
                f"/api/workspaces/{ws_a}/documents/{doc_a_id}", headers=headers_b
            ).status_code
            == 404
        )
        assert (
            client_b.post(
                f"/api/workspaces/{ws_a}/documents",
                headers=headers_b,
                files={"file": ("inject.txt", b"evil", "text/plain")},
            ).status_code
            == 403
        )
        assert (
            client_b.post(
                "/api/chat",
                headers=headers_b,
                json={"question": "What is Project Zephyr budget?", "workspace_id": ws_a},
            ).status_code
            == 404
        )

        # Tampered cookie signature is rejected and cannot reach Visitor A's sandbox.
        cookie_a = client_a.cookies.get(SANDBOX_COOKIE_NAME)
        assert cookie_a is not None
        token, sig = cookie_a.split(".", 1)
        tampered = f"{token}.{'0' if sig[0] != '0' else '1'}{sig[1:]}"
        client_bad.cookies.set(SANDBOX_COOKIE_NAME, tampered)
        ws_bad = _get_sandbox_ws_id(client_bad, headers_bad)
        assert ws_bad != ws_a
        assert (
            client_bad.get(f"/api/workspaces/{ws_a}/documents", headers=headers_bad).status_code
            == 404
        )

        # Visitor A still has their document intact.
        listed_a = client_a.get(f"/api/workspaces/{ws_a}/documents", headers=headers_a).json()
        assert [d["id"] for d in listed_a["documents"]] == [doc_a_id]


def test_sandbox_ttl_expiry_purges_db_fts_tables_and_files(tmp_path: Path) -> None:
    demo_dir = _seed_sample_dir(tmp_path)
    settings = _make_sandbox_settings(tmp_path, demo_dir, sandbox_ttl_seconds=60)
    app = create_app(settings=settings, provider=None)
    db_path = settings.resolved_workspace_db_path

    with TestClient(app) as client:
        ws_id = _get_sandbox_ws_id(client)
        up = client.post(
            f"/api/workspaces/{ws_id}/documents",
            files={"file": ("metrics.csv", b"item,amount\nalpha,10\nbeta,25\n", "text/csv")},
        )
        assert up.status_code == 202
        doc_id = up.json()["document"]["id"]

        files_root = settings.effective_storage_dir / "files" / ws_id
        assert files_root.is_dir()
        assert any(files_root.rglob("metrics.csv"))
        assert (
            _count_rows(db_path, "SELECT COUNT(*) FROM chunks_fts WHERE workspace_id = ?", (ws_id,))
            > 0
        )
        assert (
            _count_rows(db_path, "SELECT COUNT(*) FROM table_rows WHERE workspace_id = ?", (ws_id,))
            == 2
        )

        # Force session expiry into the past.
        expired_iso = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute(
                "UPDATE sandbox_sessions SET expires_at = ? WHERE workspace_id = ?",
                (expired_iso, ws_id),
            )

        # Next request triggers opportunistic expiry purge.
        check = client.get(f"/api/workspaces/{ws_id}/documents")
        assert check.status_code == 200
        assert check.json()["documents"] == []

        for table in (
            "workspaces",
            "documents",
            "chunks",
            "chunks_fts",
            "table_schemas",
            "table_rows",
            "indexing_jobs",
            "sandbox_sessions",
        ):
            col = "id" if table == "workspaces" else "workspace_id"
            assert (
                _count_rows(db_path, f"SELECT COUNT(*) FROM {table} WHERE {col} = ?", (ws_id,)) == 0
            ), f"expected {table} to be purged for {ws_id}"

        assert not files_root.exists()
        assert client.get(f"/api/workspaces/{ws_id}/documents/{doc_id}").status_code == 404


def test_sandbox_manual_reset_only_wipes_caller(tmp_path: Path) -> None:
    demo_dir = _seed_sample_dir(tmp_path)
    settings = _make_sandbox_settings(tmp_path, demo_dir)
    app = create_app(settings=settings, provider=None)

    with TestClient(app) as client_a, TestClient(app) as client_b:
        headers_a = {"x-forwarded-for": "198.51.100.1"}
        headers_b = {"x-forwarded-for": "198.51.100.2"}
        ws_a = _get_sandbox_ws_id(client_a, headers_a)
        ws_b = _get_sandbox_ws_id(client_b, headers_b)

        client_a.post(
            f"/api/workspaces/{ws_a}/documents",
            headers=headers_a,
            files={"file": ("a.md", b"# Alpha\nAlpha private note.\n", "text/markdown")},
        )
        client_b.post(
            f"/api/workspaces/{ws_b}/documents",
            headers=headers_b,
            files={"file": ("b.md", b"# Beta\nBeta private note.\n", "text/markdown")},
        )

        reset_resp = client_a.post("/api/sandbox/reset", headers=headers_a)
        assert reset_resp.status_code == 200
        assert reset_resp.json() == {"reset": True, "workspace_id": ws_a}

        assert (
            client_a.get(f"/api/workspaces/{ws_a}/documents", headers=headers_a).json()["documents"]
            == []
        )
        docs_b = client_b.get(f"/api/workspaces/{ws_b}/documents", headers=headers_b).json()[
            "documents"
        ]
        assert len(docs_b) == 1
        assert docs_b[0]["filename"] == "b.md"


def test_sandbox_limits_rate_limiting_and_hashed_ips(tmp_path: Path) -> None:
    demo_dir = _seed_sample_dir(tmp_path)
    settings = _make_sandbox_settings(
        tmp_path,
        demo_dir,
        sandbox_max_docs=2,
        sandbox_max_upload_bytes=1024,
        sandbox_uploads_per_window=4,
        sandbox_chats_per_window=2,
    )
    app = create_app(settings=settings, provider=None)
    db_path = settings.resolved_workspace_db_path
    raw_ip = "203.0.113.99"
    headers = {"x-forwarded-for": raw_ip}

    with TestClient(app) as client:
        ws_id = _get_sandbox_ws_id(client, headers)

        # Oversized upload returns 413.
        too_big = client.post(
            f"/api/workspaces/{ws_id}/documents",
            headers=headers,
            files={"file": ("big.txt", b"x" * 2048, "text/plain")},
        )
        assert too_big.status_code == 413

        # Upload 2 distinct files (hits max_docs=2).
        r1 = client.post(
            f"/api/workspaces/{ws_id}/documents",
            headers=headers,
            files={"file": ("one.txt", b"First sandbox document.", "text/plain")},
        )
        assert r1.status_code == 202
        r2 = client.post(
            f"/api/workspaces/{ws_id}/documents",
            headers=headers,
            files={"file": ("two.txt", b"Second sandbox document.", "text/plain")},
        )
        assert r2.status_code == 202

        # Duplicate upload still returns 200 duplicate=True even when at max_docs.
        dup = client.post(
            f"/api/workspaces/{ws_id}/documents",
            headers=headers,
            files={"file": ("one-copy.txt", b"First sandbox document.", "text/plain")},
        )
        assert dup.status_code == 200
        assert dup.json()["duplicate"] is True

        # Next upload hits upload rate limit (4th consumed above -> 5th is 429).
        rl_upload = client.post(
            f"/api/workspaces/{ws_id}/documents",
            headers=headers,
            files={"file": ("three.txt", b"Third sandbox document.", "text/plain")},
        )
        assert rl_upload.status_code == 429
        assert int(rl_upload.headers["retry-after"]) >= 1

        # Verify raw IP is never stored in rate_limits table.
        with sqlite3.connect(str(db_path)) as conn:
            keys = [str(row[0]) for row in conn.execute("SELECT bucket_key FROM rate_limits")]
        assert keys
        assert all(raw_ip not in key for key in keys)

        # Chat rate limit: 2 allowed, 3rd returns 429 with Retry-After.
        c1 = client.post(
            "/api/chat", headers=headers, json={"question": "First?", "workspace_id": ws_id}
        )
        assert c1.status_code == 200
        c2 = client.post(
            "/api/chat", headers=headers, json={"question": "Second?", "workspace_id": ws_id}
        )
        assert c2.status_code == 200
        c3 = client.post(
            "/api/chat", headers=headers, json={"question": "Third?", "workspace_id": ws_id}
        )
        assert c3.status_code == 429
        assert int(c3.headers["retry-after"]) >= 1

    # Verify max_docs cap (400) explicitly with generous upload rate limit.
    cap_dir = tmp_path / "cap"
    cap_settings = _make_sandbox_settings(
        cap_dir,
        demo_dir,
        sandbox_max_docs=2,
        sandbox_uploads_per_window=10,
    )
    with TestClient(create_app(settings=cap_settings, provider=None)) as client:
        ws_id = _get_sandbox_ws_id(client, headers)
        assert (
            client.post(
                f"/api/workspaces/{ws_id}/documents",
                headers=headers,
                files={"file": ("d1.txt", b"Doc one.", "text/plain")},
            ).status_code
            == 202
        )
        assert (
            client.post(
                f"/api/workspaces/{ws_id}/documents",
                headers=headers,
                files={"file": ("d2.txt", b"Doc two.", "text/plain")},
            ).status_code
            == 202
        )
        capped = client.post(
            f"/api/workspaces/{ws_id}/documents",
            headers=headers,
            files={"file": ("d3.txt", b"Doc three.", "text/plain")},
        )
        assert capped.status_code == 400
        assert "limit" in capped.json()["detail"].lower()


def test_sandbox_end_to_end_upload_chat_delete_and_sample_readonly(tmp_path: Path) -> None:
    demo_dir = _seed_sample_dir(tmp_path)
    app = create_app(settings=_make_sandbox_settings(tmp_path, demo_dir), provider=None)

    with TestClient(app) as client:
        # First-time chat on sample sets sandbox cookie on StreamingResponse.
        sample_chat = client.post(
            "/api/chat",
            json={
                "question": "What is the Enterprise Plan monthly uptime guarantee?",
                "workspace_id": "sample",
            },
        )
        assert sample_chat.status_code == 200
        assert f"{SANDBOX_COOKIE_NAME}=" in sample_chat.headers.get("set-cookie", "")
        sample_ans = _parse_sse(sample_chat.text)[-1][1]
        assert "99.99%" in sample_ans["answer"]
        assert any(
            c["document_id"] == "harbordesk-pricing-sla-2026" for c in sample_ans["citations"]
        )

        # Sample workspace remains readable and rejects mutations (403).
        assert len(client.get("/api/workspaces/sample/documents").json()["documents"]) == 5
        assert (
            client.get(
                "/api/workspaces/sample/documents/harbordesk-pricing-sla-2026/preview",
                params={"page": 1},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/workspaces/sample/documents",
                files={"file": ("nope.txt", b"hi", "text/plain")},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/workspaces/sample/documents/harbordesk-pricing-sla-2026/retry"
            ).status_code
            == 403
        )
        assert (
            client.delete(
                "/api/workspaces/sample/documents/harbordesk-pricing-sla-2026"
            ).status_code
            == 403
        )

        # Upload synchronously into sandbox -> ready -> chat with citations -> delete -> abstention.
        ws_id = _get_sandbox_ws_id(client)
        up = client.post(
            f"/api/workspaces/{ws_id}/documents",
            files={
                "file": (
                    "policy.md",
                    b"# Travel Policy\n\nMeal reimbursement limit is $75 per day.\n",
                    "text/markdown",
                )
            },
        )
        assert up.status_code == 202
        doc = up.json()["document"]
        assert doc["status"] == "ready"
        doc_id = doc["id"]

        chat_ok = client.post(
            "/api/chat",
            json={
                "question": "What is the meal reimbursement limit per day?",
                "workspace_id": ws_id,
            },
        )
        assert chat_ok.status_code == 200
        ans_ok = _parse_sse(chat_ok.text)[-1][1]
        assert "$75" in ans_ok["answer"]
        assert any(c["document_id"] == doc_id for c in ans_ok["citations"])

        deleted = client.delete(f"/api/workspaces/{ws_id}/documents/{doc_id}")
        assert deleted.status_code == 200
        assert deleted.json() == {"deleted": True, "document_id": doc_id}

        chat_after = client.post(
            "/api/chat",
            json={
                "question": "What is the meal reimbursement limit per day?",
                "workspace_id": ws_id,
            },
        )
        ans_after = _parse_sse(chat_after.text)[-1][1]
        assert ans_after["citations"] == []


def test_sandbox_reset_rejected_outside_sandbox_mode(tmp_path: Path) -> None:
    demo_dir = _seed_sample_dir(tmp_path)
    local_settings = Settings(
        _env_file=None,
        demo_data_dir=demo_dir,
        storage_dir=tmp_path / "local-storage",
        retrieval_mode="demo",
        llm_provider="none",
        uploads_enabled=True,
    )
    with TestClient(create_app(settings=local_settings, provider=None)) as client:
        assert client.post("/api/sandbox/reset").status_code == 403

    readonly_settings = Settings(
        _env_file=None,
        demo_data_dir=demo_dir,
        storage_dir=tmp_path / "ro-storage",
        retrieval_mode="demo",
        llm_provider="none",
        uploads_enabled=False,
        sandbox_mode=False,
    )
    with TestClient(create_app(settings=readonly_settings, provider=None)) as client:
        assert client.post("/api/sandbox/reset").status_code == 403
