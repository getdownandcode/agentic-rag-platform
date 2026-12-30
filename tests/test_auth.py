"""Tests for permanent accounts, cookie sessions, CSRF guards, and workspace ownership."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient
from test_hosted_sandbox import CitationModel

from agentic_rag.api import create_app
from agentic_rag.auth import (
    AUTH_COOKIE_NAME,
    hash_password,
    hash_session_token,
    mint_session_token,
    verify_password,
)
from agentic_rag.config import Settings
from agentic_rag.workspace_store import WorkspaceStore
from scripts.evaluate_multi_domain import _upload_and_wait

ROOT = Path(__file__).resolve().parents[1]


def _auth_settings(
    tmp_path: Path,
    *,
    auth_enabled: bool = True,
    allow_registration: bool = True,
    uploads_enabled: bool = True,
    sandbox_mode: bool = False,
    session_ttl: int = 3600,
    login_rate: int = 20,
    register_rate: int = 10,
) -> Settings:
    return Settings(
        _env_file=None,
        llm_provider="none",
        retrieval_mode="demo",
        storage_dir=tmp_path / "storage",
        demo_data_dir=ROOT / "data/public",
        sample_data_dir=ROOT / "data/evaluation/harbordesk_pack/files",
        uploads_enabled=uploads_enabled,
        sandbox_mode=sandbox_mode,
        auth_enabled=auth_enabled,
        allow_registration=allow_registration,
        auth_session_ttl_seconds=session_ttl,
        auth_login_rate_per_window=login_rate,
        auth_register_rate_per_window=register_rate,
    )


def _register(
    client: TestClient,
    email: str,
    password: str = "correct-horse-battery",
    display_name: str | None = "Test User",
):
    payload: dict[str, str] = {"email": email, "password": password}
    if display_name is not None:
        payload["display_name"] = display_name
    return client.post("/api/auth/register", json=payload)


def test_password_hashing_and_verification() -> None:
    h1 = hash_password("super-secret-password")
    h2 = hash_password("super-secret-password")
    assert h1.startswith("scrypt$16384$8$1$")
    assert h1 != h2  # Unique random 16-byte salt per hash
    assert verify_password("super-secret-password", h1) is True
    assert verify_password("wrong-password", h1) is False

    # Malformed hashes safely return False without raising
    for malformed in (
        "",
        "plain-text",
        "bcrypt$12$abc$def",
        "scrypt$notint$8$1$00$00",
        "scrypt$16384$8$1$nothex$00",
        "scrypt$16384$8$1$$",
        "scrypt$3$8$1$00$00",  # n not power of 2
        "scrypt$16384$8$1$00",  # missing part
    ):
        assert verify_password("super-secret-password", malformed) is False


def test_register_me_workspace_logout_login_lifecycle(tmp_path: Path) -> None:
    cfg = _auth_settings(tmp_path)
    with TestClient(create_app(settings=cfg, provider=None)) as client:
        config_res = client.get("/api/config")
        assert config_res.status_code == 200
        assert config_res.json()["auth_enabled"] is True
        assert config_res.json()["allow_registration"] is True

        # Register creates user + initial workspace + HttpOnly session cookie
        reg = _register(client, "  Alice@Example.COM  ", "correct-horse-123", "Alice")
        assert reg.status_code == 201
        user = reg.json()["user"]
        assert user["email"] == "alice@example.com"
        assert user["display_name"] == "Alice"
        assert "password_hash" not in user
        assert "password" not in reg.text
        assert AUTH_COOKIE_NAME in client.cookies

        # Token is stored hashed, never raw
        raw_cookie = client.cookies.get(AUTH_COOKIE_NAME)
        assert raw_cookie is not None
        store: WorkspaceStore = client.app.state.workspace_store
        with store._connect() as conn:
            row = conn.execute(
                "SELECT token_hash FROM user_sessions WHERE user_id = ?",
                (user["id"],),
            ).fetchone()
            assert row is not None
            assert row["token_hash"] != raw_cookie
            assert row["token_hash"] == hash_session_token(raw_cookie)

        me = client.get("/api/auth/me")
        assert me.status_code == 200
        assert me.json()["user"] == user

        ws_list = client.get("/api/workspaces")
        assert ws_list.status_code == 200
        workspaces = ws_list.json()["workspaces"]
        assert len(workspaces) == 1
        assert workspaces[0]["name"] == "My Workspace"
        assert "owner_id" not in workspaces[0]

        # Logout revokes session server-side immediately
        logout = client.post("/api/auth/logout")
        assert logout.status_code == 200
        assert logout.json() == {"logged_out": True}
        assert client.get("/api/auth/me").status_code == 401
        # Even replaying the old cookie fails because server deleted token_hash
        client.cookies.set(AUTH_COOKIE_NAME, raw_cookie)
        assert client.get("/api/auth/me").status_code == 401
        client.cookies.clear()

        # Login restores access
        login = client.post(
            "/api/auth/login",
            json={"email": "alice@example.com", "password": "correct-horse-123"},
        )
        assert login.status_code == 200
        assert login.json()["user"]["id"] == user["id"]
        assert client.get("/api/auth/me").status_code == 200


def test_registration_and_login_errors_and_rate_limits(tmp_path: Path) -> None:
    cfg = _auth_settings(tmp_path, login_rate=3, register_rate=2)
    with TestClient(create_app(settings=cfg, provider=None)) as client:
        assert _register(client, "dup@example.com", "password-123").status_code == 201
        dup = _register(client, "DUP@example.com", "password-123")
        assert dup.status_code == 409

        # Third registration hits rate limit -> 429
        limited_reg = _register(client, "third@example.com", "password-123")
        assert limited_reg.status_code == 429
        assert "retry-after" in {k.lower() for k in limited_reg.headers}

        # Bad email and bad password produce identical generic 401
        bad_user = client.post(
            "/api/auth/login",
            json={"email": "missing@example.com", "password": "wrong-password"},
        )
        bad_pw = client.post(
            "/api/auth/login",
            json={"email": "dup@example.com", "password": "wrong-password"},
        )
        assert bad_user.status_code == 401
        assert bad_pw.status_code == 401
        assert bad_user.json()["detail"] == bad_pw.json()["detail"] == "Invalid email or password."

        # Fourth login attempt hits login rate limit -> 429
        client.post("/api/auth/login", json={"email": "dup@example.com", "password": "bad"})
        limited_login = client.post(
            "/api/auth/login", json={"email": "dup@example.com", "password": "bad"}
        )
        assert limited_login.status_code == 429

    # Registration disabled -> 403
    closed_cfg = _auth_settings(tmp_path / "closed", allow_registration=False)
    with TestClient(create_app(settings=closed_cfg, provider=None)) as client:
        assert client.get("/api/config").json()["allow_registration"] is False
        res = _register(client, "new@example.com", "password-123")
        assert res.status_code == 403


def test_expired_session_rejected_and_cleaned_up(tmp_path: Path) -> None:
    cfg = _auth_settings(tmp_path)
    with TestClient(create_app(settings=cfg, provider=None)) as client:
        res = _register(client, "exp@example.com", "password-123")
        assert res.status_code == 201
        user_id = res.json()["user"]["id"]
        store: WorkspaceStore = client.app.state.workspace_store

        raw_expired, expired_hash = mint_session_token()
        past = datetime.now(timezone.utc) - timedelta(hours=1)
        store.create_user_session(user_id, expired_hash, ttl_seconds=60, now=past)

        client.cookies.clear()
        client.cookies.set(AUTH_COOKIE_NAME, raw_expired)
        assert client.get("/api/auth/me").status_code == 401
        with store._connect() as conn:
            remaining = conn.execute(
                "SELECT 1 FROM user_sessions WHERE token_hash = ?",
                (expired_hash,),
            ).fetchone()
            assert remaining is None


def test_full_tenant_isolation_and_unowned_workspace_hiding(tmp_path: Path) -> None:
    cfg = _auth_settings(tmp_path)
    sample_dir = tmp_path / "docs"
    sample_dir.mkdir()
    (sample_dir / "private-note.md").write_text(
        "# Private Memo\n\nProject Beacon recorded a lodging expense of 850 credits.\n",
        encoding="utf-8",
    )

    app = create_app(settings=cfg, provider=CitationModel())
    with TestClient(app) as client_a, TestClient(app) as client_b:
        assert _register(client_a, "alice@example.com", "password-123", "Alice").status_code == 201
        store: WorkspaceStore = app.state.workspace_store

        # Create a legacy unowned workspace in the DB
        store.ensure_workspace("legacy-unowned", "Legacy Workspace")

        assert _register(client_b, "bob@example.com", "password-123", "Bob").status_code == 201

        # Alice creates a workspace, uploads a doc, creates a conversation, and chats
        ws_a = client_a.post("/api/workspaces", json={"name": "Alice Secret"}).json()["workspace"][
            "id"
        ]
        docs_a = _upload_and_wait(client_a, ws_a, sample_dir)
        doc_id = docs_a["private-note.md"]
        conv_res = client_a.post(
            f"/api/workspaces/{ws_a}/conversations",
            json={"title": "Alice Thread", "conversation_id": "conv-alice-1"},
        )
        assert conv_res.status_code == 201
        chat_a = client_a.post(
            "/api/chat",
            json={
                "workspace_id": ws_a,
                "conversation_id": "conv-alice-1",
                "question": "What was the lodging expense?",
            },
        )
        assert chat_a.status_code == 200
        assert "event: answer" in chat_a.text

        # Authenticated private routes must not be cached by browsers or shared proxies
        for resp in (
            client_a.get("/api/workspaces"),
            client_a.get(f"/api/workspaces/{ws_a}/documents"),
            client_a.get(f"/api/workspaces/{ws_a}/documents/{doc_id}/content"),
            client_a.get(f"/api/workspaces/{ws_a}/documents/{doc_id}/preview"),
            client_a.get(f"/api/workspaces/{ws_a}/conversations/conv-alice-1"),
            chat_a,
        ):
            assert resp.status_code == 200
            cache_control = resp.headers.get("cache-control", "")
            assert "private" in cache_control
            assert "no-store" in cache_control

        # Bob's workspace list excludes Alice's workspaces AND legacy-unowned
        bob_workspaces = client_b.get("/api/workspaces").json()["workspaces"]
        bob_ids = {ws["id"] for ws in bob_workspaces}
        assert ws_a not in bob_ids
        assert "legacy-unowned" not in bob_ids
        assert len(bob_workspaces) == 1

        # Bob gets 404 on every endpoint targeting Alice's workspace OR legacy unowned workspace
        for forbidden_ws in (ws_a, "legacy-unowned"):
            assert client_b.get(f"/api/workspaces/{forbidden_ws}/documents").status_code == 404
            assert (
                client_b.post(
                    f"/api/workspaces/{forbidden_ws}/documents",
                    files={"file": ("x.txt", b"hello")},
                ).status_code
                == 404
            )
            assert (
                client_b.post(f"/api/workspaces/{forbidden_ws}/samples/harbordesk").status_code
                == 404
            )
            assert (
                client_b.post(f"/api/workspaces/{forbidden_ws}/samples/microsoft").status_code
                == 404
            )
            assert client_b.get(f"/api/workspaces/{forbidden_ws}/conversations").status_code == 404
            assert (
                client_b.post(
                    f"/api/workspaces/{forbidden_ws}/conversations",
                    json={"title": "Sniff"},
                ).status_code
                == 404
            )
            assert (
                client_b.post(
                    "/api/chat",
                    json={"workspace_id": forbidden_ws, "question": "Leak?"},
                ).status_code
                == 404
            )

        assert client_b.get(f"/api/workspaces/{ws_a}/documents/{doc_id}").status_code == 404
        assert client_b.get(f"/api/workspaces/{ws_a}/documents/{doc_id}/content").status_code == 404
        assert client_b.get(f"/api/workspaces/{ws_a}/documents/{doc_id}/preview").status_code == 404
        assert (
            client_b.post(f"/api/workspaces/{ws_a}/documents/{doc_id}/preview", json={}).status_code
            == 404
        )
        assert client_b.post(f"/api/workspaces/{ws_a}/documents/{doc_id}/retry").status_code == 404
        assert client_b.delete(f"/api/workspaces/{ws_a}/documents/{doc_id}").status_code == 404
        assert client_b.get(f"/api/workspaces/{ws_a}/conversations/conv-alice-1").status_code == 404
        assert (
            client_b.patch(
                f"/api/workspaces/{ws_a}/conversations/conv-alice-1", json={"title": "X"}
            ).status_code
            == 404
        )
        assert (
            client_b.delete(f"/api/workspaces/{ws_a}/conversations/conv-alice-1").status_code == 404
        )


def test_unauthenticated_requests_return_401_on_all_private_endpoints(tmp_path: Path) -> None:
    cfg = _auth_settings(tmp_path)
    with TestClient(create_app(settings=cfg, provider=None)) as client:
        assert client.get("/api/auth/me").status_code == 401
        assert client.get("/api/workspaces").status_code == 401
        assert client.post("/api/workspaces", json={"name": "Anon"}).status_code == 401
        assert client.post("/api/workspaces/default/samples/harbordesk").status_code == 401
        assert client.post("/api/workspaces/default/samples/microsoft").status_code == 401
        assert client.get("/api/workspaces/default/documents").status_code == 401
        assert (
            client.post(
                "/api/workspaces/default/documents",
                files={"file": ("note.txt", b"hello")},
            ).status_code
            == 401
        )
        assert client.get("/api/workspaces/default/documents/doc1").status_code == 401
        assert client.post("/api/workspaces/default/documents/doc1/retry").status_code == 401
        assert client.delete("/api/workspaces/default/documents/doc1").status_code == 401
        assert client.get("/api/workspaces/default/documents/doc1/content").status_code == 401
        assert client.get("/api/workspaces/default/documents/doc1/preview").status_code == 401
        assert (
            client.post("/api/workspaces/default/documents/doc1/preview", json={}).status_code
            == 401
        )
        assert client.get("/api/workspaces/default/conversations").status_code == 401
        assert (
            client.post("/api/workspaces/default/conversations", json={"title": "Hi"}).status_code
            == 401
        )
        assert client.get("/api/workspaces/default/conversations/c1").status_code == 401
        assert (
            client.patch(
                "/api/workspaces/default/conversations/c1", json={"title": "Hi"}
            ).status_code
            == 401
        )
        assert client.delete("/api/workspaces/default/conversations/c1").status_code == 401
        assert client.post("/api/chat", json={"question": "Legacy no workspace"}).status_code == 401
        assert (
            client.post(
                "/api/chat", json={"workspace_id": "default", "question": "Test"}
            ).status_code
            == 401
        )


def test_idempotent_schema_migration_preserves_legacy_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE workspaces (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            is_sample INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        INSERT INTO workspaces (id, name, is_sample, created_at)
        VALUES ('default', 'Default Workspace', 0, '2026-01-01T00:00:00+00:00');
        """
    )
    conn.commit()
    conn.close()

    # Opening WorkspaceStore twice is idempotent and preserves existing rows
    store = WorkspaceStore(db_path)
    try:
        store.init_schema()
        ws = store.get_workspace("default")
        assert ws is not None
        assert ws["name"] == "Default Workspace"
        assert store.get_workspace_owner("default") is None
        with store._connect() as c:
            cols = {row["name"] for row in c.execute("PRAGMA table_info(workspaces)").fetchall()}
            indexes = {row["name"] for row in c.execute("PRAGMA index_list(workspaces)").fetchall()}
            assert "owner_id" in cols
            assert "idx_workspaces_owner" in indexes
    finally:
        store.close()


def test_same_origin_csrf_guard_and_precedence_and_default_off(tmp_path: Path, monkeypatch) -> None:
    cfg = _auth_settings(tmp_path, uploads_enabled=True, sandbox_mode=True)
    with TestClient(create_app(settings=cfg, provider=None)) as client:
        # auth_enabled=True + uploads_enabled=True takes precedence over sandbox_mode
        config_data = client.get("/api/config").json()
        assert config_data["auth_enabled"] is True
        assert config_data["sandbox_mode"] is False

        # Cross-origin browser mutation is rejected with 403
        cross_origin = client.post(
            "/api/auth/register",
            json={"email": "csrf@example.com", "password": "password-123"},
            headers={"Origin": "https://evil.example"},
        )
        assert cross_origin.status_code == 403

        cross_fetch = client.post(
            "/api/auth/register",
            json={"email": "csrf@example.com", "password": "password-123"},
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        assert cross_fetch.status_code == 403

        # Same-origin Origin header is allowed
        same_origin = client.post(
            "/api/auth/register",
            json={"email": "ok@example.com", "password": "password-123"},
            headers={"Origin": "http://testserver"},
        )
        assert same_origin.status_code == 201

    # Hosted demo + auth_enabled=True keeps sample readable read-only for signed-in users
    monkeypatch.setenv("VERCEL", "1")
    hosted_cfg = _auth_settings(tmp_path / "hosted", uploads_enabled=False, sandbox_mode=False)
    with TestClient(create_app(settings=hosted_cfg, provider=None)) as client:
        assert client.get("/api/workspaces/sample/documents").status_code == 401
        assert _register(client, "hosted@example.com", "password-123").status_code == 201
        ws_ids = [ws["id"] for ws in client.get("/api/workspaces").json()["workspaces"]]
        assert "sample" in ws_ids
        assert client.get("/api/workspaces/sample/documents").status_code == 200
        assert (
            client.post(
                "/api/workspaces/sample/documents",
                files={"file": ("x.txt", b"hello")},
            ).status_code
            == 403
        )
    monkeypatch.delenv("VERCEL", raising=False)

    # Default auth_enabled=False: auth endpoints return 404 and unauthenticated works
    default_cfg = _auth_settings(tmp_path / "default", auth_enabled=False)
    with TestClient(create_app(settings=default_cfg, provider=None)) as client:
        assert client.get("/api/config").json()["auth_enabled"] is False
        assert client.get("/api/auth/me").status_code == 404
        assert (
            client.post("/api/auth/login", json={"email": "a@b.c", "password": "x"}).status_code
            == 404
        )
        assert _register(client, "a@b.com", "password-123").status_code == 404
        assert client.post("/api/auth/logout").status_code == 404
        assert client.get("/api/workspaces").status_code == 200


def test_account_chat_requires_explicit_workspace(tmp_path: Path) -> None:
    with TestClient(create_app(settings=_auth_settings(tmp_path), provider=None)) as client:
        assert _register(client, "workspace@example.com").status_code == 201
        response = client.post("/api/chat", json={"question": "What is in the legacy corpus?"})
        assert response.status_code == 400
        assert response.json()["detail"] == "workspace_id is required when accounts are enabled."


def test_login_rate_uses_trusted_peer_not_forwarded_headers(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("VERCEL", raising=False)
    with TestClient(
        create_app(settings=_auth_settings(tmp_path, login_rate=1), provider=None)
    ) as client:
        payload = {"email": "missing@example.com", "password": "not-a-password"}
        assert (
            client.post(
                "/api/auth/login", json=payload, headers={"X-Forwarded-For": "192.0.2.1"}
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/api/auth/login", json=payload, headers={"X-Forwarded-For": "192.0.2.2"}
            ).status_code
            == 429
        )


def test_vercel_client_identity_uses_only_platform_header(monkeypatch) -> None:
    from starlette.requests import Request

    from agentic_rag.auth import client_ip_hash

    def request(headers):
        return Request({"type": "http", "client": ("192.0.2.10", 1234), "headers": headers})

    monkeypatch.setenv("VERCEL", "1")
    salt = b"fictional-test-salt"
    direct = client_ip_hash(request([]), salt)
    assert client_ip_hash(request([(b"x-forwarded-for", b"192.0.2.11")]), salt) == direct
    platform = [(b"x-vercel-forwarded-for", b"192.0.2.12")]
    assert client_ip_hash(request(platform), salt) != direct
    assert client_ip_hash(
        request(platform + [(b"x-forwarded-for", b"192.0.2.11")]), salt
    ) == client_ip_hash(request(platform), salt)


def test_auth_off_keeps_unscoped_legacy_chat(tmp_path: Path) -> None:
    cfg = _auth_settings(tmp_path, auth_enabled=False)
    with TestClient(create_app(settings=cfg, provider=None)) as client:
        response = client.post("/api/chat", json={"question": "What was revenue in 2024?"})
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]


def test_account_mode_keeps_explicit_hosted_sample_chat(tmp_path: Path, monkeypatch) -> None:
    # Read-only hosted-demo policy without requiring Vercel Blob infrastructure.
    monkeypatch.delenv("VERCEL", raising=False)
    cfg = _auth_settings(tmp_path, uploads_enabled=False, sandbox_mode=False)
    with TestClient(create_app(settings=cfg, provider=None)) as client:
        assert _register(client, "sample-reader@example.com").status_code == 201
        response = client.post(
            "/api/chat",
            json={"workspace_id": "sample", "question": "What is the enterprise seat price?"},
        )
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]
        assert "event: answer" in response.text
