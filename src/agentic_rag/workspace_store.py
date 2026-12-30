"""Persistent SQLite WAL store for workspaces, uploaded documents, chunks, tables, and jobs."""

from __future__ import annotations

import heapq
import json
import math
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from agentic_rag import semantic_vectors

DocumentStatus = Literal["queued", "indexing", "ready", "failed"]

_WORKSPACE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_CONVERSATION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_MAX_CONVERSATION_TITLE_CHARS = 120
# Longer than the maximum supported chat deadline (240 seconds).
_CONVERSATION_RESERVATION_TTL_SECONDS = 600
_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_FTS_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "many",
        "much",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "there",
        "these",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
    }
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class ConversationScopeError(ValueError):
    """Raised when a conversation is inaccessible or an in-flight turn was invalidated."""


def validate_workspace_id(workspace_id: str) -> str:
    """Validate a workspace identifier safe for paths and SQL filters."""
    candidate = workspace_id.strip().lower()
    if not _WORKSPACE_ID_RE.fullmatch(candidate):
        raise ValueError("workspace_id must match ^[a-z0-9][a-z0-9_-]{0,63}$")
    return candidate


def validate_conversation_id(conversation_id: str) -> str:
    """Validate a conversation identifier safe for URLs and SQL filters."""
    candidate = conversation_id.strip()
    if not _CONVERSATION_ID_RE.fullmatch(candidate):
        raise ValueError("conversation_id must match ^[A-Za-z0-9_-]{1,64}$")
    return candidate


def _normalize_conversation_title(title: str | None, *, fallback: str = "New chat") -> str:
    if isinstance(title, str):
        collapsed = re.sub(r"\s+", " ", title).strip()
        if collapsed:
            return collapsed[:_MAX_CONVERSATION_TITLE_CHARS]
    return fallback


def _normalize_document_ids(document_ids: Sequence[str] | None) -> list[str]:
    if not document_ids:
        return []
    unique: list[str] = []
    seen: set[str] = set()
    for raw in document_ids:
        if not isinstance(raw, str):
            continue
        cleaned = raw.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        unique.append(cleaned)
    return unique


def _slugify_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    if not slug:
        return f"ws-{uuid.uuid4().hex[:8]}"
    return slug[:48].rstrip("-") or f"ws-{uuid.uuid4().hex[:8]}"


def build_fts_match_query(query: str) -> str | None:
    """Convert free-text query into a safe FTS5 OR query without operator injection."""
    tokens = [
        tok.lower()
        for tok in _FTS_TOKEN_RE.findall(query)
        if len(tok) >= 2 and tok.lower() not in _FTS_STOPWORDS
    ]
    if not tokens:
        tokens = [tok.lower() for tok in _FTS_TOKEN_RE.findall(query) if tok]
    if not tokens:
        return None
    unique = list(dict.fromkeys(tokens))[:24]
    return " OR ".join(f'"{tok}"' for tok in unique)


@dataclass(frozen=True, slots=True)
class StoredChunkInput:
    """Chunk record ready to persist into SQLite and FTS5."""

    id: str
    text: str
    page: int | None = None
    section: str | None = None
    heading_path: str | None = None
    row_start: int | None = None
    row_end: int | None = None
    location_label: str = ""
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class StoredTableInput:
    """Structured CSV table ready to persist into SQLite."""

    columns: list[str]
    numeric_columns: list[str]
    rows: list[tuple[int, dict[str, str]]]
    header_row: int = 1


@dataclass(frozen=True, slots=True)
class WorkspaceChunkHit:
    """Retrieved workspace chunk with full provenance and relevance score."""

    chunk_id: str
    workspace_id: str
    document_id: str
    filename: str
    format: str
    text: str
    page: int | None
    section: str | None
    heading_path: str | None
    row_start: int | None
    row_end: int | None
    location_label: str
    metadata: dict[str, Any]
    source_url: str | None
    score: float


class WorkspaceStore:
    """Thread-safe SQLite WAL repository for multi-workspace RAG metadata and content."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self._memory_uri = (
            f"file:workspace-{uuid.uuid4().hex}?mode=memory&cache=shared"
            if self.db_path == Path(":memory:")
            else None
        )
        self._memory_connection = self._connect() if self._memory_uri else None
        self.init_schema()

    def close(self) -> None:
        """Release the connection keeping an in-memory workspace alive."""
        with self._lock:
            if self._memory_connection is not None:
                self._memory_connection.close()
                self._memory_connection = None

    def _connect(self) -> sqlite3.Connection:
        if self._memory_uri is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        else:
            conn = sqlite3.connect(
                self._memory_uri, uri=True, timeout=15.0, check_same_thread=False
            )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA busy_timeout = 15000")
        return conn

    def init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    email TEXT NOT NULL UNIQUE,
                    display_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_user_sessions_user
                    ON user_sessions (user_id);

                CREATE INDEX IF NOT EXISTS idx_user_sessions_expires
                    ON user_sessions (expires_at);

                CREATE TABLE IF NOT EXISTS workspaces (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    is_sample INTEGER NOT NULL DEFAULT 0,
                    owner_id TEXT REFERENCES users(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    filename TEXT NOT NULL,
                    format TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    storage_path TEXT,
                    status TEXT NOT NULL CHECK (status IN ('queued', 'indexing', 'ready', 'failed')),
                    error_message TEXT,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    table_row_count INTEGER NOT NULL DEFAULT 0,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    indexed_at TEXT,
                    UNIQUE (workspace_id, sha256)
                );

                CREATE INDEX IF NOT EXISTS idx_documents_workspace
                    ON documents (workspace_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    ord INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    page INTEGER,
                    section TEXT,
                    heading_path TEXT,
                    row_start INTEGER,
                    row_end INTEGER,
                    location_label TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc_ord
                    ON chunks (workspace_id, document_id, ord);

                CREATE TABLE IF NOT EXISTS chunk_embeddings (
                    chunk_id TEXT PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
                    revision TEXT NOT NULL,
                    embedding BLOB NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc_page
                    ON chunks (workspace_id, document_id, page);

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    workspace_id UNINDEXED,
                    document_id UNINDEXED,
                    heading_path,
                    text,
                    tokenize = 'porter unicode61'
                );

                CREATE TABLE IF NOT EXISTS table_schemas (
                    document_id TEXT PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    columns_json TEXT NOT NULL,
                    numeric_columns_json TEXT NOT NULL,
                    row_count INTEGER NOT NULL DEFAULT 0,
                    header_row INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS table_rows (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    row_number INTEGER NOT NULL,
                    data_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_table_rows_doc_num
                    ON table_rows (workspace_id, document_id, row_number);

                CREATE TABLE IF NOT EXISTS indexing_jobs (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    status TEXT NOT NULL CHECK (status IN ('queued', 'indexing', 'ready', 'failed')),
                    attempts INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_jobs_status
                    ON indexing_jobs (status, created_at ASC);

                CREATE TABLE IF NOT EXISTS sandbox_sessions (
                    workspace_id TEXT PRIMARY KEY REFERENCES workspaces(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_sandbox_sessions_expires
                    ON sandbox_sessions (expires_at ASC);

                CREATE TABLE IF NOT EXISTS rate_limits (
                    bucket_key TEXT PRIMARY KEY,
                    window_start REAL NOT NULL,
                    count INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    selected_document_ids_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_conversations_workspace_updated
                    ON conversations (workspace_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS conversation_turn_reservations (
                    token TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    expires_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_conversation_turn_reservations_id
                    ON conversation_turn_reservations (conversation_id, workspace_id);

                CREATE INDEX IF NOT EXISTS idx_conversation_turn_reservations_expiry
                    ON conversation_turn_reservations (expires_at);

                CREATE TABLE IF NOT EXISTS conversation_messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    ord INTEGER NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    answer_model TEXT,
                    answer_provider TEXT,
                    answer_mode TEXT,
                    abstained INTEGER NOT NULL DEFAULT 0,
                    document_ids_json TEXT NOT NULL DEFAULT '[]',
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    tools_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_conversation_messages_conv_ord
                    ON conversation_messages (conversation_id, ord ASC);

                CREATE INDEX IF NOT EXISTS idx_conversation_messages_ws_conv
                    ON conversation_messages (workspace_id, conversation_id);
                """
            )
            ws_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(workspaces)").fetchall()
            }
            if "owner_id" not in ws_cols:
                conn.execute(
                    "ALTER TABLE workspaces ADD COLUMN owner_id TEXT REFERENCES users(id) ON DELETE CASCADE"
                )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_workspaces_owner ON workspaces (owner_id)")

    def _row_to_public_user(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "email": row["email"],
            "display_name": row["display_name"],
            "created_at": row["created_at"],
        }

    def create_user(
        self,
        *,
        email: str,
        display_name: str,
        password_hash: str,
    ) -> dict[str, Any]:
        normalized_email = email.strip().lower()
        clean_name = re.sub(r"\s+", " ", display_name).strip()[:120]
        if not clean_name:
            clean_name = normalized_email.split("@", 1)[0][:120] or "User"
        user_id = uuid.uuid4().hex
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO users (id, email, display_name, password_hash, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (user_id, normalized_email, clean_name, password_hash, now),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("An account with this email already exists.") from exc
            row = conn.execute(
                "SELECT id, email, display_name, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_public_user(row)

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        normalized_email = email.strip().lower()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT id, email, display_name, password_hash, created_at FROM users WHERE email = ?",
                (normalized_email,),
            ).fetchone()
            if row is None:
                return None
            return {
                "id": row["id"],
                "email": row["email"],
                "display_name": row["display_name"],
                "password_hash": row["password_hash"],
                "created_at": row["created_at"],
            }

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT id, email, display_name, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            return self._row_to_public_user(row) if row is not None else None

    def create_user_session(
        self,
        user_id: str,
        token_hash: str,
        ttl_seconds: int,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        current = now.astimezone(timezone.utc) if now is not None else datetime.now(timezone.utc)
        now_iso = current.isoformat()
        expires_iso = (current + timedelta(seconds=ttl_seconds)).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM user_sessions WHERE expires_at <= ?", (now_iso,))
            conn.execute(
                """
                INSERT INTO user_sessions (token_hash, user_id, created_at, expires_at)
                VALUES (?, ?, ?, ?)
                """,
                (token_hash, user_id, now_iso, expires_iso),
            )
            return {
                "user_id": user_id,
                "created_at": now_iso,
                "expires_at": expires_iso,
            }

    def get_user_for_session(
        self,
        token_hash: str,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any] | None:
        current = now.astimezone(timezone.utc) if now is not None else datetime.now(timezone.utc)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.expires_at, u.id, u.email, u.display_name, u.created_at
                FROM user_sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ?
                """,
                (token_hash,),
            ).fetchone()
            if row is None:
                return None
            expires_at = datetime.fromisoformat(row["expires_at"])
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=timezone.utc)
            if expires_at <= current:
                conn.execute("DELETE FROM user_sessions WHERE token_hash = ?", (token_hash,))
                return None
            return self._row_to_public_user(row)

    def delete_user_session(self, token_hash: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM user_sessions WHERE token_hash = ?",
                (token_hash,),
            )
            return cur.rowcount > 0

    def purge_expired_user_sessions(self, *, now: datetime | None = None) -> int:
        current = now.astimezone(timezone.utc) if now is not None else datetime.now(timezone.utc)
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM user_sessions WHERE expires_at <= ?",
                (current.isoformat(),),
            )
            return cur.rowcount

    def _row_to_workspace(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "is_sample": bool(row["is_sample"]),
            "created_at": row["created_at"],
        }

    def _row_to_document(self, row: sqlite3.Row) -> dict[str, Any]:
        metadata = json.loads(row["metadata_json"] or "{}")
        return {
            "id": row["id"],
            "workspace_id": row["workspace_id"],
            "filename": row["filename"],
            "format": row["format"],
            "media_type": row["media_type"],
            "sha256": row["sha256"],
            "size_bytes": row["size_bytes"],
            "status": row["status"],
            "error_message": row["error_message"],
            "chunk_count": row["chunk_count"],
            "table_row_count": row["table_row_count"],
            "metadata": metadata,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "indexed_at": row["indexed_at"],
            "storage_path": row["storage_path"],
        }

    def ensure_workspace(
        self,
        workspace_id: str,
        name: str | None = None,
        *,
        is_sample: bool = False,
        owner_id: str | None = None,
    ) -> dict[str, Any]:
        wid = validate_workspace_id(workspace_id)
        display_name = (name or wid.replace("-", " ").title()).strip()[:120]
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO workspaces (id, name, is_sample, owner_id, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (wid, display_name, 1 if is_sample else 0, owner_id, now),
            )
            row = conn.execute("SELECT * FROM workspaces WHERE id = ?", (wid,)).fetchone()
            assert row is not None
            return self._row_to_workspace(row)

    def create_workspace(
        self,
        name: str,
        *,
        workspace_id: str | None = None,
        reserved_ids: Collection[str] = (),
        owner_id: str | None = None,
    ) -> dict[str, Any]:
        display_name = name.strip()[:120]
        if not display_name:
            raise ValueError("Workspace name must not be empty.")
        base_id = validate_workspace_id(workspace_id) if workspace_id else _slugify_id(display_name)
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            candidate = base_id
            suffix = 2
            while (
                candidate in reserved_ids
                or conn.execute("SELECT 1 FROM workspaces WHERE id = ?", (candidate,)).fetchone()
            ):
                candidate = f"{base_id[:58]}-{suffix}"
                suffix += 1
            conn.execute(
                """
                INSERT INTO workspaces (id, name, is_sample, owner_id, created_at)
                VALUES (?, ?, 0, ?, ?)
                """,
                (candidate, display_name, owner_id, now),
            )
            row = conn.execute("SELECT * FROM workspaces WHERE id = ?", (candidate,)).fetchone()
            assert row is not None
            return self._row_to_workspace(row)

    def list_workspaces(
        self,
        *,
        owner_id: str | None = None,
        filter_owner: bool = False,
    ) -> list[dict[str, Any]]:
        where_sql = ""
        params: list[Any] = []
        if filter_owner:
            if owner_id is None:
                where_sql = "WHERE w.owner_id IS NULL"
            else:
                where_sql = "WHERE w.owner_id = ?"
                params.append(owner_id)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT w.*, COUNT(d.id) AS document_count
                FROM workspaces w
                LEFT JOIN documents d ON d.workspace_id = w.id
                {where_sql}
                GROUP BY w.id
                ORDER BY w.is_sample ASC, w.created_at ASC
                """,
                params,
            ).fetchall()
            result = []
            for row in rows:
                item = self._row_to_workspace(row)
                item["document_count"] = int(row["document_count"])
                result.append(item)
            return result

    def get_workspace_owner(self, workspace_id: str) -> str | None:
        wid = validate_workspace_id(workspace_id)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT owner_id FROM workspaces WHERE id = ?",
                (wid,),
            ).fetchone()
            if row is None or row["owner_id"] is None:
                return None
            return str(row["owner_id"])

    def workspace_exists(self, workspace_id: str) -> bool:
        wid = validate_workspace_id(workspace_id)
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT 1 FROM workspaces WHERE id = ?", (wid,)).fetchone()
            return row is not None

    def get_workspace(self, workspace_id: str) -> dict[str, Any] | None:
        wid = validate_workspace_id(workspace_id)
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM workspaces WHERE id = ?", (wid,)).fetchone()
            return self._row_to_workspace(row) if row else None

    def find_document_by_hash(self, workspace_id: str, sha256: str) -> dict[str, Any] | None:
        wid = validate_workspace_id(workspace_id)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE workspace_id = ? AND sha256 = ?",
                (wid, sha256),
            ).fetchone()
            return self._row_to_document(row) if row else None

    def create_document(
        self,
        *,
        workspace_id: str,
        filename: str,
        file_format: str,
        media_type: str,
        sha256: str,
        size_bytes: int,
        storage_path: str | None,
        metadata: dict[str, Any] | None = None,
        status: DocumentStatus = "queued",
        document_id: str | None = None,
    ) -> dict[str, Any]:
        wid = validate_workspace_id(workspace_id)
        doc_id = document_id or uuid.uuid4().hex
        now = utc_now_iso()
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, workspace_id, filename, format, media_type, sha256, size_bytes,
                    storage_path, status, error_message, chunk_count, table_row_count,
                    metadata_json, created_at, updated_at, indexed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 0, 0, ?, ?, ?, NULL)
                """,
                (
                    doc_id,
                    wid,
                    filename,
                    file_format,
                    media_type,
                    sha256,
                    int(size_bytes),
                    storage_path,
                    status,
                    meta_json,
                    now,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ? AND workspace_id = ?",
                (doc_id, wid),
            ).fetchone()
            assert row is not None
            return self._row_to_document(row)

    def get_document(self, workspace_id: str, document_id: str) -> dict[str, Any] | None:
        wid = validate_workspace_id(workspace_id)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ? AND workspace_id = ?",
                (document_id, wid),
            ).fetchone()
            return self._row_to_document(row) if row else None

    def list_documents(self, workspace_id: str) -> list[dict[str, Any]]:
        wid = validate_workspace_id(workspace_id)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM documents
                WHERE workspace_id = ?
                ORDER BY created_at DESC, filename ASC
                """,
                (wid,),
            ).fetchall()
            return [self._row_to_document(row) for row in rows]

    def update_document_status(
        self,
        workspace_id: str,
        document_id: str,
        status: DocumentStatus,
        *,
        error_message: str | None = None,
    ) -> dict[str, Any] | None:
        wid = validate_workspace_id(workspace_id)
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE documents
                SET status = ?, error_message = ?, updated_at = ?
                WHERE id = ? AND workspace_id = ?
                """,
                (status, error_message, now, document_id, wid),
            )
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ? AND workspace_id = ?",
                (document_id, wid),
            ).fetchone()
            return self._row_to_document(row) if row else None

    def replace_document_content(
        self,
        workspace_id: str,
        document_id: str,
        chunks: Sequence[StoredChunkInput],
        table: StoredTableInput | None = None,
    ) -> dict[str, Any] | None:
        """Atomically replace chunks, FTS index, and optional CSV table rows for a document."""
        wid = validate_workspace_id(workspace_id)
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM documents WHERE id = ? AND workspace_id = ?",
                (document_id, wid),
            ).fetchone()
            if not exists:
                return None

            conn.execute(
                "DELETE FROM chunks_fts WHERE workspace_id = ? AND document_id = ?",
                (wid, document_id),
            )
            conn.execute(
                "DELETE FROM chunks WHERE workspace_id = ? AND document_id = ?",
                (wid, document_id),
            )
            conn.execute(
                "DELETE FROM table_rows WHERE workspace_id = ? AND document_id = ?",
                (wid, document_id),
            )
            conn.execute(
                "DELETE FROM table_schemas WHERE workspace_id = ? AND document_id = ?",
                (wid, document_id),
            )

            for ord_idx, chunk in enumerate(chunks):
                conn.execute(
                    """
                    INSERT INTO chunks (
                        id, workspace_id, document_id, ord, text, page, section,
                        heading_path, row_start, row_end, location_label, metadata_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.id,
                        wid,
                        document_id,
                        ord_idx,
                        chunk.text,
                        chunk.page,
                        chunk.section,
                        chunk.heading_path,
                        chunk.row_start,
                        chunk.row_end,
                        chunk.location_label,
                        json.dumps(chunk.metadata or {}, ensure_ascii=False),
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO chunks_fts (chunk_id, workspace_id, document_id, heading_path, text)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (chunk.id, wid, document_id, chunk.heading_path or "", chunk.text),
                )

                conn.execute(
                    "INSERT INTO chunk_embeddings (chunk_id, revision, embedding) VALUES (?, ?, ?)",
                    (
                        chunk.id,
                        semantic_vectors.INDEX_VERSION,
                        semantic_vectors.encoder().encode_chunk(
                            chunk.text, table=chunk.row_start is not None
                        ),
                    ),
                )

            table_row_count = 0
            if table is not None:
                table_row_count = len(table.rows)
                conn.execute(
                    """
                    INSERT INTO table_schemas (
                        document_id, workspace_id, columns_json, numeric_columns_json,
                        row_count, header_row
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        document_id,
                        wid,
                        json.dumps(table.columns, ensure_ascii=False),
                        json.dumps(table.numeric_columns, ensure_ascii=False),
                        table_row_count,
                        table.header_row,
                    ),
                )
                conn.executemany(
                    """
                    INSERT INTO table_rows (workspace_id, document_id, row_number, data_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    [
                        (wid, document_id, row_number, json.dumps(row_data, ensure_ascii=False))
                        for row_number, row_data in table.rows
                    ],
                )

            conn.execute(
                """
                UPDATE documents
                SET status = 'ready',
                    error_message = NULL,
                    chunk_count = ?,
                    table_row_count = ?,
                    updated_at = ?,
                    indexed_at = ?
                WHERE id = ? AND workspace_id = ?
                """,
                (len(chunks), table_row_count, now, now, document_id, wid),
            )
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ? AND workspace_id = ?",
                (document_id, wid),
            ).fetchone()
            return self._row_to_document(row) if row else None

    def delete_document(self, workspace_id: str, document_id: str) -> dict[str, Any] | None:
        """Delete document metadata, chunks, FTS entries, table rows, and jobs."""
        wid = validate_workspace_id(workspace_id)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ? AND workspace_id = ?",
                (document_id, wid),
            ).fetchone()
            if not row:
                return None
            doc = self._row_to_document(row)
            conn.execute(
                "DELETE FROM chunks_fts WHERE workspace_id = ? AND document_id = ?",
                (wid, document_id),
            )
            conn.execute(
                "DELETE FROM documents WHERE id = ? AND workspace_id = ?",
                (document_id, wid),
            )
            return doc

    def enqueue_job(self, workspace_id: str, document_id: str) -> dict[str, Any]:
        wid = validate_workspace_id(workspace_id)
        job_id = uuid.uuid4().hex
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            pending = conn.execute(
                "SELECT id, workspace_id, document_id, status FROM indexing_jobs "
                "WHERE workspace_id = ? AND document_id = ? AND status IN ('queued', 'indexing') "
                "ORDER BY created_at LIMIT 1",
                (wid, document_id),
            ).fetchone()
            if pending is not None:
                return dict(pending)
            conn.execute(
                """
                INSERT INTO indexing_jobs (
                    id, workspace_id, document_id, status, attempts,
                    error_message, created_at, started_at, finished_at
                )
                VALUES (?, ?, ?, 'queued', 0, NULL, ?, NULL, NULL)
                """,
                (job_id, wid, document_id, now),
            )
            conn.execute(
                """
                UPDATE documents
                SET status = 'queued', error_message = NULL, updated_at = ?
                WHERE id = ? AND workspace_id = ?
                """,
                (now, document_id, wid),
            )
            return {
                "id": job_id,
                "workspace_id": wid,
                "document_id": document_id,
                "status": "queued",
            }

    def mark_job_started(self, job_id: str, workspace_id: str, document_id: str) -> bool:
        """Atomically claim a queued job; duplicates must not regress a ready document."""
        wid = validate_workspace_id(workspace_id)
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            claimed = conn.execute(
                """
                UPDATE indexing_jobs
                SET status = 'indexing', attempts = attempts + 1, started_at = ?
                WHERE id = ? AND workspace_id = ? AND document_id = ? AND status = 'queued'
                """,
                (now, job_id, wid, document_id),
            )
            if claimed.rowcount != 1:
                return False
            conn.execute(
                """
                UPDATE documents
                SET status = 'indexing', error_message = NULL, updated_at = ?
                WHERE id = ? AND workspace_id = ?
                """,
                (now, document_id, wid),
            )
            return True

    def mark_job_finished(
        self,
        job_id: str,
        workspace_id: str,
        document_id: str,
        status: Literal["ready", "failed"],
        *,
        error_message: str | None = None,
    ) -> None:
        wid = validate_workspace_id(workspace_id)
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE indexing_jobs
                SET status = ?, error_message = ?, finished_at = ?
                WHERE id = ?
                """,
                (status, error_message, now, job_id),
            )
            if status == "failed":
                conn.execute(
                    """
                    UPDATE documents
                    SET status = 'failed', error_message = ?, updated_at = ?
                    WHERE id = ? AND workspace_id = ?
                    """,
                    (error_message, now, document_id, wid),
                )

    def recover_stuck_jobs(self) -> list[tuple[str, str, str]]:
        """Reset interrupted indexing jobs to queued and return pending (job_id, ws_id, doc_id)."""
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE indexing_jobs SET status = 'queued', started_at = NULL
                WHERE status = 'indexing'
                """
            )
            conn.execute(
                """
                UPDATE documents SET status = 'queued', updated_at = ?
                WHERE status = 'indexing'
                """,
                (now,),
            )
            rows = conn.execute(
                """
                SELECT j.id, j.workspace_id, j.document_id
                FROM indexing_jobs j
                JOIN documents d ON d.id = j.document_id AND d.workspace_id = j.workspace_id
                WHERE j.status = 'queued'
                ORDER BY j.created_at ASC
                """
            ).fetchall()
            return [(row["id"], row["workspace_id"], row["document_id"]) for row in rows]

    def scoped_vocabulary(
        self, workspace_id: str, document_ids: Sequence[str] | None = None
    ) -> set[str]:
        """Bounded spelling vocabulary from ready, selected chunks only."""
        wid = validate_workspace_id(workspace_id)
        if document_ids is not None and not document_ids:
            return set()
        params = [wid]
        filt = ""
        if document_ids is not None:
            filt = " AND c.document_id IN (" + ",".join("?" for _ in document_ids) + ")"
            params.extend(document_ids)
        sql = (
            "SELECT substr(c.text,1,4000) AS text FROM chunks c "
            "JOIN documents d ON d.id=c.document_id AND d.workspace_id=c.workspace_id "
            "WHERE c.workspace_id=? AND d.status='ready'" + filt + " LIMIT 512"
        )
        words: set[str] = set()
        with self._lock, self._connect() as conn:
            for row in conn.execute(sql, params):
                words.update(re.findall(r"\b[a-z]{5,32}\b", row["text"].lower()))
        return words

    def search_chunks_semantic(
        self, workspace_id: str, query: str, *, document_ids: Sequence[str] | None, limit: int
    ) -> list[tuple[str, float]]:
        """Exact cosine top-k for this bounded workspace; scope precedes ranking."""
        wid = validate_workspace_id(workspace_id)
        if document_ids is not None and not document_ids:
            return []
        embed = semantic_vectors.encoder().encode
        score = semantic_vectors.similarities(embed(query))
        params = [semantic_vectors.INDEX_VERSION, wid]
        doc_filter = ""
        if document_ids is not None:
            doc_filter = " AND c.document_id IN (" + ",".join("?" for _ in document_ids) + ")"
            params.extend(document_ids)
        # Old SQLite files may predate embeddings. Only read passage text on a
        # cache miss; each stored vector is 256 bytes (two for a table chunk).
        sql = (
            """
            SELECT c.id, c.row_start, e.embedding, CASE WHEN e.embedding IS NULL THEN c.text END AS missing_text
            FROM chunks c
            JOIN documents d ON d.id = c.document_id AND d.workspace_id = c.workspace_id
            LEFT JOIN chunk_embeddings e ON e.chunk_id = c.id AND e.revision = ?
            WHERE c.workspace_id = ? AND d.status = 'ready'
        """
            + doc_filter
        )
        top: list[tuple[float, str]] = []
        with self._lock, self._connect() as conn:
            for row in conn.execute(sql, params):
                vec = row["embedding"]
                if vec is None:
                    # Backfill on read for old exports. No user text is cached in memory.
                    vec = semantic_vectors.encoder().encode_chunk(
                        row["missing_text"], table=row["row_start"] is not None
                    )
                    conn.execute(
                        "INSERT OR REPLACE INTO chunk_embeddings (chunk_id, revision, embedding) "
                        "SELECT id, ?, ? FROM chunks WHERE id = ? AND workspace_id = ? AND text = ?",
                        (semantic_vectors.INDEX_VERSION, vec, row["id"], wid, row["missing_text"]),
                    )
                item = (score(vec), row["id"])
                if len(top) < limit:
                    heapq.heappush(top, item)
                elif item > top[0]:
                    heapq.heapreplace(top, item)
        return [(cid, value) for value, cid in sorted(top, reverse=True)]

    def search_chunks_fts(
        self,
        workspace_id: str,
        query: str,
        *,
        document_ids: Sequence[str] | None = None,
        limit: int = 8,
    ) -> list[WorkspaceChunkHit]:
        wid = validate_workspace_id(workspace_id)
        if document_ids is not None and len(document_ids) == 0:
            return []
        fts_query = build_fts_match_query(query)
        if not fts_query:
            return []

        params: list[Any] = [fts_query, wid]
        doc_filter_sql = ""
        if document_ids is not None:
            placeholders = ",".join("?" for _ in document_ids)
            doc_filter_sql = f" AND c.document_id IN ({placeholders})"
            params.extend(document_ids)
        params.append(max(1, limit))

        sql = f"""
            SELECT
                c.id, c.workspace_id, c.document_id, c.text, c.page, c.section,
                c.heading_path, c.row_start, c.row_end, c.location_label, c.metadata_json,
                d.filename, d.format, d.storage_path, d.metadata_json AS doc_metadata_json,
                bm25(chunks_fts, 1.5, 1.0) AS rank_score
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.chunk_id
            JOIN documents d ON d.id = c.document_id AND d.workspace_id = c.workspace_id
            WHERE chunks_fts MATCH ?
              AND c.workspace_id = ?
              AND d.status = 'ready'
              {doc_filter_sql}
            ORDER BY rank_score ASC, c.ord ASC
            LIMIT ?
        """
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        hits: list[WorkspaceChunkHit] = []
        for row in rows:
            meta = json.loads(row["metadata_json"] or "{}")
            doc_meta = json.loads(row["doc_metadata_json"] or "{}")
            source_url = (
                None
                if row["storage_path"]
                else (meta.get("source_url") or doc_meta.get("source_url"))
            )
            # SQLite bm25() returns more negative values for stronger matches.
            score = round(max(0.0, -float(row["rank_score"])), 6)
            hits.append(
                WorkspaceChunkHit(
                    chunk_id=row["id"],
                    workspace_id=row["workspace_id"],
                    document_id=row["document_id"],
                    filename=row["filename"],
                    format=row["format"],
                    text=row["text"],
                    page=row["page"],
                    section=row["section"],
                    heading_path=row["heading_path"],
                    row_start=row["row_start"],
                    row_end=row["row_end"],
                    location_label=row["location_label"],
                    metadata=meta,
                    source_url=source_url,
                    score=score,
                )
            )
        return hits

    def get_chunks_by_ids(
        self,
        workspace_id: str,
        chunk_ids: Sequence[str],
    ) -> dict[str, WorkspaceChunkHit]:
        wid = validate_workspace_id(workspace_id)
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        sql = f"""
            SELECT
                c.id, c.workspace_id, c.document_id, c.text, c.page, c.section,
                c.heading_path, c.row_start, c.row_end, c.location_label, c.metadata_json,
                d.filename, d.format, d.storage_path, d.metadata_json AS doc_metadata_json
            FROM chunks c
            JOIN documents d ON d.id = c.document_id AND d.workspace_id = c.workspace_id
            WHERE c.workspace_id = ?
              AND d.status = 'ready'
              AND c.id IN ({placeholders})
        """
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, [wid, *chunk_ids]).fetchall()
        result: dict[str, WorkspaceChunkHit] = {}
        for row in rows:
            meta = json.loads(row["metadata_json"] or "{}")
            doc_meta = json.loads(row["doc_metadata_json"] or "{}")
            result[row["id"]] = WorkspaceChunkHit(
                chunk_id=row["id"],
                workspace_id=row["workspace_id"],
                document_id=row["document_id"],
                filename=row["filename"],
                format=row["format"],
                text=row["text"],
                page=row["page"],
                section=row["section"],
                heading_path=row["heading_path"],
                row_start=row["row_start"],
                row_end=row["row_end"],
                location_label=row["location_label"],
                metadata=meta,
                source_url=None
                if row["storage_path"]
                else (meta.get("source_url") or doc_meta.get("source_url")),
                score=0.0,
            )
        return result

    def list_document_chunks(
        self,
        workspace_id: str,
        document_id: str,
        *,
        page: int | None = None,
        section: str | None = None,
        row: int | None = None,
    ) -> list[dict[str, Any]]:
        wid = validate_workspace_id(workspace_id)
        clauses = ["workspace_id = ?", "document_id = ?"]
        params: list[Any] = [wid, document_id]
        if page is not None:
            clauses.append("page = ?")
            params.append(page)
        if section is not None:
            clauses.append(
                "(LOWER(COALESCE(section, '')) = LOWER(?) OR LOWER(COALESCE(heading_path, '')) LIKE LOWER(?))"
            )
            params.extend([section, f"%{section}%"])
        if row is not None:
            clauses.append(
                "row_start IS NOT NULL AND row_end IS NOT NULL AND ? BETWEEN row_start AND row_end"
            )
            params.append(row)
        sql = f"""
            SELECT id, ord, text, page, section, heading_path, row_start, row_end, location_label, metadata_json
            FROM chunks
            WHERE {" AND ".join(clauses)}
            ORDER BY ord ASC
        """
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            {
                "id": r["id"],
                "ord": r["ord"],
                "text": r["text"],
                "page": r["page"],
                "section": r["section"],
                "heading_path": r["heading_path"],
                "row_start": r["row_start"],
                "row_end": r["row_end"],
                "location_label": r["location_label"],
                "metadata": json.loads(r["metadata_json"] or "{}"),
            }
            for r in rows
        ]

    def list_tables(
        self,
        workspace_id: str,
        *,
        document_ids: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        wid = validate_workspace_id(workspace_id)
        if document_ids is not None and len(document_ids) == 0:
            return []
        params: list[Any] = [wid]
        doc_sql = ""
        if document_ids is not None:
            placeholders = ",".join("?" for _ in document_ids)
            doc_sql = f" AND ts.document_id IN ({placeholders})"
            params.extend(document_ids)
        sql = f"""
            SELECT ts.document_id, ts.columns_json, ts.numeric_columns_json,
                   ts.row_count, ts.header_row, d.filename
            FROM table_schemas ts
            JOIN documents d ON d.id = ts.document_id AND d.workspace_id = ts.workspace_id
            WHERE ts.workspace_id = ? AND d.status = 'ready' {doc_sql}
            ORDER BY d.filename ASC
        """
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            {
                "document_id": r["document_id"],
                "filename": r["filename"],
                "columns": json.loads(r["columns_json"]),
                "numeric_columns": json.loads(r["numeric_columns_json"]),
                "row_count": int(r["row_count"]),
                "header_row": int(r["header_row"]),
            }
            for r in rows
        ]

    def get_table_schema(self, workspace_id: str, document_id: str) -> dict[str, Any] | None:
        tables = self.list_tables(workspace_id, document_ids=[document_id])
        return tables[0] if tables else None

    def get_table_rows(
        self,
        workspace_id: str,
        document_id: str,
        *,
        row_start: int | None = None,
        row_end: int | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        wid = validate_workspace_id(workspace_id)
        clauses = ["workspace_id = ?", "document_id = ?"]
        params: list[Any] = [wid, document_id]
        if row_start is not None:
            clauses.append("row_number >= ?")
            params.append(row_start)
        if row_end is not None:
            clauses.append("row_number <= ?")
            params.append(row_end)
        limit_sql = ""
        if limit is not None:
            limit_sql = " LIMIT ?"
            params.append(max(1, limit))
        sql = f"""
            SELECT row_number, data_json
            FROM table_rows
            WHERE {" AND ".join(clauses)}
            ORDER BY row_number ASC
            {limit_sql}
        """
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            {"row_number": int(r["row_number"]), "data": json.loads(r["data_json"])} for r in rows
        ]

    # ------------------------------------------------------------------
    # Ephemeral sandbox sessions & rate limits
    # ------------------------------------------------------------------

    def upsert_sandbox_session(
        self,
        workspace_id: str,
        name: str,
        ttl_seconds: int,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Create or touch a non-sample sandbox workspace and refresh its expiry timestamp."""
        wid = validate_workspace_id(workspace_id)
        display_name = (name or "Temporary Sandbox").strip()[:120]
        current = now.astimezone(timezone.utc) if now is not None else datetime.now(timezone.utc)
        now_iso = current.isoformat()
        expires_iso = (current + timedelta(seconds=ttl_seconds)).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO workspaces (id, name, is_sample, created_at)
                VALUES (?, ?, 0, ?)
                """,
                (wid, display_name, now_iso),
            )
            conn.execute(
                """
                INSERT INTO sandbox_sessions (workspace_id, created_at, last_seen_at, expires_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(workspace_id) DO UPDATE SET
                    last_seen_at = excluded.last_seen_at,
                    expires_at = excluded.expires_at
                """,
                (wid, now_iso, now_iso, expires_iso),
            )
            row = conn.execute(
                "SELECT workspace_id, created_at, last_seen_at, expires_at "
                "FROM sandbox_sessions WHERE workspace_id = ?",
                (wid,),
            ).fetchone()
            assert row is not None
            return {
                "workspace_id": row["workspace_id"],
                "created_at": row["created_at"],
                "last_seen_at": row["last_seen_at"],
                "expires_at": row["expires_at"],
            }

    def get_sandbox_session(self, workspace_id: str) -> dict[str, Any] | None:
        """Fetch sandbox session metadata for a workspace, or None if not registered."""
        wid = validate_workspace_id(workspace_id)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT workspace_id, created_at, last_seen_at, expires_at "
                "FROM sandbox_sessions WHERE workspace_id = ?",
                (wid,),
            ).fetchone()
            if row is None:
                return None
            return {
                "workspace_id": row["workspace_id"],
                "created_at": row["created_at"],
                "last_seen_at": row["last_seen_at"],
                "expires_at": row["expires_at"],
            }

    def list_expired_sandbox_ids(self, now_iso: str | None = None) -> list[str]:
        """Return workspace IDs whose sandbox session has expired at or before now_iso."""
        if now_iso is not None:
            cutoff = datetime.fromisoformat(now_iso).astimezone(timezone.utc).isoformat()
        else:
            cutoff = utc_now_iso()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT workspace_id
                FROM sandbox_sessions
                WHERE expires_at <= ?
                ORDER BY expires_at ASC
                """,
                (cutoff,),
            ).fetchall()
            return [str(row["workspace_id"]) for row in rows]

    def delete_sandbox_workspace(self, workspace_id: str) -> list[str]:
        """Delete a sandbox workspace, its FTS rows, and cascaded data; return file paths."""
        wid = validate_workspace_id(workspace_id)
        with self._lock, self._connect() as conn:
            path_rows = conn.execute(
                "SELECT storage_path FROM documents WHERE workspace_id = ? AND storage_path IS NOT NULL",
                (wid,),
            ).fetchall()
            storage_paths = [str(row["storage_path"]) for row in path_rows if row["storage_path"]]
            # FTS5 virtual tables do not honor ON DELETE CASCADE.
            conn.execute("DELETE FROM chunks_fts WHERE workspace_id = ?", (wid,))
            conn.execute("DELETE FROM workspaces WHERE id = ?", (wid,))
            return storage_paths

    def _row_to_conversation(self, row: sqlite3.Row, *, message_count: int = 0) -> dict[str, Any]:
        return {
            "id": row["id"],
            "workspace_id": row["workspace_id"],
            "title": row["title"],
            "selected_document_ids": json.loads(row["selected_document_ids_json"] or "[]"),
            "message_count": int(message_count),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def _row_to_conversation_message(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "conversation_id": row["conversation_id"],
            "workspace_id": row["workspace_id"],
            "ord": int(row["ord"]),
            "question": row["question"],
            "answer": row["answer"],
            "answer_model": row["answer_model"],
            "answer_provider": row["answer_provider"],
            "answer_mode": row["answer_mode"],
            "abstained": bool(row["abstained"]),
            "document_ids": json.loads(row["document_ids_json"] or "[]"),
            "citations": json.loads(row["citations_json"] or "[]"),
            "tools": json.loads(row["tools_json"] or "[]"),
            "created_at": row["created_at"],
        }

    def list_conversations(self, workspace_id: str) -> list[dict[str, Any]]:
        """List saved conversations for a workspace ordered by most recently updated."""
        wid = validate_workspace_id(workspace_id)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*, COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN conversation_messages m
                    ON m.conversation_id = c.id AND m.workspace_id = c.workspace_id
                WHERE c.workspace_id = ?
                GROUP BY c.id
                ORDER BY c.updated_at DESC, c.rowid DESC
                """,
                (wid,),
            ).fetchall()
            return [
                self._row_to_conversation(row, message_count=int(row["message_count"]))
                for row in rows
            ]

    def get_conversation_workspace(self, conversation_id: str) -> str | None:
        """Return the owning workspace ID for a conversation, or None if absent."""
        cid = validate_conversation_id(conversation_id)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT workspace_id FROM conversations WHERE id = ?",
                (cid,),
            ).fetchone()
            return str(row["workspace_id"]) if row is not None else None

    def get_conversation(self, workspace_id: str, conversation_id: str) -> dict[str, Any] | None:
        """Return a workspace-owned conversation with ordered messages, or None."""
        wid = validate_workspace_id(workspace_id)
        cid = validate_conversation_id(conversation_id)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE id = ? AND workspace_id = ?",
                (cid, wid),
            ).fetchone()
            if row is None:
                return None
            msg_rows = conn.execute(
                """
                SELECT * FROM conversation_messages
                WHERE conversation_id = ? AND workspace_id = ?
                ORDER BY ord ASC, rowid ASC
                """,
                (cid, wid),
            ).fetchall()
            messages = [self._row_to_conversation_message(r) for r in msg_rows]
            conv = self._row_to_conversation(row, message_count=len(messages))
            conv["messages"] = messages
            return conv

    def create_conversation(
        self,
        workspace_id: str,
        *,
        title: str | None = None,
        selected_document_ids: Sequence[str] | None = None,
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a conversation in workspace_id without overwriting cross-workspace IDs."""
        wid = validate_workspace_id(workspace_id)
        cid = (
            validate_conversation_id(conversation_id)
            if conversation_id is not None
            else uuid.uuid4().hex
        )
        normalized_title = _normalize_conversation_title(title, fallback="New chat")
        docs_json = json.dumps(_normalize_document_ids(selected_document_ids), ensure_ascii=False)
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT workspace_id FROM conversations WHERE id = ?",
                (cid,),
            ).fetchone()
            if existing is not None:
                if existing["workspace_id"] != wid:
                    raise ConversationScopeError("Conversation belongs to another workspace.")
                raise ValueError("Conversation already exists.")
            conn.execute(
                """
                INSERT OR IGNORE INTO workspaces (id, name, is_sample, created_at)
                VALUES (?, ?, 0, ?)
                """,
                (wid, wid.replace("-", " ").title()[:120], now),
            )
            conn.execute(
                """
                INSERT INTO conversations (
                    id, workspace_id, title, selected_document_ids_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (cid, wid, normalized_title, docs_json, now, now),
            )
            row = conn.execute(
                "SELECT * FROM conversations WHERE id = ? AND workspace_id = ?",
                (cid, wid),
            ).fetchone()
            assert row is not None
            return self._row_to_conversation(row, message_count=0)

    def update_conversation(
        self,
        workspace_id: str,
        conversation_id: str,
        *,
        title: str | None = None,
        selected_document_ids: Sequence[str] | None = None,
    ) -> dict[str, Any] | None:
        """Update a conversation's title and/or selected document scope."""
        wid = validate_workspace_id(workspace_id)
        cid = validate_conversation_id(conversation_id)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE id = ? AND workspace_id = ?",
                (cid, wid),
            ).fetchone()
            if row is None:
                return None
            next_title = row["title"]
            if title is not None:
                collapsed = re.sub(r"\s+", " ", title).strip()
                if not collapsed:
                    raise ValueError("Conversation title must not be empty.")
                next_title = collapsed[:_MAX_CONVERSATION_TITLE_CHARS]
            next_docs_json = (
                json.dumps(_normalize_document_ids(selected_document_ids), ensure_ascii=False)
                if selected_document_ids is not None
                else row["selected_document_ids_json"]
            )
            now = utc_now_iso()
            conn.execute(
                """
                UPDATE conversations
                SET title = ?, selected_document_ids_json = ?, updated_at = ?
                WHERE id = ? AND workspace_id = ?
                """,
                (next_title, next_docs_json, now, cid, wid),
            )
            updated = conn.execute(
                "SELECT * FROM conversations WHERE id = ? AND workspace_id = ?",
                (cid, wid),
            ).fetchone()
            assert updated is not None
            count_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM conversation_messages WHERE conversation_id = ? AND workspace_id = ?",
                (cid, wid),
            ).fetchone()
            return self._row_to_conversation(
                updated, message_count=int(count_row["cnt"]) if count_row else 0
            )

    def reserve_conversation_turn(self, workspace_id: str, conversation_id: str) -> str:
        """Register a pending turn without creating a visible conversation.

        A delete/wipe atomically invalidates scoped reservations. Expiration
        bounds cleanup after process failure and exceeds any chat deadline.
        """
        wid = validate_workspace_id(workspace_id)
        cid = validate_conversation_id(conversation_id)
        token = uuid.uuid4().hex
        now = time.time()
        with self._lock, self._connect() as conn:
            # Acquire SQLite's write lock before checking scope, even across store instances.
            conn.execute("DELETE FROM conversation_turn_reservations WHERE expires_at <= ?", (now,))
            if conn.execute("SELECT 1 FROM workspaces WHERE id = ?", (wid,)).fetchone() is None:
                raise ConversationScopeError("Workspace not found.")
            if (
                conn.execute(
                    "SELECT 1 FROM conversations WHERE id = ? AND workspace_id != ?",
                    (cid, wid),
                ).fetchone()
                is not None
                or conn.execute(
                    "SELECT 1 FROM conversation_turn_reservations WHERE conversation_id = ? AND workspace_id != ?",
                    (cid, wid),
                ).fetchone()
                is not None
            ):
                raise ConversationScopeError("Conversation belongs to another workspace.")
            conn.execute(
                "INSERT INTO conversation_turn_reservations (token, conversation_id, workspace_id, expires_at) VALUES (?, ?, ?, ?)",
                (token, cid, wid, now + _CONVERSATION_RESERVATION_TTL_SECONDS),
            )
        return token

    def release_conversation_turn(self, token: str) -> None:
        """Discard a completed, failed, or canceled turn's reservation."""
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM conversation_turn_reservations WHERE token = ?", (token,))

    def delete_conversation(self, workspace_id: str, conversation_id: str) -> bool:
        """Delete a workspace-owned conversation and its cascaded messages."""
        wid = validate_workspace_id(workspace_id)
        cid = validate_conversation_id(conversation_id)
        with self._lock, self._connect() as conn:
            pending = conn.execute(
                "DELETE FROM conversation_turn_reservations WHERE conversation_id = ? AND workspace_id = ?",
                (cid, wid),
            )
            cur = conn.execute(
                "DELETE FROM conversations WHERE id = ? AND workspace_id = ?",
                (cid, wid),
            )
            return cur.rowcount > 0 or pending.rowcount > 0

    def append_conversation_turn(
        self,
        workspace_id: str,
        conversation_id: str,
        *,
        question: str,
        answer_event: Any,
        document_ids: Sequence[str] | None = None,
        default_title: str | None = None,
        reservation: str | None = None,
    ) -> dict[str, Any]:
        """Persist a completed turn, consuming its reservation atomically if provided."""
        wid = validate_workspace_id(workspace_id)
        cid = validate_conversation_id(conversation_id)
        if hasattr(answer_event, "model_dump"):
            payload = answer_event.model_dump(mode="json")
        elif isinstance(answer_event, dict):
            payload = dict(answer_event)
        else:
            raise TypeError("answer_event must be a mapping or Pydantic model")

        norm_docs = _normalize_document_ids(document_ids) if document_ids is not None else None
        msg_docs_json = json.dumps(norm_docs or [], ensure_ascii=False)
        citations_json = json.dumps(payload.get("citations") or [], ensure_ascii=False)
        tools_json = json.dumps(payload.get("tools") or [], ensure_ascii=False)
        answer_text = str(payload.get("answer") or "")
        answer_model = payload.get("answer_model")
        answer_provider = payload.get("answer_provider")
        answer_mode = payload.get("answer_mode")
        abstained = 1 if payload.get("abstained") else 0
        now = utc_now_iso()
        msg_id = uuid.uuid4().hex

        with self._lock, self._connect() as conn:
            if reservation is not None:
                consumed = conn.execute(
                    """DELETE FROM conversation_turn_reservations
                    WHERE token = ? AND conversation_id = ? AND workspace_id = ? AND expires_at > ?""",
                    (reservation, cid, wid, time.time()),
                )
                if consumed.rowcount != 1:
                    raise ConversationScopeError("Conversation not found.")
            existing = conn.execute(
                "SELECT * FROM conversations WHERE id = ?",
                (cid,),
            ).fetchone()
            if existing is not None:
                if existing["workspace_id"] != wid:
                    raise ConversationScopeError("Conversation belongs to another workspace.")
                if norm_docs is not None:
                    conn.execute(
                        """
                        UPDATE conversations
                        SET selected_document_ids_json = ?, updated_at = ?
                        WHERE id = ? AND workspace_id = ?
                        """,
                        (json.dumps(norm_docs, ensure_ascii=False), now, cid, wid),
                    )
                else:
                    conn.execute(
                        "UPDATE conversations SET updated_at = ? WHERE id = ? AND workspace_id = ?",
                        (now, cid, wid),
                    )
            else:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO workspaces (id, name, is_sample, created_at)
                    VALUES (?, ?, 0, ?)
                    """,
                    (wid, wid.replace("-", " ").title()[:120], now),
                )
                title = _normalize_conversation_title(
                    default_title if default_title is not None else question,
                    fallback="New chat",
                )
                conn.execute(
                    """
                    INSERT INTO conversations (
                        id, workspace_id, title, selected_document_ids_json, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (cid, wid, title, msg_docs_json, now, now),
                )

            ord_row = conn.execute(
                "SELECT COALESCE(MAX(ord), 0) + 1 AS next_ord FROM conversation_messages WHERE conversation_id = ?",
                (cid,),
            ).fetchone()
            next_ord = int(ord_row["next_ord"]) if ord_row is not None else 1
            conn.execute(
                """
                INSERT INTO conversation_messages (
                    id, conversation_id, workspace_id, ord, question, answer,
                    answer_model, answer_provider, answer_mode, abstained,
                    document_ids_json, citations_json, tools_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    cid,
                    wid,
                    next_ord,
                    question.strip(),
                    answer_text,
                    answer_model,
                    answer_provider,
                    answer_mode,
                    abstained,
                    msg_docs_json,
                    citations_json,
                    tools_json,
                    now,
                ),
            )
            msg_row = conn.execute(
                "SELECT * FROM conversation_messages WHERE id = ?",
                (msg_id,),
            ).fetchone()
            assert msg_row is not None
            return self._row_to_conversation_message(msg_row)

    def delete_workspace_conversations(self, workspace_id: str) -> int:
        """Delete all conversations and cascaded messages for a workspace."""
        wid = validate_workspace_id(workspace_id)
        with self._lock, self._connect() as conn:
            conn.execute(
                "DELETE FROM conversation_turn_reservations WHERE workspace_id = ?", (wid,)
            )
            cur = conn.execute(
                "DELETE FROM conversations WHERE workspace_id = ?",
                (wid,),
            )
            return cur.rowcount

    def consume_rate_limit(
        self,
        bucket_key: str,
        *,
        limit: int,
        window_seconds: int,
        now: float | None = None,
    ) -> tuple[bool, int]:
        """Atomically consume one token from a fixed-window bucket.

        Returns ``(allowed, retry_after_seconds)``.
        """
        current = float(now) if now is not None else time.time()
        prune_before = current - max(window_seconds, 3600)
        with self._lock, self._connect() as conn:
            # Prune expired buckets opportunistically and acquire the write lock first.
            conn.execute("DELETE FROM rate_limits WHERE window_start <= ?", (prune_before,))
            row = conn.execute(
                "SELECT window_start, count FROM rate_limits WHERE bucket_key = ?",
                (bucket_key,),
            ).fetchone()
            if row is None or (current - float(row["window_start"])) >= window_seconds:
                if limit <= 0:
                    return False, max(1, int(window_seconds))
                conn.execute(
                    """
                    INSERT INTO rate_limits (bucket_key, window_start, count)
                    VALUES (?, ?, 1)
                    ON CONFLICT(bucket_key) DO UPDATE SET
                        window_start = excluded.window_start,
                        count = 1
                    """,
                    (bucket_key, current),
                )
                return True, 0

            window_start = float(row["window_start"])
            count = int(row["count"])
            if count >= limit:
                retry_after = max(1, int(math.ceil((window_start + window_seconds) - current)))
                return False, retry_after

            conn.execute(
                "UPDATE rate_limits SET count = count + 1 WHERE bucket_key = ?",
                (bucket_key,),
            )
            return True, 0
