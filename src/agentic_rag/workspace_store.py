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


def validate_workspace_id(workspace_id: str) -> str:
    """Validate a workspace identifier safe for paths and SQL filters."""
    candidate = workspace_id.strip().lower()
    if not _WORKSPACE_ID_RE.fullmatch(candidate):
        raise ValueError("workspace_id must match ^[a-z0-9][a-z0-9_-]{0,63}$")
    return candidate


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
                CREATE TABLE IF NOT EXISTS workspaces (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    is_sample INTEGER NOT NULL DEFAULT 0,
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
                """
            )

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
    ) -> dict[str, Any]:
        wid = validate_workspace_id(workspace_id)
        display_name = (name or wid.replace("-", " ").title()).strip()[:120]
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO workspaces (id, name, is_sample, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (wid, display_name, 1 if is_sample else 0, now),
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
                "INSERT INTO workspaces (id, name, is_sample, created_at) VALUES (?, ?, 0, ?)",
                (candidate, display_name, now),
            )
            row = conn.execute("SELECT * FROM workspaces WHERE id = ?", (candidate,)).fetchone()
            assert row is not None
            return self._row_to_workspace(row)

    def list_workspaces(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT w.*, COUNT(d.id) AS document_count
                FROM workspaces w
                LEFT JOIN documents d ON d.workspace_id = w.id
                GROUP BY w.id
                ORDER BY w.is_sample ASC, w.created_at ASC
                """
            ).fetchall()
            result = []
            for row in rows:
                item = self._row_to_workspace(row)
                item["document_count"] = int(row["document_count"])
                result.append(item)
            return result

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
