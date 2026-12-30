"""FastAPI application entrypoint exposing workspace, document, preview, and chat APIs."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import re
import threading
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from agentic_rag.agent import FinancialAgent, Searcher, load_searcher
from agentic_rag.config import Settings, get_settings
from agentic_rag.finance import FinancialRepository, build_financial_repository
from agentic_rag.history import record_turn
from agentic_rag.indexer import QdrantWorkspaceIndex, WorkspaceIndexer
from agentic_rag.models import (
    AnswerEvent,
    ChatRequest,
    ErrorEvent,
    HealthResponse,
    ProviderStatusEvent,
    StatusEvent,
)
from agentic_rag.parsers import UnsupportedFormatError
from agentic_rag.providers import (
    ChatDeadlineExceeded,
    FallbackProvider,
    LLMProvider,
    ProviderError,
    UnverifiedAnswerError,
    build_provider,
    describe_active_model,
    describe_active_provider,
    describe_fallback_providers,
    describe_provider_profiles,
)
from agentic_rag.samples import (
    HARBORDESK_SAMPLE_COLLECTION,
    HARBORDESK_SAMPLE_NAME,
    READONLY_SAMPLE_WORKSPACE_ID,
    SAMPLE_COLLECTION,
    build_harbordesk_sample_store,
    harbordesk_sample_files,
    load_microsoft_sample_into_workspace,
)
from agentic_rag.sandbox import SANDBOX_WORKSPACE_NAME, SandboxManager
from agentic_rag.sandbox_blob import (
    Budget,
    Objects,
    PrivateBlob,
    QuotaExceeded,
    unavailable,
)
from agentic_rag.sandbox_snapshot import HostedSandboxMiddleware
from agentic_rag.sandbox_snapshot import current as current_snapshot
from agentic_rag.semantic_vectors import MODEL as BUNDLED_EMBEDDING_MODEL
from agentic_rag.table_tools import WorkspaceTableEngine
from agentic_rag.workspace_agent import WorkspaceAgent, WorkspaceInputError
from agentic_rag.workspace_retrieval import WorkspaceSearcher
from agentic_rag.workspace_store import WorkspaceStore, validate_workspace_id

logger = logging.getLogger(__name__)

_DONE = object()
_UNSET = object()
_SSE_HEARTBEAT_SECONDS = 10.0
_PROVIDER_CLOSE_TIMEOUT_SECONDS = 2.0
_CHAT_TIMEOUT_MESSAGE = (
    "The chat reached its time limit before a verified answer was ready. Please retry."
)

_ACCEPTED_FORMATS = [".pdf", ".docx", ".md", ".markdown", ".txt", ".csv"]
_PREVIEW_TABLE_WINDOW = 60
_PREVIEW_MAX_BLOCKS = 80

_ALLOWED_DEMO_MEDIA_TYPES: dict[str, str] = {
    ".csv": "text/csv; charset=utf-8",
    ".pdf": "application/pdf",
}


class CreateWorkspaceRequest(BaseModel):
    """Request body accepted by POST /api/workspaces."""

    name: str = Field(..., min_length=1, max_length=120)


class DocumentPreviewRequest(BaseModel):
    """Private excerpt and heading selectors travel in a body, never a URL."""

    page: int | None = Field(default=None, ge=1)
    section: str | None = Field(default=None, max_length=300)
    row: int | None = Field(default=None, ge=1)
    row_end: int | None = Field(default=None, ge=1)
    excerpt: str | None = Field(default=None, max_length=1000)
    chunk_id: str | None = Field(default=None, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")


def format_sse_event(event: str, payload: BaseModel | dict[str, Any]) -> str:
    """Serialize a named SSE event frame with JSON data."""
    data = payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _public_doc(doc: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a document dict without internal filesystem paths."""
    cleaned = dict(doc)
    cleaned.pop("storage_path", None)
    return cleaned


def _parse_workspace_id(raw_workspace_id: str) -> str:
    try:
        return validate_workspace_id(raw_workspace_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _is_sandbox_mode(cfg: Settings) -> bool:
    return (
        not cfg.effective_uploads_enabled
        and cfg.effective_sandbox_mode
        and cfg.sandbox_storage_available
    )


def _require_uploads_enabled(cfg: Settings) -> None:
    if not cfg.effective_uploads_enabled:
        raise HTTPException(
            status_code=403,
            detail="Document uploads and workspace mutations are disabled in read-only demo mode.",
        )


def _is_hosted_demo(cfg: Settings) -> bool:
    return not cfg.effective_uploads_enabled or os.environ.get("VERCEL") == "1"


def _require_writable_workspace(cfg: Settings, workspace_id: str) -> None:
    if _is_hosted_demo(cfg) and workspace_id == READONLY_SAMPLE_WORKSPACE_ID:
        raise HTTPException(status_code=403, detail="Sample workspace is read-only.")


def _reconstruct_markdown_from_chunks(filename: str, chunks: list[dict[str, Any]]) -> str:
    lines = [f"# {filename}", ""]
    for chunk in chunks:
        heading = chunk.get("heading_path") or chunk.get("section")
        if heading:
            lines.append(f"## {heading}")
            lines.append("")
        lines.append(str(chunk.get("text") or "").strip())
        url = (chunk.get("metadata") or {}).get("source_url")
        if url:
            lines.append("")
            lines.append(f"Source: {url}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _build_document_preview(
    *,
    store: WorkspaceStore,
    workspace_id: str,
    doc: dict[str, Any],
    page: int | None = None,
    section: str | None = None,
    row: int | None = None,
    row_end: int | None = None,
    excerpt: str | None = None,
    chunk_id: str | None = None,
) -> dict[str, Any]:
    pub = _public_doc(doc)
    doc_id = doc["id"]
    doc_format = doc["format"]
    base_content_url = f"/api/workspaces/{workspace_id}/documents/{doc_id}/content"
    # Only internal legacy sample records may reference external source assets.
    # Uploaded originals always retain their workspace-scoped citation links.
    stored_original = bool(doc.get("storage_path"))
    doc_source_url = None if stored_original else (doc.get("metadata") or {}).get("source_url")

    chunks = store.list_document_chunks(workspace_id, doc_id)
    if chunk_id is not None:
        located = next((chunk for chunk in chunks if chunk["id"] == chunk_id), None)
        if located is None:
            raise HTTPException(404, "Citation location not found.")
        if doc_format == "csv":
            row, row_end = located["row_start"], located["row_end"]

    schema = store.get_table_schema(workspace_id, doc_id) if doc_format == "csv" else None
    if schema is not None:
        columns: list[str] = schema["columns"]
        effective_row_end = (
            row_end if (row is not None and row_end is not None and row_end >= row) else row
        )
        if row is not None:
            range_end = effective_row_end if effective_row_end is not None else row
            range_center = (row + range_end) // 2
            win_start = max(2, range_center - (_PREVIEW_TABLE_WINDOW // 2 - 1))
            win_end = win_start + _PREVIEW_TABLE_WINDOW - 1
            rows = store.get_table_rows(
                workspace_id,
                doc_id,
                row_start=win_start,
                row_end=win_end,
                limit=_PREVIEW_TABLE_WINDOW,
            )
            if not rows:
                rows = store.get_table_rows(workspace_id, doc_id, limit=_PREVIEW_TABLE_WINDOW)
        else:
            rows = store.get_table_rows(workspace_id, doc_id, limit=_PREVIEW_TABLE_WINDOW)

        matched_start: int | None = None
        matched_end: int | None = None
        matched_chunk_url: str | None = None
        excerpt_norm = (excerpt or "").strip().lower()
        for chunk in chunks:
            r_start = chunk.get("row_start")
            r_end = chunk.get("row_end")
            if row is not None and r_start is not None and r_end is not None:
                if r_start <= row <= r_end:
                    matched_start, matched_end = r_start, r_end
                    matched_chunk_url = (
                        None if stored_original else (chunk.get("metadata") or {}).get("source_url")
                    )
                    break
            if excerpt_norm and excerpt_norm in chunk["text"].lower():
                if r_start is not None and r_end is not None:
                    matched_start, matched_end = r_start, r_end
                matched_chunk_url = (
                    None if stored_original else (chunk.get("metadata") or {}).get("source_url")
                )
                break

        highlight_start = row if row is not None else matched_start
        highlight_end = effective_row_end if row is not None else matched_end
        table_rows = []
        for entry in rows:
            rn = entry["row_number"]
            data = entry["data"]
            is_hl = bool(
                highlight_start is not None
                and highlight_end is not None
                and highlight_start <= rn <= highlight_end
            )
            table_rows.append(
                {
                    "row_number": rn,
                    "values": [data.get(col, "") for col in columns],
                    "data": data,
                    "highlighted": is_hl,
                }
            )

        if row is not None and effective_row_end is not None:
            location_label = (
                f"Rows {row}-{effective_row_end}" if effective_row_end > row else f"Row {row}"
            )
        elif matched_start is not None and matched_end is not None:
            location_label = (
                f"Row {matched_start}"
                if matched_start == matched_end
                else f"Rows {matched_start}-{matched_end}"
            )
        else:
            location_label = f"{schema['row_count']} rows"

        content_url = matched_chunk_url or doc_source_url or base_content_url
        return {
            "document": pub,
            "location_label": location_label,
            "format": doc_format,
            "page": None,
            "section": None,
            "row_start": highlight_start,
            "row_end": highlight_end,
            "highlight_excerpt": excerpt,
            "blocks": [],
            "table": {
                "columns": columns,
                "numeric_columns": schema["numeric_columns"],
                "total_rows": schema["row_count"],
                "rows": table_rows,
            },
            "content_url": content_url,
        }

    excerpt_norm = (excerpt or "").strip().lower()
    section_norm = (section or "").strip().lower()
    matched_indices: list[int] = []
    for idx, chunk in enumerate(chunks):
        sec_val = (chunk.get("section") or "").lower()
        hp_val = (chunk.get("heading_path") or "").lower()
        is_match = (
            chunk["id"] == chunk_id
            if chunk_id is not None
            else bool(
                (page is not None and chunk.get("page") == page)
                or (section_norm and (section_norm == sec_val or section_norm in hp_val))
                or (excerpt_norm and excerpt_norm in chunk["text"].lower())
            )
        )
        if is_match:
            matched_indices.append(idx)

    if len(chunks) > _PREVIEW_MAX_BLOCKS:
        anchor = matched_indices[0] if matched_indices else 0
        start_idx = max(0, anchor - (_PREVIEW_MAX_BLOCKS // 2))
        end_idx = min(len(chunks), start_idx + _PREVIEW_MAX_BLOCKS)
        start_idx = max(0, end_idx - _PREVIEW_MAX_BLOCKS)
    else:
        start_idx = 0
        end_idx = len(chunks)

    matched_set = set(matched_indices)
    first_match = chunks[matched_indices[0]] if matched_indices else None
    blocks = []
    for idx in range(start_idx, end_idx):
        chunk = chunks[idx]
        meta = chunk.get("metadata") or {}
        blocks.append(
            {
                "id": chunk["id"],
                "text": chunk["text"],
                "page": chunk.get("page"),
                "section": chunk.get("section"),
                "heading": chunk.get("heading_path") or chunk.get("section"),
                "line_start": meta.get("line_start"),
                "line_end": meta.get("line_end"),
                "location_label": chunk.get("location_label") or "",
                "highlighted": idx in matched_set,
            }
        )

    matched_page = first_match.get("page") if first_match else page
    matched_section = (
        (first_match.get("heading_path") or first_match.get("section")) if first_match else section
    )
    if first_match and first_match.get("location_label"):
        location_label = first_match["location_label"]
    elif matched_page is not None:
        location_label = f"Page {matched_page}"
    elif matched_section:
        location_label = f"Section: {matched_section}"
    else:
        location_label = doc["filename"]

    chunk_source_url = (
        (first_match.get("metadata") or {}).get("source_url")
        if first_match and not stored_original
        else None
    )
    if chunk_source_url:
        content_url = chunk_source_url
    elif doc_source_url:
        content_url = (
            f"{doc_source_url}#page={matched_page}"
            if doc_format == "pdf" and matched_page is not None and "#page=" not in doc_source_url
            else doc_source_url
        )
    elif doc_format == "pdf" and matched_page is not None:
        content_url = f"{base_content_url}#page={matched_page}"
    else:
        content_url = base_content_url

    return {
        "document": pub,
        "location_label": location_label,
        "format": doc_format,
        "page": matched_page,
        "section": matched_section,
        "row_start": None,
        "row_end": None,
        "highlight_excerpt": excerpt,
        "blocks": blocks,
        "table": None,
        "content_url": content_url,
    }


def deployment_revision() -> str | None:
    """Public, non-sensitive identity for automated deployment verification."""
    candidate = os.getenv("VERCEL_GIT_COMMIT_SHA") or os.getenv("RAG_RELEASE_REVISION") or ""
    return candidate if re.fullmatch(r"[a-f0-9]{40}", candidate) else None


def create_app(
    *,
    settings: Settings | None = None,
    searcher: Searcher | None = None,
    finance_repo: FinancialRepository | None = None,
    provider: LLMProvider | None | object = _UNSET,
    agent: FinancialAgent | None = None,
    workspace_store: WorkspaceStore | None = None,
    qdrant_index: QdrantWorkspaceIndex | None = None,
    indexer: WorkspaceIndexer | None = None,
    workspace_searcher: WorkspaceSearcher | None = None,
    table_engine: WorkspaceTableEngine | None = None,
    workspace_agent: WorkspaceAgent | None = None,
    sandbox_manager: SandboxManager | None = None,
    sandbox_objects: Objects | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    active_settings = settings if settings is not None else get_settings()
    sample_store: WorkspaceStore | None = None
    sample_lock = threading.Lock()
    sample_load_lock = threading.Lock()

    @contextlib.asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        nonlocal sample_store
        try:
            yield
        finally:
            active_indexer: WorkspaceIndexer | None = app_instance.state.indexer
            if active_indexer is not None and app_instance.state._owns_indexer:
                active_indexer.stop()
            with sample_lock:
                if sample_store is not None:
                    sample_store.close()
                    sample_store = None

    fastapi_app = FastAPI(
        title="Agentic RAG API",
        version="0.1.0",
        lifespan=lifespan,
    )
    fastapi_app.state.settings = active_settings
    fastapi_app.state.searcher = searcher
    fastapi_app.state.finance_repo = finance_repo
    fastapi_app.state.provider = provider
    fastapi_app.state.agent = agent
    fastapi_app.state.workspace_store = workspace_store
    fastapi_app.state.qdrant_index = qdrant_index
    fastapi_app.state.indexer = indexer
    fastapi_app.state._owns_indexer = indexer is None
    fastapi_app.state.workspace_searcher = workspace_searcher
    fastapi_app.state.table_engine = table_engine
    fastapi_app.state.workspace_agent = workspace_agent
    fastapi_app.state.sandbox_manager = sandbox_manager

    hosted = os.environ.get("VERCEL") == "1" or sandbox_objects is not None
    if hosted:
        objects = sandbox_objects
        if objects is None and active_settings.durable_sandbox_configured:
            objects = PrivateBlob(active_settings.sandbox_blob_token or "")
        budget = (
            Budget(
                objects,
                active_settings.sandbox_chats_per_day,
                active_settings.sandbox_uploads_per_day,
                active_settings.sandbox_model_attempts_per_day,
            )
            if objects
            else None
        )
        fastapi_app.add_middleware(HostedSandboxMiddleware, settings=active_settings, budget=budget)

    def get_workspace_store() -> WorkspaceStore:
        snap = current_snapshot.get()
        if snap is not None and snap.store is not None:
            return snap.store
        store: WorkspaceStore | None = fastapi_app.state.workspace_store
        if store is None:
            cfg: Settings = fastapi_app.state.settings
            store = WorkspaceStore(cfg.resolved_workspace_db_path)
            fastapi_app.state.workspace_store = store
        return store

    def get_sample_store() -> WorkspaceStore:
        nonlocal sample_store
        with sample_lock:
            if sample_store is None:
                cfg: Settings = fastapi_app.state.settings
                sample_store = build_harbordesk_sample_store(cfg.sample_data_dir)
            return sample_store

    def get_qdrant_index() -> QdrantWorkspaceIndex:
        idx: QdrantWorkspaceIndex | None = fastapi_app.state.qdrant_index
        if idx is None:
            idx = QdrantWorkspaceIndex(fastapi_app.state.settings)
            fastapi_app.state.qdrant_index = idx
        return idx

    def get_indexer() -> WorkspaceIndexer:
        snap = current_snapshot.get()
        if snap is not None and snap.store is not None:
            return snap.indexer
        worker: WorkspaceIndexer | None = fastapi_app.state.indexer
        if worker is None:
            worker = WorkspaceIndexer(
                settings=fastapi_app.state.settings,
                store=get_workspace_store(),
                qdrant_index=get_qdrant_index(),
            )
            fastapi_app.state.indexer = worker
            fastapi_app.state._owns_indexer = True
        return worker

    def get_workspace_searcher() -> WorkspaceSearcher:
        snap = current_snapshot.get()
        if snap is not None and snap.store is not None:
            return snap.searcher
        ws_searcher: WorkspaceSearcher | None = fastapi_app.state.workspace_searcher
        if ws_searcher is None:
            ws_searcher = WorkspaceSearcher(
                store=get_workspace_store(),
                qdrant_index=get_qdrant_index(),
            )
            fastapi_app.state.workspace_searcher = ws_searcher
        return ws_searcher

    def get_table_engine() -> WorkspaceTableEngine:
        snap = current_snapshot.get()
        if snap is not None and snap.store is not None:
            return snap.tables
        engine: WorkspaceTableEngine | None = fastapi_app.state.table_engine
        if engine is None:
            engine = WorkspaceTableEngine(get_workspace_store())
            fastapi_app.state.table_engine = engine
        return engine

    def get_sandbox_manager() -> SandboxManager:
        manager: SandboxManager | None = fastapi_app.state.sandbox_manager
        if manager is None:
            manager = SandboxManager(
                settings=fastapi_app.state.settings,
                store=WorkspaceStore(":memory:") if hosted else get_workspace_store(),
            )
            fastapi_app.state.sandbox_manager = manager
        return manager

    async def prepare_sandbox(
        request: Request, target: str | None = None, *, mutate: bool = False, public: bool = False
    ) -> SandboxManager:
        manager = get_sandbox_manager()
        if not hosted:
            await asyncio.to_thread(manager.purge_expired, get_indexer())
            return manager
        snap = current_snapshot.get()
        if snap is None:
            raise unavailable()
        wid, _, _ = manager.resolve_or_mint_session(request)
        if not public and (target is None or target == wid):
            await asyncio.to_thread(snap.open, wid, mutate=mutate)
            return SandboxManager(settings=fastapi_app.state.settings, store=snap.store)
        return manager

    async def get_document_store(
        workspace_id: str, request: Request, *, not_found: str = "Document not found."
    ) -> WorkspaceStore:
        cfg: Settings = fastapi_app.state.settings
        if _is_hosted_demo(cfg) and workspace_id == READONLY_SAMPLE_WORKSPACE_ID:
            return await asyncio.to_thread(get_sample_store)
        if _is_sandbox_mode(cfg):
            manager = await prepare_sandbox(request, workspace_id)
            visitor_sb_id, _, _ = manager.resolve_or_mint_session(request)
            if workspace_id == visitor_sb_id:
                return manager.store
        elif cfg.effective_uploads_enabled:
            return get_workspace_store()
        raise HTTPException(status_code=404, detail=not_found)

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @fastapi_app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        cfg: Settings = fastapi_app.state.settings
        return HealthResponse(
            status="ok",
            retrieval_mode=cfg.retrieval_mode,
            orchestrator=cfg.orchestrator,
            provider=describe_active_provider(cfg),
        )

    @fastapi_app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        cfg: Settings = fastapi_app.state.settings
        sandbox_active = _is_sandbox_mode(cfg)
        return {
            "deployment_revision": deployment_revision(),
            "uploads_enabled": cfg.effective_uploads_enabled,
            "sandbox_mode": sandbox_active,
            "allow_uploads": cfg.effective_uploads_enabled or sandbox_active,
            "sample_enabled": bool(harbordesk_sample_files(cfg.sample_data_dir)),
            "retrieval_mode": cfg.retrieval_mode,  # Legacy financial route.
            "workspace_retrieval_mode": WorkspaceSearcher.retrieval_mode,
            "bundled_embedding_model": BUNDLED_EMBEDDING_MODEL,
            "provider": describe_active_provider(cfg),
            "provider_mode": cfg.llm_provider,
            "allow_extractive_fallback": cfg.allow_extractive_fallback,
            "model": describe_active_model(cfg),
            "fallback_providers": describe_fallback_providers(cfg),
            "provider_profiles": describe_provider_profiles(cfg),
            "max_upload_bytes": (
                cfg.sandbox_max_upload_bytes if sandbox_active else cfg.max_upload_bytes
            ),
            "sandbox_ttl_seconds": cfg.sandbox_ttl_seconds,
            "sandbox_max_docs": cfg.sandbox_max_docs,
            "sandbox_max_upload_bytes": cfg.sandbox_max_upload_bytes,
            "accepted_formats": list(_ACCEPTED_FORMATS),
        }

    @fastapi_app.get("/api/workspaces")
    async def list_workspaces(http_request: Request) -> Any:
        cfg: Settings = fastapi_app.state.settings
        sample_workspace = {
            "id": READONLY_SAMPLE_WORKSPACE_ID,
            "name": HARBORDESK_SAMPLE_NAME,
            "is_sample": True,
            "is_sandbox": False,
            "document_count": len(harbordesk_sample_files(cfg.sample_data_dir)),
            "created_at": "",
        }
        if _is_sandbox_mode(cfg):
            manager = await prepare_sandbox(http_request)
            visitor_sb_id, _, cookie_value = manager.resolve_or_mint_session(http_request)
            session = manager.store.upsert_sandbox_session(
                visitor_sb_id,
                SANDBOX_WORKSPACE_NAME,
                cfg.sandbox_ttl_seconds,
            )
            snap = current_snapshot.get()
            if snap is not None and snap.expiry is not None:
                session["expires_at"] = datetime.fromtimestamp(
                    snap.expiry, timezone.utc
                ).isoformat()
            sb_docs = manager.store.list_documents(visitor_sb_id)
            response = JSONResponse(
                content={
                    "workspaces": [
                        sample_workspace,
                        {
                            "id": visitor_sb_id,
                            "name": SANDBOX_WORKSPACE_NAME,
                            "is_sample": False,
                            "is_sandbox": True,
                            "document_count": len(sb_docs),
                            "created_at": session["created_at"],
                            "expires_at": session["expires_at"],
                            "max_docs": cfg.sandbox_max_docs,
                        },
                    ],
                    "default_workspace_id": READONLY_SAMPLE_WORKSPACE_ID,
                }
            )
            if cookie_value is not None or not hosted:
                manager.refresh_cookie(response, http_request, cookie_value)
            return response

        if not cfg.effective_uploads_enabled:
            return {
                "workspaces": [sample_workspace],
                "default_workspace_id": READONLY_SAMPLE_WORKSPACE_ID,
            }

        store = get_workspace_store()
        default_id = _parse_workspace_id(cfg.default_workspace_id)
        if not _is_hosted_demo(cfg) or default_id != READONLY_SAMPLE_WORKSPACE_ID:
            store.ensure_workspace(default_id)
        workspaces = store.list_workspaces()
        if _is_hosted_demo(cfg):
            workspaces = [
                sample_workspace,
                *(ws for ws in workspaces if ws["id"] != READONLY_SAMPLE_WORKSPACE_ID),
            ]
            default_id = READONLY_SAMPLE_WORKSPACE_ID
        return {"workspaces": workspaces, "default_workspace_id": default_id}

    @fastapi_app.post("/api/workspaces")
    async def create_workspace(body: CreateWorkspaceRequest) -> JSONResponse:
        cfg: Settings = fastapi_app.state.settings
        if _is_sandbox_mode(cfg):
            raise HTTPException(
                status_code=403,
                detail="Additional workspaces are disabled in sandbox mode; use your temporary sandbox.",
            )
        _require_uploads_enabled(cfg)
        store = get_workspace_store()
        try:
            reserved_ids = {READONLY_SAMPLE_WORKSPACE_ID} if _is_hosted_demo(cfg) else ()
            ws = store.create_workspace(body.name, reserved_ids=reserved_ids)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(
            status_code=201,
            content={"workspace": {**ws, "document_count": 0}},
        )

    @fastapi_app.post("/api/sandbox/reset")
    async def reset_sandbox(http_request: Request) -> JSONResponse:
        cfg: Settings = fastapi_app.state.settings
        if not _is_sandbox_mode(cfg):
            raise HTTPException(
                status_code=403,
                detail="Sandbox reset is only available in sandbox mode.",
            )
        manager = await prepare_sandbox(http_request, public=True)
        visitor_sb_id, _, cookie_value = manager.resolve_or_mint_session(http_request)
        snap = current_snapshot.get()
        if snap is not None:
            await asyncio.to_thread(snap.begin_reset, visitor_sb_id)
            if snap.previous is None:
                # Fence an in-flight first upload, without unbounded new tombstones.
                decision = await asyncio.to_thread(
                    manager.check_upload_rate, manager.client_ip_hash(http_request), visitor_sb_id
                )
                decision.require_allowed("upload")
        else:
            await asyncio.to_thread(manager.wipe_session, visitor_sb_id, get_indexer())
        response = JSONResponse(content={"reset": True, "workspace_id": visitor_sb_id})
        manager.refresh_cookie(response, http_request, cookie_value)
        return response

    @fastapi_app.post("/api/workspaces/{workspace_id}/samples/microsoft")
    async def load_microsoft_sample(workspace_id: str) -> dict[str, Any]:
        cfg: Settings = fastapi_app.state.settings
        if _is_sandbox_mode(cfg):
            raise HTTPException(
                status_code=403,
                detail="Sample workspace is already available in sandbox mode.",
            )
        _require_uploads_enabled(cfg)
        wid = _parse_workspace_id(workspace_id)
        _require_writable_workspace(cfg, wid)
        store = get_workspace_store()
        store.ensure_workspace(wid)
        docs = await asyncio.to_thread(
            load_microsoft_sample_into_workspace,
            store,
            wid,
            cfg.demo_data_dir,
        )
        return {
            "workspace_id": wid,
            "loaded": len(docs),
            "documents": [_public_doc(d) for d in docs],
        }

    @fastapi_app.post("/api/workspaces/{workspace_id}/samples/harbordesk")
    async def load_harbordesk_sample(workspace_id: str) -> dict[str, Any]:
        cfg: Settings = fastapi_app.state.settings
        _require_uploads_enabled(cfg)
        wid = _parse_workspace_id(workspace_id)
        _require_writable_workspace(cfg, wid)
        files = harbordesk_sample_files(cfg.sample_data_dir)
        if not files:
            raise HTTPException(status_code=404, detail="HarborDesk sample files not found.")
        worker = get_indexer()

        def index_sample() -> list[dict[str, Any]]:
            sample_files = [(path.name, path.read_bytes()) for path in files]
            if any(len(content) > cfg.max_upload_bytes for _, content in sample_files):
                raise HTTPException(
                    status_code=413,
                    detail=f"A sample file exceeds the maximum size of {cfg.max_upload_bytes} bytes.",
                )
            docs = []
            with sample_load_lock:
                for filename, content in sample_files:
                    doc, _ = worker.save_and_enqueue(
                        workspace_id=wid,
                        filename=filename,
                        content=content,
                        metadata={"sample_collection": HARBORDESK_SAMPLE_COLLECTION},
                        run_sync=True,
                    )
                    docs.append(_public_doc(doc))
            return docs

        docs = await asyncio.to_thread(index_sample)
        return {"workspace_id": wid, "loaded": len(docs), "documents": docs}

    @fastapi_app.get("/api/workspaces/{workspace_id}/documents")
    async def list_documents(workspace_id: str, http_request: Request) -> dict[str, Any]:
        wid = _parse_workspace_id(workspace_id)
        store = await get_document_store(wid, http_request, not_found="Workspace not found.")
        return {"documents": [_public_doc(d) for d in store.list_documents(wid)]}

    @fastapi_app.post("/api/workspaces/{workspace_id}/documents")
    async def upload_document(
        workspace_id: str,
        http_request: Request,
        file: UploadFile = File(...),
        metadata: str | None = Form(None),
    ) -> JSONResponse:
        cfg: Settings = fastapi_app.state.settings
        sandbox_active = _is_sandbox_mode(cfg)
        wid = _parse_workspace_id(workspace_id)
        _require_writable_workspace(cfg, wid)
        cookie_value: str | None = None
        manager: SandboxManager | None = None
        visitor_sb_id: str | None = None

        if sandbox_active:
            manager = await prepare_sandbox(http_request, wid, public=True)
            visitor_sb_id, _, cookie_value = manager.resolve_or_mint_session(http_request)
            if wid != visitor_sb_id:
                raise HTTPException(
                    status_code=403,
                    detail="You can only upload documents into your own temporary sandbox.",
                )
            ip_hash = manager.client_ip_hash(http_request)
            decision = await asyncio.to_thread(manager.check_upload_rate, ip_hash, visitor_sb_id)
            decision.require_allowed("upload")
        else:
            _require_uploads_enabled(cfg)

        parsed_metadata: dict[str, Any] | None = None
        if metadata is not None and metadata.strip():
            try:
                loaded_meta = json.loads(metadata)
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail="metadata must be valid JSON.") from exc
            if not isinstance(loaded_meta, dict):
                raise HTTPException(status_code=400, detail="metadata must be a JSON object.")
            # These provenance keys belong to the trusted internal sample loaders.
            parsed_metadata = {
                k: v for k, v in loaded_meta.items() if k not in {"source_url", "sample_collection"}
            }

        max_bytes = cfg.sandbox_max_upload_bytes if sandbox_active else cfg.max_upload_bytes
        try:
            content = await file.read(max_bytes + 1)
        finally:
            await file.close()

        if len(content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum size of {max_bytes} bytes.",
            )

        if sandbox_active and manager is not None and visitor_sb_id is not None:
            if hosted:
                manager = await prepare_sandbox(http_request, wid, mutate=True)
            digest = hashlib.sha256(content).hexdigest()
            existing_dup = manager.store.find_document_by_hash(visitor_sb_id, digest)
            if existing_dup is None:
                if len(manager.store.list_documents(visitor_sb_id)) >= cfg.sandbox_max_docs:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"Sandbox limit reached ({cfg.sandbox_max_docs} documents max). "
                            "Delete a document or reset your sandbox."
                        ),
                    )
            manager.store.upsert_sandbox_session(
                visitor_sb_id,
                SANDBOX_WORKSPACE_NAME,
                cfg.sandbox_ttl_seconds,
            )

        worker = get_indexer()
        try:
            doc, is_duplicate = await asyncio.to_thread(
                worker.save_and_enqueue,
                workspace_id=wid,
                filename=file.filename or "document.txt",
                content=content,
                metadata=parsed_metadata,
                run_sync=sandbox_active or (os.environ.get("VERCEL") == "1"),
            )
        except UnsupportedFormatError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        status_code = 200 if is_duplicate else 202
        response = JSONResponse(
            status_code=status_code,
            content={"document": _public_doc(doc), "duplicate": is_duplicate},
        )
        if sandbox_active and manager is not None:
            manager.refresh_cookie(response, http_request, cookie_value)
        return response

    @fastapi_app.get("/api/workspaces/{workspace_id}/documents/{document_id}")
    async def get_document(
        workspace_id: str,
        document_id: str,
        http_request: Request,
    ) -> dict[str, Any]:
        wid = _parse_workspace_id(workspace_id)
        store = await get_document_store(wid, http_request)
        doc = store.get_document(wid, document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"document": _public_doc(doc)}

    @fastapi_app.post("/api/workspaces/{workspace_id}/documents/{document_id}/retry")
    async def retry_document(
        workspace_id: str,
        document_id: str,
        http_request: Request,
    ) -> JSONResponse:
        cfg: Settings = fastapi_app.state.settings
        sandbox_active = _is_sandbox_mode(cfg)
        wid = _parse_workspace_id(workspace_id)
        _require_writable_workspace(cfg, wid)
        cookie_value: str | None = None
        manager: SandboxManager | None = None

        if sandbox_active:
            manager = await prepare_sandbox(http_request, wid, public=True)
            visitor_sb_id, _, cookie_value = manager.resolve_or_mint_session(http_request)
            if wid != visitor_sb_id:
                raise HTTPException(status_code=404, detail="Document not found.")
            ip_hash = manager.client_ip_hash(http_request)
            decision = await asyncio.to_thread(manager.check_upload_rate, ip_hash, visitor_sb_id)
            decision.require_allowed("upload")
            if hosted:
                manager = await prepare_sandbox(http_request, wid, mutate=True)
            manager.store.upsert_sandbox_session(
                visitor_sb_id,
                SANDBOX_WORKSPACE_NAME,
                cfg.sandbox_ttl_seconds,
            )
        else:
            _require_uploads_enabled(cfg)

        worker = get_indexer()
        doc = await asyncio.to_thread(
            worker.enqueue_retry,
            wid,
            document_id,
            run_sync=sandbox_active or (os.environ.get("VERCEL") == "1"),
        )
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        response = JSONResponse(status_code=202, content={"document": _public_doc(doc)})
        if sandbox_active and manager is not None:
            manager.refresh_cookie(response, http_request, cookie_value)
        return response

    @fastapi_app.delete("/api/workspaces/{workspace_id}/documents/{document_id}")
    async def delete_document(
        workspace_id: str,
        document_id: str,
        http_request: Request,
    ) -> JSONResponse:
        cfg: Settings = fastapi_app.state.settings
        wid = _parse_workspace_id(workspace_id)
        _require_writable_workspace(cfg, wid)
        manager: SandboxManager | None = None
        cookie_value: str | None = None
        if _is_sandbox_mode(cfg):
            manager = await prepare_sandbox(http_request, wid, mutate=True)
            visitor_sb_id, _, cookie_value = manager.resolve_or_mint_session(http_request)
            if wid != visitor_sb_id:
                raise HTTPException(status_code=404, detail="Document not found.")
        else:
            _require_uploads_enabled(cfg)

        worker = get_indexer()
        deleted = await asyncio.to_thread(worker.delete_document, wid, document_id)
        if deleted is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        response = JSONResponse(content={"deleted": True, "document_id": document_id})
        if manager is not None:
            manager.refresh_cookie(response, http_request, cookie_value)
        return response

    @fastapi_app.get("/api/workspaces/{workspace_id}/documents/{document_id}/content")
    async def get_document_content(
        workspace_id: str,
        document_id: str,
        http_request: Request,
    ) -> Any:
        cfg: Settings = fastapi_app.state.settings
        wid = _parse_workspace_id(workspace_id)
        sec_headers = {"X-Content-Type-Options": "nosniff", "Cache-Control": "private, no-store"}
        store = await get_document_store(wid, http_request)
        doc = store.get_document(wid, document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")

        storage_path = doc.get("storage_path")
        if storage_path:
            files_root = (
                cfg.sample_data_dir
                if _is_hosted_demo(cfg) and wid == READONLY_SAMPLE_WORKSPACE_ID
                else cfg.effective_storage_dir / "files"
            ).resolve()
            target = Path(storage_path).resolve()
            if not target.is_relative_to(files_root) or not target.is_file():
                raise HTTPException(status_code=404, detail="Stored file not found.")
            disposition = "attachment" if doc["format"] == "docx" else "inline"
            return FileResponse(
                path=target,
                media_type=doc["media_type"],
                filename=doc["filename"],
                content_disposition_type=disposition,
                headers=sec_headers,
            )

        if (doc.get("metadata") or {}).get("sample_collection") == SAMPLE_COLLECTION:
            if doc["format"] == "csv":
                base_dir = cfg.demo_data_dir.resolve()
                target = (base_dir / "financials.csv").resolve()
                if not target.is_relative_to(base_dir) or not target.is_file():
                    raise HTTPException(status_code=404, detail="Sample file not found.")
                return FileResponse(
                    path=target,
                    media_type="text/csv; charset=utf-8",
                    filename=doc["filename"],
                    content_disposition_type="inline",
                    headers=sec_headers,
                )
            chunks = store.list_document_chunks(wid, document_id)
            md_text = _reconstruct_markdown_from_chunks(doc["filename"], chunks)
            return PlainTextResponse(
                content=md_text,
                media_type="text/markdown; charset=utf-8",
                headers={
                    **sec_headers,
                    "Content-Disposition": f'inline; filename="{doc["filename"]}"',
                },
            )

        raise HTTPException(status_code=404, detail="Stored file not found.")

    async def preview_response(
        workspace_id: str,
        document_id: str,
        http_request: Request,
        selectors: DocumentPreviewRequest,
        *,
        legacy_get: bool = False,
    ) -> JSONResponse:
        wid = _parse_workspace_id(workspace_id)
        store = await get_document_store(wid, http_request)
        doc = store.get_document(wid, document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        if (
            legacy_get
            and _is_sandbox_mode(fastapi_app.state.settings)
            and wid.startswith("sb-")
            and (selectors.excerpt or selectors.section)
        ):
            raise HTTPException(400, "Private preview text must be sent in a POST body.")
        return JSONResponse(
            _build_document_preview(
                store=store, workspace_id=wid, doc=doc, **selectors.model_dump()
            ),
            headers={"Cache-Control": "private, no-store"},
        )

    @fastapi_app.get("/api/workspaces/{workspace_id}/documents/{document_id}/preview")
    async def get_document_preview(
        workspace_id: str,
        document_id: str,
        http_request: Request,
        page: int | None = Query(default=None, ge=1),
        section: str | None = Query(default=None, max_length=300),
        row: int | None = Query(default=None, ge=1),
        row_end: int | None = Query(default=None, ge=1),
        excerpt: str | None = Query(default=None, max_length=1000),
        chunk_id: str | None = Query(default=None, max_length=100, pattern=r"^[A-Za-z0-9_-]+$"),
    ) -> JSONResponse:
        return await preview_response(
            workspace_id,
            document_id,
            http_request,
            DocumentPreviewRequest(
                page=page,
                section=section,
                row=row,
                row_end=row_end,
                excerpt=excerpt,
                chunk_id=chunk_id,
            ),
            legacy_get=True,
        )

    @fastapi_app.post("/api/workspaces/{workspace_id}/documents/{document_id}/preview")
    async def post_document_preview(
        workspace_id: str,
        document_id: str,
        http_request: Request,
        selectors: DocumentPreviewRequest,
    ) -> JSONResponse:
        return await preview_response(workspace_id, document_id, http_request, selectors)

    @fastapi_app.get("/demo/financials.csv")
    async def get_demo_financials_csv() -> FileResponse:
        cfg: Settings = fastapi_app.state.settings
        base_dir = cfg.demo_data_dir.resolve()
        target = (base_dir / "financials.csv").resolve()
        if not target.is_relative_to(base_dir) or not target.is_file():
            raise HTTPException(status_code=404, detail="financials.csv not found")
        return FileResponse(
            path=target,
            media_type="text/csv; charset=utf-8",
            filename="financials.csv",
        )

    @fastapi_app.get("/demo/{asset_path:path}")
    async def get_demo_asset(asset_path: str) -> FileResponse:
        cfg: Settings = fastapi_app.state.settings
        base_dir = cfg.demo_data_dir.resolve()
        target = (base_dir / asset_path).resolve()
        if not target.is_relative_to(base_dir) or not target.is_file():
            raise HTTPException(status_code=404, detail="Demo asset not found")
        relative_parts = target.relative_to(base_dir).parts
        if any(part.startswith(".") for part in relative_parts):
            raise HTTPException(status_code=404, detail="Demo asset not found")
        media_type = _ALLOWED_DEMO_MEDIA_TYPES.get(target.suffix.lower())
        if media_type is None:
            raise HTTPException(status_code=404, detail="Demo asset not found")
        return FileResponse(
            path=target,
            media_type=media_type,
            filename=target.name,
            content_disposition_type="inline",
        )

    @fastapi_app.post("/api/chat")
    async def chat(request: ChatRequest, http_request: Request) -> StreamingResponse:
        cfg_check: Settings = fastapi_app.state.settings
        sandbox_active = _is_sandbox_mode(cfg_check)
        cookie_value: str | None = None
        manager: SandboxManager | None = None
        workspace_id = (
            _parse_workspace_id(request.workspace_id) if request.workspace_id is not None else None
        )
        hosted_demo = _is_hosted_demo(cfg_check)
        if hosted_demo and workspace_id is None:
            workspace_id = READONLY_SAMPLE_WORKSPACE_ID
        use_sample = hosted_demo and workspace_id == READONLY_SAMPLE_WORKSPACE_ID

        if sandbox_active or (hosted and use_sample):
            manager = await prepare_sandbox(http_request, workspace_id, public=True)
            visitor_sb_id, _, cookie_value = manager.resolve_or_mint_session(http_request)
            if not use_sample:
                if workspace_id != visitor_sb_id:
                    raise HTTPException(status_code=404, detail="Workspace not found.")

            ip_hash = manager.client_ip_hash(http_request)
            decision = await asyncio.to_thread(manager.check_chat_rate, ip_hash, visitor_sb_id)
            decision.require_allowed("chat")
            if not use_sample:
                if hosted:
                    manager = await prepare_sandbox(http_request, workspace_id)
                manager.store.upsert_sandbox_session(
                    visitor_sb_id,
                    SANDBOX_WORKSPACE_NAME,
                    cfg_check.sandbox_ttl_seconds,
                )
        elif not cfg_check.effective_uploads_enabled and not use_sample:
            raise HTTPException(status_code=404, detail="Workspace not found.")

        async def event_stream() -> AsyncIterator[str]:
            queue: asyncio.Queue[tuple[str | object, Any]] = asyncio.Queue()

            async def push_status(message: str) -> None:
                queue.put_nowait(("status", StatusEvent(message=message)))

            async def push_provider_status(event: ProviderStatusEvent) -> None:
                queue.put_nowait(("status", event))

            async def run_job() -> None:
                cfg: Settings = fastapi_app.state.settings
                owned_provider: LLMProvider | None = None

                def chat_provider() -> LLMProvider | None:
                    nonlocal owned_provider
                    # Explicit Python injection is for isolated offline fixtures. Hosted fallback
                    # is separately controlled by the operator setting, never by HTTP clients.
                    injected = fastapi_app.state.provider
                    if injected is not _UNSET:
                        return injected
                    owned_provider = build_provider(cfg)
                    if owned_provider is None:
                        raise ProviderError("No live answer provider configured")
                    if isinstance(owned_provider, FallbackProvider):
                        owned_provider.on_status = push_provider_status
                        owned_provider.deadline = deadline
                    else:
                        # The same routing telemetry for single-provider configurations.
                        owned_provider = FallbackProvider(
                            [owned_provider], on_status=push_provider_status, deadline=deadline
                        )
                    return owned_provider

                async def answer_workspace(
                    scope_id: str,
                    store: WorkspaceStore,
                    searcher: WorkspaceSearcher,
                    table_engine: WorkspaceTableEngine,
                    injected_agent: WorkspaceAgent | None = None,
                ) -> AnswerEvent:
                    def make_agent(provider: LLMProvider | None) -> WorkspaceAgent:
                        return WorkspaceAgent(
                            settings=cfg,
                            store=store,
                            searcher=searcher,
                            table_engine=table_engine,
                            provider=provider,
                        )

                    kwargs = dict(
                        workspace_id=scope_id,
                        document_ids=request.document_ids,
                        previous_question=request.scoped_previous_question(workspace_id),
                        on_status=push_status,
                    )
                    try:
                        agent = injected_agent or make_agent(chat_provider())
                        return await agent.run(request.question, **kwargs)
                    except ProviderError as exc:
                        if not cfg.allow_extractive_fallback:
                            raise

                        # Do not disguise input, permission, or storage errors as an
                        # offline answer. Both paths use the same authorized workspace/scope.
                        local = make_agent(None)
                        if request.document_ids is not None and not request.document_ids:
                            raise WorkspaceInputError(
                                "Select at least one indexed document to ask a question."
                            )
                        if not local._ready_docs_in_scope(scope_id, request.document_ids):
                            raise WorkspaceInputError(
                                "No indexed documents in this selection. Wait for indexing or choose a different selection."
                            )
                        message = (
                            "No live model could verify the answer; using local source fallback."
                            if isinstance(exc, UnverifiedAnswerError)
                            else "All live models unavailable; using local source fallback."
                        )
                        await push_provider_status(
                            ProviderStatusEvent(
                                phase="fallback",
                                provider="extractive",
                                model="local source excerpts",
                                message=message,
                            )
                        )
                        answer = await local.run(request.question, **kwargs)
                        answer.answer_mode = "extractive"
                        answer.answer_provider = "extractive"
                        answer.answer_model = None
                        answer.abstained = not bool(answer.citations)
                        return answer

                try:
                    if use_sample:
                        store = await asyncio.to_thread(get_sample_store)
                        answer_event = await answer_workspace(
                            READONLY_SAMPLE_WORKSPACE_ID,
                            store,
                            WorkspaceSearcher(store),
                            WorkspaceTableEngine(store),
                        )
                    elif workspace_id is not None:
                        answer_event = await answer_workspace(
                            workspace_id,
                            get_workspace_store(),
                            get_workspace_searcher(),
                            get_table_engine(),
                            fastapi_app.state.workspace_agent,
                        )
                    else:
                        injected_agent: FinancialAgent | None = fastapi_app.state.agent
                        if injected_agent is not None:
                            active_agent = injected_agent
                        else:
                            active_searcher: Searcher | None = fastapi_app.state.searcher
                            if active_searcher is None:
                                active_searcher = load_searcher(cfg)
                                fastapi_app.state.searcher = active_searcher

                            active_repo: FinancialRepository | None = fastapi_app.state.finance_repo
                            if active_repo is None:
                                active_repo = build_financial_repository(cfg)
                                fastapi_app.state.finance_repo = active_repo

                            active_agent = FinancialAgent(
                                settings=cfg,
                                searcher=active_searcher,
                                finance_repo=active_repo,
                                provider=chat_provider(),
                            )
                        answer_event = await active_agent.run(request, on_status=push_status)

                    if (
                        fastapi_app.state.provider is not None
                        and not answer_event.answer_model
                        and answer_event.answer_mode != "extractive"
                    ):
                        # A legacy workflow or an input guard returned no model output.
                        # Do not present it as a successful AI answer.
                        raise UnverifiedAnswerError("No verified model answer was produced")
                    if answer_event.answer_model and not answer_event.answer_provider:
                        serving = owned_provider or fastapi_app.state.provider
                        answer_event.answer_provider = getattr(serving, "name", None)
                        answer_event.answer_model = (
                            getattr(serving, "last_model", None) or answer_event.answer_model
                        )
                    if answer_event.answer_model:
                        answer_event.answer_mode = "llm"
                    if cfg.history_database_url and not hosted_demo and not sandbox_active:
                        try:
                            await asyncio.to_thread(
                                record_turn, cfg.history_database_url, request, answer_event
                            )
                        except Exception as exc:
                            logger.error("Could not persist chat history (%s)", type(exc).__name__)
                    queue.put_nowait(("answer", answer_event))
                except QuotaExceeded as exc:
                    # A streamed response already began; the explicit error still explains reset.
                    queue.put_nowait(("error", ErrorEvent(message=str(exc.detail))))
                except HTTPException as exc:
                    message = (
                        "The public demo model budget is exhausted. Please try again later."
                        if exc.status_code == 429
                        else "The demo service is unavailable. Please retry shortly."
                    )
                    queue.put_nowait(("error", ErrorEvent(message=message)))
                except WorkspaceInputError as exc:
                    queue.put_nowait(("error", ErrorEvent(message=str(exc))))
                except UnverifiedAnswerError:
                    queue.put_nowait(
                        (
                            "error",
                            ErrorEvent(
                                message="The model could not verify an answer against the selected documents. Check the selection and retry."
                            ),
                        )
                    )
                except ChatDeadlineExceeded:
                    queue.put_nowait(
                        ("error", {"message": _CHAT_TIMEOUT_MESSAGE, "code": "CHAT_TIMEOUT"})
                    )
                except ProviderError as exc:
                    logger.warning("Chat provider failed (%s)", type(exc).__name__)
                    queue.put_nowait(
                        (
                            "error",
                            ErrorEvent(
                                message="The answer provider is unavailable. Please retry shortly."
                            ),
                        )
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.error("Unhandled error while handling /api/chat")
                    queue.put_nowait(
                        (
                            "error",
                            ErrorEvent(message="Internal error while processing the request."),
                        )
                    )
                finally:
                    if owned_provider is not None:
                        with contextlib.suppress(Exception):
                            await owned_provider.aclose()
                    queue.put_nowait((_DONE, None))

            clock = asyncio.get_running_loop()
            deadline = clock.time() + cfg_check.chat_timeout_seconds
            terminal_sent = False
            task = asyncio.create_task(run_job())
            try:
                while True:
                    remaining = deadline - clock.time()
                    if remaining <= 0:
                        # The application deadline may have prevented later accounts
                        # from being tried; this is not complete provider exhaustion.
                        yield format_sse_event(
                            "error",
                            {
                                "message": _CHAT_TIMEOUT_MESSAGE,
                                "code": "CHAT_TIMEOUT",
                            },
                        )
                        break
                    try:
                        event_name, payload = await asyncio.wait_for(
                            queue.get(), timeout=min(_SSE_HEARTBEAT_SECONDS, remaining)
                        )
                    except TimeoutError:
                        if clock.time() >= deadline:
                            continue
                        yield ": keepalive\n\n"
                        continue
                    if event_name is _DONE:
                        yield format_sse_event(
                            "error",
                            {
                                "message": "The chat ended unexpectedly before an answer arrived. Please retry.",
                                "code": "INCOMPLETE_STREAM",
                            },
                        )
                        break
                    terminal_sent = event_name in ("answer", "error")
                    yield format_sse_event(str(event_name), payload)
                    if terminal_sent:
                        break
            finally:
                # A terminal event should not wait for an unbounded connection close.
                # On cancellation or deadline, stop any pending upstream request.
                if not task.done() and not terminal_sent:
                    task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await asyncio.wait_for(task, timeout=_PROVIDER_CLOSE_TIMEOUT_SECONDS)

        response = StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        if sandbox_active and manager is not None and (cookie_value is not None or not hosted):
            manager.refresh_cookie(response, http_request, cookie_value)
        return response

    return fastapi_app


app = create_app()
