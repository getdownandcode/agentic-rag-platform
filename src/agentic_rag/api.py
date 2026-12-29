"""FastAPI application entrypoint exposing workspace, document, preview, and chat APIs."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
from collections.abc import AsyncIterator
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
from agentic_rag.models import ChatRequest, ErrorEvent, HealthResponse, StatusEvent
from agentic_rag.parsers import UnsupportedFormatError
from agentic_rag.providers import (
    LLMProvider,
    ProviderError,
    build_provider,
    describe_active_model,
    describe_active_provider,
    describe_fallback_providers,
)
from agentic_rag.samples import (
    READONLY_SAMPLE_WORKSPACE_ID,
    SAMPLE_COLLECTION,
    build_readonly_sample_preview,
    describe_readonly_sample_documents,
    get_readonly_sample_markdown,
    load_microsoft_sample_into_workspace,
)
from agentic_rag.sandbox import SANDBOX_WORKSPACE_NAME, SandboxManager
from agentic_rag.table_tools import WorkspaceTableEngine
from agentic_rag.workspace_agent import WorkspaceAgent
from agentic_rag.workspace_retrieval import WorkspaceSearcher
from agentic_rag.workspace_store import WorkspaceStore, validate_workspace_id

logger = logging.getLogger(__name__)

_DONE = object()
_UNSET = object()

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
    return not cfg.effective_uploads_enabled and cfg.effective_sandbox_mode


def _require_uploads_enabled(cfg: Settings) -> None:
    if not cfg.effective_uploads_enabled:
        raise HTTPException(
            status_code=403,
            detail="Document uploads and workspace mutations are disabled in read-only demo mode.",
        )


def _sample_available(cfg: Settings) -> bool:
    base_dir = cfg.demo_data_dir
    return (base_dir / "chunks.jsonl").is_file() or (base_dir / "financials.csv").is_file()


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
) -> dict[str, Any]:
    pub = _public_doc(doc)
    doc_id = doc["id"]
    doc_format = doc["format"]
    base_content_url = f"/api/workspaces/{workspace_id}/documents/{doc_id}/content"
    doc_source_url = (doc.get("metadata") or {}).get("source_url")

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
        chunks = store.list_document_chunks(workspace_id, doc_id)
        for chunk in chunks:
            r_start = chunk.get("row_start")
            r_end = chunk.get("row_end")
            if row is not None and r_start is not None and r_end is not None:
                if r_start <= row <= r_end:
                    matched_start, matched_end = r_start, r_end
                    matched_chunk_url = (chunk.get("metadata") or {}).get("source_url")
                    break
            if excerpt_norm and excerpt_norm in chunk["text"].lower():
                if r_start is not None and r_end is not None:
                    matched_start, matched_end = r_start, r_end
                matched_chunk_url = (chunk.get("metadata") or {}).get("source_url")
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

    chunks = store.list_document_chunks(workspace_id, doc_id)
    excerpt_norm = (excerpt or "").strip().lower()
    section_norm = (section or "").strip().lower()
    matched_indices: list[int] = []
    for idx, chunk in enumerate(chunks):
        sec_val = (chunk.get("section") or "").lower()
        hp_val = (chunk.get("heading_path") or "").lower()
        is_match = bool(
            (page is not None and chunk.get("page") == page)
            or (section_norm and (section_norm == sec_val or section_norm in hp_val))
            or (excerpt_norm and excerpt_norm in chunk["text"].lower())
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
        (first_match.get("metadata") or {}).get("source_url") if first_match else None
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
) -> FastAPI:
    """Create and configure the FastAPI application."""
    active_settings = settings if settings is not None else get_settings()

    @contextlib.asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            active_indexer: WorkspaceIndexer | None = app_instance.state.indexer
            if active_indexer is not None and app_instance.state._owns_indexer:
                active_indexer.stop()

    fastapi_app = FastAPI(
        title="Agentic Financial RAG API",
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

    def get_workspace_store() -> WorkspaceStore:
        store: WorkspaceStore | None = fastapi_app.state.workspace_store
        if store is None:
            cfg: Settings = fastapi_app.state.settings
            store = WorkspaceStore(cfg.resolved_workspace_db_path)
            fastapi_app.state.workspace_store = store
        return store

    def get_qdrant_index() -> QdrantWorkspaceIndex:
        idx: QdrantWorkspaceIndex | None = fastapi_app.state.qdrant_index
        if idx is None:
            idx = QdrantWorkspaceIndex(fastapi_app.state.settings)
            fastapi_app.state.qdrant_index = idx
        return idx

    def get_indexer() -> WorkspaceIndexer:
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
        ws_searcher: WorkspaceSearcher | None = fastapi_app.state.workspace_searcher
        if ws_searcher is None:
            ws_searcher = WorkspaceSearcher(
                store=get_workspace_store(),
                qdrant_index=get_qdrant_index(),
            )
            fastapi_app.state.workspace_searcher = ws_searcher
        return ws_searcher

    def get_table_engine() -> WorkspaceTableEngine:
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
                store=get_workspace_store(),
            )
            fastapi_app.state.sandbox_manager = manager
        return manager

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
            "uploads_enabled": cfg.effective_uploads_enabled,
            "sandbox_mode": sandbox_active,
            "allow_uploads": cfg.effective_uploads_enabled or sandbox_active,
            "sample_enabled": _sample_available(cfg),
            "retrieval_mode": cfg.retrieval_mode,
            "provider": describe_active_provider(cfg),
            "model": describe_active_model(cfg),
            "fallback_providers": describe_fallback_providers(cfg),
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
        if _is_sandbox_mode(cfg):
            manager = get_sandbox_manager()
            await asyncio.to_thread(manager.purge_expired, get_indexer())
            visitor_sb_id, _, cookie_value = manager.resolve_or_mint_session(http_request)
            session = manager.store.upsert_sandbox_session(
                visitor_sb_id,
                SANDBOX_WORKSPACE_NAME,
                cfg.sandbox_ttl_seconds,
            )
            sb_docs = manager.store.list_documents(visitor_sb_id)
            sample_docs = describe_readonly_sample_documents(cfg.demo_data_dir)
            response = JSONResponse(
                content={
                    "workspaces": [
                        {
                            "id": READONLY_SAMPLE_WORKSPACE_ID,
                            "name": "Microsoft 10-K Sample",
                            "is_sample": True,
                            "is_sandbox": False,
                            "document_count": len(sample_docs),
                            "created_at": "",
                        },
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
            if cookie_value is not None:
                manager.attach_cookie(response, cookie_value, http_request, cfg.sandbox_ttl_seconds)
            return response

        if not cfg.effective_uploads_enabled:
            sample_docs = describe_readonly_sample_documents(cfg.demo_data_dir)
            return {
                "workspaces": [
                    {
                        "id": READONLY_SAMPLE_WORKSPACE_ID,
                        "name": "Microsoft 10-K Sample",
                        "is_sample": True,
                        "document_count": len(sample_docs),
                        "created_at": "",
                    }
                ],
                "default_workspace_id": READONLY_SAMPLE_WORKSPACE_ID,
            }

        store = get_workspace_store()
        default_id = _parse_workspace_id(cfg.default_workspace_id)
        store.ensure_workspace(default_id)
        if os.environ.get("VERCEL") == "1" and _sample_available(cfg):
            existing_ids = {ws["id"] for ws in store.list_workspaces()}
            if SAMPLE_COLLECTION not in existing_ids:
                store.ensure_workspace(
                    SAMPLE_COLLECTION,
                    "Microsoft 10-K Sample",
                    is_sample=True,
                )
                await asyncio.to_thread(
                    load_microsoft_sample_into_workspace,
                    store,
                    SAMPLE_COLLECTION,
                    cfg.demo_data_dir,
                )
        return {
            "workspaces": store.list_workspaces(),
            "default_workspace_id": default_id,
        }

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
            ws = store.create_workspace(body.name)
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
        manager = get_sandbox_manager()
        await asyncio.to_thread(manager.purge_expired, get_indexer())
        visitor_sb_id, _, cookie_value = manager.resolve_or_mint_session(http_request)
        await asyncio.to_thread(manager.wipe_session, visitor_sb_id, get_indexer())
        response = JSONResponse(content={"reset": True, "workspace_id": visitor_sb_id})
        if cookie_value is not None:
            manager.attach_cookie(response, cookie_value, http_request, cfg.sandbox_ttl_seconds)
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

    @fastapi_app.get("/api/workspaces/{workspace_id}/documents")
    async def list_documents(workspace_id: str, http_request: Request) -> dict[str, Any]:
        cfg: Settings = fastapi_app.state.settings
        wid = _parse_workspace_id(workspace_id)
        if _is_sandbox_mode(cfg):
            manager = get_sandbox_manager()
            await asyncio.to_thread(manager.purge_expired, get_indexer())
            if wid == READONLY_SAMPLE_WORKSPACE_ID:
                return {"documents": describe_readonly_sample_documents(cfg.demo_data_dir)}
            visitor_sb_id, _, _ = manager.resolve_or_mint_session(http_request)
            if wid != visitor_sb_id:
                raise HTTPException(status_code=404, detail="Workspace not found.")
            return {"documents": [_public_doc(d) for d in manager.store.list_documents(wid)]}

        if not cfg.effective_uploads_enabled:
            if wid == READONLY_SAMPLE_WORKSPACE_ID:
                return {"documents": describe_readonly_sample_documents(cfg.demo_data_dir)}
            raise HTTPException(status_code=404, detail="Workspace not found.")
        store = get_workspace_store()
        docs = store.list_documents(wid)
        return {"documents": [_public_doc(d) for d in docs]}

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
        cookie_value: str | None = None
        manager: SandboxManager | None = None
        visitor_sb_id: str | None = None

        if sandbox_active:
            manager = get_sandbox_manager()
            await asyncio.to_thread(manager.purge_expired, get_indexer())
            visitor_sb_id, _, cookie_value = manager.resolve_or_mint_session(http_request)
            if wid == READONLY_SAMPLE_WORKSPACE_ID:
                raise HTTPException(
                    status_code=403,
                    detail="Sample workspace is read-only; upload into your temporary sandbox.",
                )
            if wid != visitor_sb_id:
                raise HTTPException(
                    status_code=403,
                    detail="You can only upload documents into your own temporary sandbox.",
                )
            ip_hash = manager.client_ip_hash(http_request)
            allowed, retry_after = manager.check_upload_rate(ip_hash, visitor_sb_id)
            if not allowed:
                raise HTTPException(
                    status_code=429,
                    detail="Upload rate limit exceeded. Please try again later.",
                    headers={"Retry-After": str(retry_after)},
                )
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
            parsed_metadata = loaded_meta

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
        if sandbox_active and manager is not None and cookie_value is not None:
            manager.attach_cookie(response, cookie_value, http_request, cfg.sandbox_ttl_seconds)
        return response

    @fastapi_app.get("/api/workspaces/{workspace_id}/documents/{document_id}")
    async def get_document(
        workspace_id: str,
        document_id: str,
        http_request: Request,
    ) -> dict[str, Any]:
        cfg: Settings = fastapi_app.state.settings
        wid = _parse_workspace_id(workspace_id)
        if _is_sandbox_mode(cfg):
            manager = get_sandbox_manager()
            await asyncio.to_thread(manager.purge_expired, get_indexer())
            if wid == READONLY_SAMPLE_WORKSPACE_ID:
                sample_docs = describe_readonly_sample_documents(cfg.demo_data_dir)
                doc = next((d for d in sample_docs if d["id"] == document_id), None)
                if doc is None:
                    raise HTTPException(status_code=404, detail="Document not found.")
                return {"document": doc}
            visitor_sb_id, _, _ = manager.resolve_or_mint_session(http_request)
            if wid != visitor_sb_id:
                raise HTTPException(status_code=404, detail="Document not found.")
            doc = manager.store.get_document(wid, document_id)
            if doc is None:
                raise HTTPException(status_code=404, detail="Document not found.")
            return {"document": _public_doc(doc)}

        if not cfg.effective_uploads_enabled:
            if wid != READONLY_SAMPLE_WORKSPACE_ID:
                raise HTTPException(status_code=404, detail="Document not found.")
            sample_docs = describe_readonly_sample_documents(cfg.demo_data_dir)
            doc = next((d for d in sample_docs if d["id"] == document_id), None)
            if doc is None:
                raise HTTPException(status_code=404, detail="Document not found.")
            return {"document": doc}

        store = get_workspace_store()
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
        cookie_value: str | None = None
        manager: SandboxManager | None = None

        if sandbox_active:
            manager = get_sandbox_manager()
            await asyncio.to_thread(manager.purge_expired, get_indexer())
            if wid == READONLY_SAMPLE_WORKSPACE_ID:
                raise HTTPException(
                    status_code=403,
                    detail="Sample workspace is read-only.",
                )
            visitor_sb_id, _, cookie_value = manager.resolve_or_mint_session(http_request)
            if wid != visitor_sb_id:
                raise HTTPException(status_code=404, detail="Document not found.")
            ip_hash = manager.client_ip_hash(http_request)
            allowed, retry_after = manager.check_upload_rate(ip_hash, visitor_sb_id)
            if not allowed:
                raise HTTPException(
                    status_code=429,
                    detail="Upload rate limit exceeded. Please try again later.",
                    headers={"Retry-After": str(retry_after)},
                )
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
        if sandbox_active and manager is not None and cookie_value is not None:
            manager.attach_cookie(response, cookie_value, http_request, cfg.sandbox_ttl_seconds)
        return response

    @fastapi_app.delete("/api/workspaces/{workspace_id}/documents/{document_id}")
    async def delete_document(
        workspace_id: str,
        document_id: str,
        http_request: Request,
    ) -> dict[str, Any]:
        cfg: Settings = fastapi_app.state.settings
        wid = _parse_workspace_id(workspace_id)
        if _is_sandbox_mode(cfg):
            manager = get_sandbox_manager()
            await asyncio.to_thread(manager.purge_expired, get_indexer())
            if wid == READONLY_SAMPLE_WORKSPACE_ID:
                raise HTTPException(
                    status_code=403,
                    detail="Sample workspace is read-only.",
                )
            visitor_sb_id, _, _ = manager.resolve_or_mint_session(http_request)
            if wid != visitor_sb_id:
                raise HTTPException(status_code=404, detail="Document not found.")
        else:
            _require_uploads_enabled(cfg)

        worker = get_indexer()
        deleted = await asyncio.to_thread(worker.delete_document, wid, document_id)
        if deleted is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"deleted": True, "document_id": document_id}

    @fastapi_app.get("/api/workspaces/{workspace_id}/documents/{document_id}/content")
    async def get_document_content(
        workspace_id: str,
        document_id: str,
        http_request: Request,
    ) -> Any:
        cfg: Settings = fastapi_app.state.settings
        wid = _parse_workspace_id(workspace_id)
        sec_headers = {"X-Content-Type-Options": "nosniff"}
        sandbox_active = _is_sandbox_mode(cfg)

        if sandbox_active:
            manager = get_sandbox_manager()
            await asyncio.to_thread(manager.purge_expired, get_indexer())
            if wid != READONLY_SAMPLE_WORKSPACE_ID:
                visitor_sb_id, _, _ = manager.resolve_or_mint_session(http_request)
                if wid != visitor_sb_id:
                    raise HTTPException(status_code=404, detail="Document not found.")

        if (not cfg.effective_uploads_enabled) and (
            not sandbox_active or wid == READONLY_SAMPLE_WORKSPACE_ID
        ):
            if wid != READONLY_SAMPLE_WORKSPACE_ID:
                raise HTTPException(status_code=404, detail="Document not found.")
            if document_id == "sample-msft-financials":
                base_dir = cfg.demo_data_dir.resolve()
                target = (base_dir / "financials.csv").resolve()
                if not target.is_relative_to(base_dir) or not target.is_file():
                    raise HTTPException(status_code=404, detail="Document not found.")
                return FileResponse(
                    path=target,
                    media_type="text/csv; charset=utf-8",
                    filename="microsoft-financials.csv",
                    content_disposition_type="inline",
                    headers=sec_headers,
                )
            sample_md = get_readonly_sample_markdown(cfg.demo_data_dir, document_id)
            if sample_md is None:
                raise HTTPException(status_code=404, detail="Document not found.")
            fname, md_text = sample_md
            return PlainTextResponse(
                content=md_text,
                media_type="text/markdown; charset=utf-8",
                headers={
                    **sec_headers,
                    "Content-Disposition": f'inline; filename="{fname}"',
                },
            )

        store = get_workspace_store()
        doc = store.get_document(wid, document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")

        storage_path = doc.get("storage_path")
        if storage_path:
            files_root = (cfg.effective_storage_dir / "files").resolve()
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
    ) -> dict[str, Any]:
        cfg: Settings = fastapi_app.state.settings
        wid = _parse_workspace_id(workspace_id)
        sandbox_active = _is_sandbox_mode(cfg)

        if sandbox_active:
            manager = get_sandbox_manager()
            await asyncio.to_thread(manager.purge_expired, get_indexer())
            if wid != READONLY_SAMPLE_WORKSPACE_ID:
                visitor_sb_id, _, _ = manager.resolve_or_mint_session(http_request)
                if wid != visitor_sb_id:
                    raise HTTPException(status_code=404, detail="Document not found.")

        if (not cfg.effective_uploads_enabled) and (
            not sandbox_active or wid == READONLY_SAMPLE_WORKSPACE_ID
        ):
            if wid != READONLY_SAMPLE_WORKSPACE_ID:
                raise HTTPException(status_code=404, detail="Document not found.")
            preview = build_readonly_sample_preview(
                cfg.demo_data_dir,
                document_id,
                page=page,
                section=section,
                row=row,
                excerpt=excerpt,
            )
            if preview is None:
                raise HTTPException(status_code=404, detail="Document not found.")
            return preview

        store = get_workspace_store()
        doc = store.get_document(wid, document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        return _build_document_preview(
            store=store,
            workspace_id=wid,
            doc=doc,
            page=page,
            section=section,
            row=row,
            row_end=row_end,
            excerpt=excerpt,
        )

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
        use_workspace = False
        validated_workspace_id: str | None = None

        if sandbox_active:
            manager = get_sandbox_manager()
            await asyncio.to_thread(manager.purge_expired, get_indexer())
            visitor_sb_id, _, cookie_value = manager.resolve_or_mint_session(http_request)
            if request.workspace_id is None:
                use_workspace = False
            else:
                checked_wid = _parse_workspace_id(request.workspace_id)
                if checked_wid == READONLY_SAMPLE_WORKSPACE_ID:
                    use_workspace = False
                elif checked_wid == visitor_sb_id:
                    use_workspace = True
                    validated_workspace_id = visitor_sb_id
                    manager.store.upsert_sandbox_session(
                        visitor_sb_id,
                        SANDBOX_WORKSPACE_NAME,
                        cfg_check.sandbox_ttl_seconds,
                    )
                else:
                    raise HTTPException(status_code=404, detail="Workspace not found.")

            ip_hash = manager.client_ip_hash(http_request)
            allowed, retry_after = manager.check_chat_rate(ip_hash, visitor_sb_id)
            if not allowed:
                raise HTTPException(
                    status_code=429,
                    detail="Chat rate limit exceeded. Please try again later.",
                    headers={"Retry-After": str(retry_after)},
                )
        else:
            if not cfg_check.effective_uploads_enabled and request.workspace_id is not None:
                checked_wid = _parse_workspace_id(request.workspace_id)
                if checked_wid != READONLY_SAMPLE_WORKSPACE_ID:
                    raise HTTPException(status_code=404, detail="Workspace not found.")
            use_workspace = bool(
                request.workspace_id is not None
                and (
                    cfg_check.effective_uploads_enabled
                    or request.workspace_id.strip().lower() != READONLY_SAMPLE_WORKSPACE_ID
                )
            )
            validated_workspace_id = (
                _parse_workspace_id(request.workspace_id)
                if use_workspace and request.workspace_id is not None
                else None
            )

        async def event_stream() -> AsyncIterator[str]:
            queue: asyncio.Queue[tuple[str | object, Any]] = asyncio.Queue()

            async def push_status(message: str) -> None:
                queue.put_nowait(("status", StatusEvent(message=message)))

            async def run_job() -> None:
                cfg: Settings = fastapi_app.state.settings
                owned_provider: LLMProvider | None = None
                try:
                    if use_workspace and validated_workspace_id is not None:
                        injected_ws_agent: WorkspaceAgent | None = fastapi_app.state.workspace_agent
                        if injected_ws_agent is not None:
                            active_ws_agent = injected_ws_agent
                        else:
                            injected_provider = fastapi_app.state.provider
                            if injected_provider is _UNSET:
                                try:
                                    owned_provider = build_provider(cfg)
                                    active_provider = owned_provider
                                except ProviderError as exc:
                                    logger.warning(
                                        "LLM provider unavailable; using extractive fallback (%s)",
                                        type(exc).__name__,
                                    )
                                    active_provider = None
                            else:
                                active_provider = injected_provider
                            active_ws_agent = WorkspaceAgent(
                                settings=cfg,
                                store=get_workspace_store(),
                                searcher=get_workspace_searcher(),
                                table_engine=get_table_engine(),
                                provider=active_provider,
                            )
                        answer_event = await active_ws_agent.run(
                            request.question,
                            workspace_id=validated_workspace_id,
                            document_ids=request.document_ids,
                            on_status=push_status,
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

                            injected_provider = fastapi_app.state.provider
                            if injected_provider is _UNSET:
                                try:
                                    owned_provider = build_provider(cfg)
                                    active_provider = owned_provider
                                except ProviderError as exc:
                                    logger.warning(
                                        "LLM provider unavailable; using extractive fallback (%s)",
                                        type(exc).__name__,
                                    )
                                    active_provider = None
                            else:
                                active_provider = injected_provider

                            active_agent = FinancialAgent(
                                settings=cfg,
                                searcher=active_searcher,
                                finance_repo=active_repo,
                                provider=active_provider,
                            )
                        answer_event = await active_agent.run(request, on_status=push_status)

                    if cfg.history_database_url:
                        try:
                            await asyncio.to_thread(
                                record_turn, cfg.history_database_url, request, answer_event
                            )
                        except Exception as exc:
                            logger.error("Could not persist chat history (%s)", type(exc).__name__)
                    queue.put_nowait(("answer", answer_event))
                except ProviderError as exc:
                    logger.warning("Chat provider failed (%s)", type(exc).__name__)
                    queue.put_nowait(
                        ("error", ErrorEvent(message="The answer provider is unavailable."))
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

            task = asyncio.create_task(run_job())
            try:
                while True:
                    event_name, payload = await queue.get()
                    if event_name is _DONE:
                        break
                    yield format_sse_event(str(event_name), payload)
            finally:
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task

        response = StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        if sandbox_active and manager is not None and cookie_value is not None:
            manager.attach_cookie(
                response, cookie_value, http_request, cfg_check.sandbox_ttl_seconds
            )
        return response

    return fastapi_app


app = create_app()
