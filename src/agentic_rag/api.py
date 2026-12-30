"""FastAPI application entrypoint exposing workspace, document, preview, and chat APIs."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import re
import secrets
import threading
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any

from anyio import CancelScope
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel
from starlette.datastructures import MutableHeaders

from agentic_rag.agent import FinancialAgent, Searcher, load_searcher
from agentic_rag.api_policy import (
    CreateConversationRequest,
    CreateWorkspaceRequest,
    DocumentPreviewRequest,
    LoginRequest,
    RegisterRequest,
    UpdateConversationRequest,
    is_hosted_demo,
    is_sandbox_mode,
    parse_conversation_id,
    parse_upload_metadata,
    parse_workspace_id,
    require_owned_workspace,
    require_uploads_enabled,
    require_writable_workspace,
)
from agentic_rag.auth import (
    AUTH_COOKIE_NAME,
    AUTH_RATE_WINDOW_SECONDS,
    attach_auth_cookie,
    clear_auth_cookie,
    client_ip_hash,
    hash_password,
    hash_session_token,
    mint_session_token,
    normalize_email,
    same_origin_mutation,
    verify_password,
)
from agentic_rag.config import Settings, get_settings
from agentic_rag.document_views import (
    build_document_preview,
    public_document,
    reconstruct_markdown_from_chunks,
)
from agentic_rag.finance import FinancialRepository, build_financial_repository
from agentic_rag.history import record_turn
from agentic_rag.indexer import QdrantWorkspaceIndex, WorkspaceIndexer
from agentic_rag.models import (
    AnswerEvent,
    ChatRequest,
    ConversationTurnContext,
    ErrorEvent,
    HealthResponse,
    ProviderStatusEvent,
    StatusEvent,
)
from agentic_rag.parsers import SUPPORTED_FORMATS, UnsupportedFormatError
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
from agentic_rag.workspace_store import ConversationScopeError, WorkspaceStore

logger = logging.getLogger(__name__)

_DONE = object()
_UNSET = object()
_SSE_HEARTBEAT_SECONDS = 10.0
_PROVIDER_CLOSE_TIMEOUT_SECONDS = 2.0
_CHAT_TIMEOUT_MESSAGE = (
    "The chat reached its time limit before a verified answer was ready. Please retry."
)

_ACCEPTED_FORMATS = tuple(SUPPORTED_FORMATS)

_ALLOWED_DEMO_MEDIA_TYPES: dict[str, str] = {
    ".csv": "text/csv; charset=utf-8",
    ".pdf": "application/pdf",
}

_DUMMY_PASSWORD_HASH = (
    "scrypt$16384$8$1$"
    "00000000000000000000000000000000$"
    "0000000000000000000000000000000000000000000000000000000000000000"
)


class _AuthSameOriginMiddleware:
    """Enforce same-origin browser mutations and private no-store caching when auth is enabled."""

    def __init__(self, app: Any, *, settings_getter: Any) -> None:
        self.app = app
        self._settings_getter = settings_getter

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if (
            scope["type"] != "http"
            or not scope["path"].startswith("/api/")
            or not self._settings_getter().auth_enabled
        ):
            await self.app(scope, receive, send)
            return
        if not same_origin_mutation(scope):
            response = JSONResponse(
                {"detail": "Cross-origin browser mutations are not allowed."},
                status_code=403,
                headers={"Cache-Control": "private, no-store"},
            )
            await response(scope, receive, send)
            return

        async def intercept(message: Any) -> None:
            if message["type"] == "http.response.start" and scope["path"] != "/api/config":
                MutableHeaders(scope=message)["Cache-Control"] = "private, no-store"
            await send(message)

        await self.app(scope, receive, intercept)


def format_sse_event(event: str, payload: BaseModel | dict[str, Any]) -> str:
    """Serialize a named SSE event frame with JSON data."""
    data = payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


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
    fastapi_app.state.auth_ip_salt = active_settings.sandbox_secret or secrets.token_hex(32)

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
        if cfg.auth_enabled:
            auth_user = require_authenticated_user(request)
            if is_hosted_demo(cfg) and workspace_id == READONLY_SAMPLE_WORKSPACE_ID:
                return await asyncio.to_thread(get_sample_store)
            if cfg.effective_uploads_enabled:
                store = get_workspace_store()
                require_owned_workspace(store, workspace_id, auth_user["id"], not_found=not_found)
                return store
            raise HTTPException(status_code=404, detail=not_found)
        if is_hosted_demo(cfg) and workspace_id == READONLY_SAMPLE_WORKSPACE_ID:
            return await asyncio.to_thread(get_sample_store)
        if is_sandbox_mode(cfg):
            manager = await prepare_sandbox(request, workspace_id)
            visitor_sb_id, _, _ = manager.resolve_or_mint_session(request)
            if workspace_id == visitor_sb_id:
                return manager.store
        elif cfg.effective_uploads_enabled:
            return get_workspace_store()
        raise HTTPException(status_code=404, detail=not_found)

    def require_auth_enabled(cfg: Settings) -> None:
        if not cfg.auth_enabled:
            raise HTTPException(status_code=404, detail="Not found.")

    def require_authenticated_user(request: Request) -> dict[str, Any]:
        raw_token = request.cookies.get(AUTH_COOKIE_NAME)
        if not raw_token or not raw_token.strip():
            raise HTTPException(status_code=401, detail="Authentication required.")
        user = get_workspace_store().get_user_for_session(hash_session_token(raw_token))
        if user is None:
            raise HTTPException(status_code=401, detail="Authentication required.")
        return user

    fastapi_app.add_middleware(
        _AuthSameOriginMiddleware,
        settings_getter=lambda: fastapi_app.state.settings,
    )
    allow_cors_credentials = (
        bool(active_settings.auth_enabled) and "*" not in active_settings.cors_origins
    )
    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origins,
        allow_credentials=allow_cors_credentials,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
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
        sandbox_active = is_sandbox_mode(cfg)
        return {
            "deployment_revision": deployment_revision(),
            "auth_enabled": cfg.auth_enabled,
            "allow_registration": cfg.allow_registration,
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

    @fastapi_app.post("/api/auth/register")
    async def auth_register(body: RegisterRequest, http_request: Request) -> JSONResponse:
        cfg: Settings = fastapi_app.state.settings
        require_auth_enabled(cfg)
        if not cfg.allow_registration:
            raise HTTPException(status_code=403, detail="Registration is disabled.")
        store = get_workspace_store()
        ip_hash = client_ip_hash(http_request, fastapi_app.state.auth_ip_salt)
        allowed, retry_after = await asyncio.to_thread(
            store.consume_rate_limit,
            f"auth:register:ip:{ip_hash}",
            limit=cfg.auth_register_rate_per_window,
            window_seconds=AUTH_RATE_WINDOW_SECONDS,
        )
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Too many registration attempts. Please wait and try again.",
                headers={"Retry-After": str(retry_after)},
            )
        pw_hash = await asyncio.to_thread(hash_password, body.password)
        display_name = body.display_name or body.email.split("@", 1)[0]
        try:
            user = await asyncio.to_thread(
                store.create_user,
                email=body.email,
                display_name=display_name,
                password_hash=pw_hash,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        reserved_ids = {READONLY_SAMPLE_WORKSPACE_ID} if is_hosted_demo(cfg) else ()
        await asyncio.to_thread(
            store.create_workspace,
            "My Workspace",
            reserved_ids=reserved_ids,
            owner_id=user["id"],
        )
        raw_token, token_hash = mint_session_token()
        await asyncio.to_thread(
            store.create_user_session,
            user["id"],
            token_hash,
            cfg.auth_session_ttl_seconds,
        )
        response = JSONResponse(
            status_code=201,
            content={"user": user},
            headers={"Cache-Control": "private, no-store"},
        )
        attach_auth_cookie(response, raw_token, http_request, cfg.auth_session_ttl_seconds)
        return response

    @fastapi_app.post("/api/auth/login")
    async def auth_login(body: LoginRequest, http_request: Request) -> JSONResponse:
        cfg: Settings = fastapi_app.state.settings
        require_auth_enabled(cfg)
        store = get_workspace_store()
        ip_hash = client_ip_hash(http_request, fastapi_app.state.auth_ip_salt)
        allowed, retry_after = await asyncio.to_thread(
            store.consume_rate_limit,
            f"auth:login:ip:{ip_hash}",
            limit=cfg.auth_login_rate_per_window,
            window_seconds=AUTH_RATE_WINDOW_SECONDS,
        )
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Too many login attempts. Please wait and try again.",
                headers={"Retry-After": str(retry_after)},
            )
        try:
            normalized_email = normalize_email(body.email)
        except ValueError:
            normalized_email = None
        user_row = (
            await asyncio.to_thread(store.get_user_by_email, normalized_email)
            if normalized_email is not None
            else None
        )
        verified = await asyncio.to_thread(
            verify_password,
            body.password,
            user_row["password_hash"] if user_row is not None else _DUMMY_PASSWORD_HASH,
        )
        if user_row is None or not verified:
            raise HTTPException(status_code=401, detail="Invalid email or password.")
        public_user = {
            "id": user_row["id"],
            "email": user_row["email"],
            "display_name": user_row["display_name"],
            "created_at": user_row["created_at"],
        }
        raw_token, token_hash = mint_session_token()
        await asyncio.to_thread(
            store.create_user_session,
            public_user["id"],
            token_hash,
            cfg.auth_session_ttl_seconds,
        )
        response = JSONResponse(
            content={"user": public_user},
            headers={"Cache-Control": "private, no-store"},
        )
        attach_auth_cookie(response, raw_token, http_request, cfg.auth_session_ttl_seconds)
        return response

    @fastapi_app.post("/api/auth/logout")
    async def auth_logout(http_request: Request) -> JSONResponse:
        cfg: Settings = fastapi_app.state.settings
        require_auth_enabled(cfg)
        raw_token = http_request.cookies.get(AUTH_COOKIE_NAME)
        if raw_token and raw_token.strip():
            await asyncio.to_thread(
                get_workspace_store().delete_user_session,
                hash_session_token(raw_token),
            )
        response = JSONResponse(
            content={"logged_out": True},
            headers={"Cache-Control": "private, no-store"},
        )
        clear_auth_cookie(response, http_request)
        return response

    @fastapi_app.get("/api/auth/me")
    async def auth_me(http_request: Request) -> JSONResponse:
        cfg: Settings = fastapi_app.state.settings
        require_auth_enabled(cfg)
        user = require_authenticated_user(http_request)
        return JSONResponse(
            content={"user": user},
            headers={"Cache-Control": "private, no-store"},
        )

    @fastapi_app.get("/api/workspaces")
    async def list_workspaces(http_request: Request) -> Any:
        cfg: Settings = fastapi_app.state.settings
        auth_user = require_authenticated_user(http_request) if cfg.auth_enabled else None
        sample_workspace = {
            "id": READONLY_SAMPLE_WORKSPACE_ID,
            "name": HARBORDESK_SAMPLE_NAME,
            "is_sample": True,
            "is_sandbox": False,
            "document_count": len(harbordesk_sample_files(cfg.sample_data_dir)),
            "created_at": "",
        }
        if is_sandbox_mode(cfg):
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
        if cfg.auth_enabled:
            assert auth_user is not None
            workspaces = store.list_workspaces(owner_id=auth_user["id"], filter_owner=True)
            if is_hosted_demo(cfg):
                workspaces = [
                    sample_workspace,
                    *(ws for ws in workspaces if ws["id"] != READONLY_SAMPLE_WORKSPACE_ID),
                ]
                default_id = READONLY_SAMPLE_WORKSPACE_ID
            else:
                default_id = workspaces[0]["id"] if workspaces else ""
            return JSONResponse(
                content={"workspaces": workspaces, "default_workspace_id": default_id},
                headers={"Cache-Control": "private, no-store"},
            )

        default_id = parse_workspace_id(cfg.default_workspace_id)
        if not is_hosted_demo(cfg) or default_id != READONLY_SAMPLE_WORKSPACE_ID:
            store.ensure_workspace(default_id)
        workspaces = store.list_workspaces()
        if is_hosted_demo(cfg):
            workspaces = [
                sample_workspace,
                *(ws for ws in workspaces if ws["id"] != READONLY_SAMPLE_WORKSPACE_ID),
            ]
            default_id = READONLY_SAMPLE_WORKSPACE_ID
        return {"workspaces": workspaces, "default_workspace_id": default_id}

    @fastapi_app.post("/api/workspaces")
    async def create_workspace(
        body: CreateWorkspaceRequest,
        http_request: Request,
    ) -> JSONResponse:
        cfg: Settings = fastapi_app.state.settings
        auth_user = require_authenticated_user(http_request) if cfg.auth_enabled else None
        if is_sandbox_mode(cfg):
            raise HTTPException(
                status_code=403,
                detail="Additional workspaces are disabled in sandbox mode; use your temporary sandbox.",
            )
        require_uploads_enabled(cfg)
        store = get_workspace_store()
        try:
            reserved_ids = {READONLY_SAMPLE_WORKSPACE_ID} if is_hosted_demo(cfg) else ()
            ws = store.create_workspace(
                body.name,
                reserved_ids=reserved_ids,
                owner_id=auth_user["id"] if auth_user is not None else None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(
            status_code=201,
            content={"workspace": {**ws, "document_count": 0}},
        )

    @fastapi_app.post("/api/sandbox/reset")
    async def reset_sandbox(http_request: Request) -> JSONResponse:
        cfg: Settings = fastapi_app.state.settings
        if not is_sandbox_mode(cfg):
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
    async def load_microsoft_sample(workspace_id: str, http_request: Request) -> dict[str, Any]:
        cfg: Settings = fastapi_app.state.settings
        auth_user = require_authenticated_user(http_request) if cfg.auth_enabled else None
        if is_sandbox_mode(cfg):
            raise HTTPException(
                status_code=403,
                detail="Sample workspace is already available in sandbox mode.",
            )
        require_uploads_enabled(cfg)
        wid = parse_workspace_id(workspace_id)
        require_writable_workspace(cfg, wid)
        store = get_workspace_store()
        if auth_user is not None:
            require_owned_workspace(store, wid, auth_user["id"])
        else:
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
            "documents": [public_document(d) for d in docs],
        }

    @fastapi_app.post("/api/workspaces/{workspace_id}/samples/harbordesk")
    async def load_harbordesk_sample(workspace_id: str, http_request: Request) -> dict[str, Any]:
        cfg: Settings = fastapi_app.state.settings
        auth_user = require_authenticated_user(http_request) if cfg.auth_enabled else None
        require_uploads_enabled(cfg)
        wid = parse_workspace_id(workspace_id)
        require_writable_workspace(cfg, wid)
        if auth_user is not None:
            require_owned_workspace(get_workspace_store(), wid, auth_user["id"])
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
                    docs.append(public_document(doc))
            return docs

        docs = await asyncio.to_thread(index_sample)
        return {"workspace_id": wid, "loaded": len(docs), "documents": docs}

    @fastapi_app.get("/api/workspaces/{workspace_id}/documents")
    async def list_documents(workspace_id: str, http_request: Request) -> dict[str, Any]:
        wid = parse_workspace_id(workspace_id)
        store = await get_document_store(wid, http_request, not_found="Workspace not found.")
        return {"documents": [public_document(d) for d in store.list_documents(wid)]}

    @fastapi_app.post("/api/workspaces/{workspace_id}/documents")
    async def upload_document(
        workspace_id: str,
        http_request: Request,
        file: UploadFile = File(...),
        metadata: str | None = Form(None),
    ) -> JSONResponse:
        cfg: Settings = fastapi_app.state.settings
        auth_user = require_authenticated_user(http_request) if cfg.auth_enabled else None
        sandbox_active = is_sandbox_mode(cfg)
        wid = parse_workspace_id(workspace_id)
        require_writable_workspace(cfg, wid)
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
            require_uploads_enabled(cfg)
            if auth_user is not None:
                require_owned_workspace(get_workspace_store(), wid, auth_user["id"])

        parsed_metadata = parse_upload_metadata(metadata)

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
            content={"document": public_document(doc), "duplicate": is_duplicate},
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
        wid = parse_workspace_id(workspace_id)
        store = await get_document_store(wid, http_request)
        doc = store.get_document(wid, document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"document": public_document(doc)}

    @fastapi_app.post("/api/workspaces/{workspace_id}/documents/{document_id}/retry")
    async def retry_document(
        workspace_id: str,
        document_id: str,
        http_request: Request,
    ) -> JSONResponse:
        cfg: Settings = fastapi_app.state.settings
        auth_user = require_authenticated_user(http_request) if cfg.auth_enabled else None
        sandbox_active = is_sandbox_mode(cfg)
        wid = parse_workspace_id(workspace_id)
        require_writable_workspace(cfg, wid)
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
            require_uploads_enabled(cfg)
            if auth_user is not None:
                require_owned_workspace(
                    get_workspace_store(),
                    wid,
                    auth_user["id"],
                    not_found="Document not found.",
                )

        worker = get_indexer()
        doc = await asyncio.to_thread(
            worker.enqueue_retry,
            wid,
            document_id,
            run_sync=sandbox_active or (os.environ.get("VERCEL") == "1"),
        )
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        response = JSONResponse(status_code=202, content={"document": public_document(doc)})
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
        auth_user = require_authenticated_user(http_request) if cfg.auth_enabled else None
        wid = parse_workspace_id(workspace_id)
        require_writable_workspace(cfg, wid)
        manager: SandboxManager | None = None
        cookie_value: str | None = None
        if is_sandbox_mode(cfg):
            manager = await prepare_sandbox(http_request, wid, mutate=True)
            visitor_sb_id, _, cookie_value = manager.resolve_or_mint_session(http_request)
            if wid != visitor_sb_id:
                raise HTTPException(status_code=404, detail="Document not found.")
        else:
            require_uploads_enabled(cfg)
            if auth_user is not None:
                require_owned_workspace(
                    get_workspace_store(),
                    wid,
                    auth_user["id"],
                    not_found="Document not found.",
                )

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
        wid = parse_workspace_id(workspace_id)
        sec_headers = {"X-Content-Type-Options": "nosniff", "Cache-Control": "private, no-store"}
        store = await get_document_store(wid, http_request)
        doc = store.get_document(wid, document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")

        storage_path = doc.get("storage_path")
        if storage_path:
            files_root = (
                cfg.sample_data_dir
                if is_hosted_demo(cfg) and wid == READONLY_SAMPLE_WORKSPACE_ID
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
            md_text = reconstruct_markdown_from_chunks(doc["filename"], chunks)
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
        wid = parse_workspace_id(workspace_id)
        store = await get_document_store(wid, http_request)
        doc = store.get_document(wid, document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        if (
            legacy_get
            and is_sandbox_mode(fastapi_app.state.settings)
            and wid.startswith("sb-")
            and (selectors.excerpt or selectors.section)
        ):
            raise HTTPException(400, "Private preview text must be sent in a POST body.")
        return JSONResponse(
            build_document_preview(
                store=store, workspace_id=wid, doc=doc, **selectors.model_dump()
            ),
            headers={"Cache-Control": "private, no-store"},
        )

    @fastapi_app.get("/api/workspaces/{workspace_id}/documents/{document_id}/preview")
    async def get_document_preview(
        workspace_id: str,
        document_id: str,
        http_request: Request,
        selectors: Annotated[DocumentPreviewRequest, Query()],
    ) -> JSONResponse:
        return await preview_response(
            workspace_id,
            document_id,
            http_request,
            selectors,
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

    async def get_conversation_mutation_store(
        wid: str,
        http_request: Request,
    ) -> tuple[WorkspaceStore, SandboxManager | None, str | None]:
        cfg: Settings = fastapi_app.state.settings
        auth_user = require_authenticated_user(http_request) if cfg.auth_enabled else None
        require_writable_workspace(cfg, wid)
        if is_sandbox_mode(cfg):
            manager = await prepare_sandbox(http_request, wid, mutate=True)
            visitor_sb_id, _, cookie_value = manager.resolve_or_mint_session(http_request)
            if wid != visitor_sb_id:
                raise HTTPException(status_code=404, detail="Workspace not found.")
            manager.store.upsert_sandbox_session(
                visitor_sb_id,
                SANDBOX_WORKSPACE_NAME,
                cfg.sandbox_ttl_seconds,
            )
            return manager.store, manager, cookie_value
        require_uploads_enabled(cfg)
        store = get_workspace_store()
        if auth_user is not None:
            require_owned_workspace(store, wid, auth_user["id"])
        return store, None, None

    @fastapi_app.get("/api/workspaces/{workspace_id}/conversations")
    async def list_conversations(workspace_id: str, http_request: Request) -> dict[str, Any]:
        cfg: Settings = fastapi_app.state.settings
        if cfg.auth_enabled:
            require_authenticated_user(http_request)
        wid = parse_workspace_id(workspace_id)
        if is_hosted_demo(cfg) and wid == READONLY_SAMPLE_WORKSPACE_ID:
            return {"conversations": []}
        store = await get_document_store(wid, http_request, not_found="Workspace not found.")
        return {"conversations": store.list_conversations(wid)}

    @fastapi_app.post("/api/workspaces/{workspace_id}/conversations")
    async def create_conversation(
        workspace_id: str,
        body: CreateConversationRequest,
        http_request: Request,
    ) -> JSONResponse:
        wid = parse_workspace_id(workspace_id)
        store, manager, cookie_value = await get_conversation_mutation_store(wid, http_request)
        try:
            conv = store.create_conversation(
                wid,
                title=body.title,
                selected_document_ids=body.selected_document_ids,
                conversation_id=body.conversation_id,
            )
        except ConversationScopeError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found.") from exc
        except ValueError as exc:
            status = 409 if "already exists" in str(exc).lower() else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc
        response = JSONResponse(status_code=201, content={"conversation": conv})
        if manager is not None:
            manager.refresh_cookie(response, http_request, cookie_value)
        return response

    @fastapi_app.get("/api/workspaces/{workspace_id}/conversations/{conversation_id}")
    async def get_conversation(
        workspace_id: str,
        conversation_id: str,
        http_request: Request,
    ) -> dict[str, Any]:
        cfg: Settings = fastapi_app.state.settings
        if cfg.auth_enabled:
            require_authenticated_user(http_request)
        wid = parse_workspace_id(workspace_id)
        cid = parse_conversation_id(conversation_id)
        if is_hosted_demo(cfg) and wid == READONLY_SAMPLE_WORKSPACE_ID:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        store = await get_document_store(wid, http_request, not_found="Conversation not found.")
        conv = store.get_conversation(wid, cid)
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        messages = conv.pop("messages", [])
        return {"conversation": conv, "messages": messages}

    @fastapi_app.patch("/api/workspaces/{workspace_id}/conversations/{conversation_id}")
    async def update_conversation(
        workspace_id: str,
        conversation_id: str,
        body: UpdateConversationRequest,
        http_request: Request,
    ) -> JSONResponse:
        wid = parse_workspace_id(workspace_id)
        cid = parse_conversation_id(conversation_id)
        store, manager, cookie_value = await get_conversation_mutation_store(wid, http_request)
        try:
            conv = store.update_conversation(
                wid,
                cid,
                title=body.title,
                selected_document_ids=body.selected_document_ids,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        response = JSONResponse(content={"conversation": conv})
        if manager is not None:
            manager.refresh_cookie(response, http_request, cookie_value)
        return response

    @fastapi_app.delete("/api/workspaces/{workspace_id}/conversations/{conversation_id}")
    async def delete_conversation(
        workspace_id: str,
        conversation_id: str,
        http_request: Request,
    ) -> JSONResponse:
        wid = parse_workspace_id(workspace_id)
        cid = parse_conversation_id(conversation_id)
        store, manager, cookie_value = await get_conversation_mutation_store(wid, http_request)
        deleted = store.delete_conversation(wid, cid)
        if not deleted:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        response = JSONResponse(content={"deleted": True, "id": cid})
        if manager is not None:
            manager.refresh_cookie(response, http_request, cookie_value)
        return response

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
        auth_user = require_authenticated_user(http_request) if cfg_check.auth_enabled else None
        sandbox_active = is_sandbox_mode(cfg_check)
        cookie_value: str | None = None
        manager: SandboxManager | None = None
        workspace_id = (
            parse_workspace_id(request.workspace_id) if request.workspace_id is not None else None
        )
        if auth_user is not None and workspace_id is None:
            raise HTTPException(
                status_code=400, detail="workspace_id is required when accounts are enabled."
            )
        hosted_demo = is_hosted_demo(cfg_check)
        if hosted_demo and workspace_id is None:
            workspace_id = READONLY_SAMPLE_WORKSPACE_ID
        use_sample = hosted_demo and workspace_id == READONLY_SAMPLE_WORKSPACE_ID

        if auth_user is not None and workspace_id is not None and not use_sample:
            if not cfg_check.effective_uploads_enabled:
                raise HTTPException(status_code=404, detail="Workspace not found.")
            require_owned_workspace(get_workspace_store(), workspace_id, auth_user["id"])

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

        can_persist_conversation = (
            workspace_id is not None
            and not use_sample
            and (sandbox_active or cfg_check.effective_uploads_enabled)
        )
        persist_store: WorkspaceStore | None = None
        reservation: str | None = None
        if can_persist_conversation and request.conversation_id is not None:
            persist_store = (
                manager.store if sandbox_active and manager is not None else get_workspace_store()
            )
            try:
                reservation = await asyncio.to_thread(
                    persist_store.reserve_conversation_turn, workspace_id, request.conversation_id
                )
            except ConversationScopeError as exc:
                raise HTTPException(status_code=404, detail="Conversation not found.") from exc

        def _hydrate_scoped_history(
            store: WorkspaceStore, scope_id: str
        ) -> list[ConversationTurnContext]:
            if (
                not can_persist_conversation
                or request.conversation_id is None
                or request.history
                or not request.document_ids
            ):
                return []
            conv = store.get_conversation(scope_id, request.conversation_id)
            if conv is None:
                return []
            expected_docs = set(request.document_ids)
            hydrated: list[ConversationTurnContext] = []
            for msg in conv.get("messages", []):
                if msg.get("workspace_id") != scope_id:
                    continue
                if set(msg.get("document_ids") or []) != expected_docs:
                    continue
                question_text = str(msg.get("question") or "").strip()[:1000]
                if not question_text:
                    continue
                is_verified_llm = (
                    msg.get("answer_mode") != "extractive"
                    and bool(msg.get("answer_model"))
                    and bool(msg.get("answer_provider"))
                    and bool(msg.get("citations"))
                )
                raw_answer = msg.get("answer")
                answer_text = (
                    str(raw_answer).strip()[:1500]
                    if is_verified_llm and isinstance(raw_answer, str) and raw_answer.strip()
                    else None
                )
                hydrated.append(
                    ConversationTurnContext(
                        question=question_text,
                        answer=answer_text,
                        workspace_id=scope_id,
                        document_ids=list(request.document_ids),
                    )
                )
            return hydrated[-6:]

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

                    effective_history = request.scoped_history(workspace_id)
                    effective_previous = request.scoped_previous_question(workspace_id)
                    if (
                        not effective_history
                        and request.conversation_id is not None
                        and not use_sample
                    ):
                        effective_history = await asyncio.to_thread(
                            _hydrate_scoped_history, store, scope_id
                        )
                        if effective_previous is None and effective_history:
                            effective_previous = effective_history[-1].question

                    kwargs = dict(
                        workspace_id=scope_id,
                        document_ids=request.document_ids,
                        previous_question=effective_previous,
                        conversation_history=effective_history,
                        conversation_id=request.conversation_id,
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
                    if request.conversation_id and answer_event.conversation_id is None:
                        answer_event.conversation_id = request.conversation_id
                    if persist_store is not None and reservation is not None:
                        try:
                            await asyncio.to_thread(
                                persist_store.append_conversation_turn,
                                workspace_id,
                                request.conversation_id,
                                question=request.question,
                                answer_event=answer_event,
                                document_ids=request.document_ids,
                                reservation=reservation,
                            )
                        except ConversationScopeError as exc:
                            raise HTTPException(
                                status_code=404, detail="Conversation not found."
                            ) from exc
                        if hosted and sandbox_active:
                            snap = current_snapshot.get()
                            if snap is not None:
                                await asyncio.to_thread(snap.commit)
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
                    if exc.status_code in (409, 413):
                        message = str(exc.detail)
                    elif exc.status_code == 404:
                        message = str(exc.detail)
                    elif exc.status_code == 429:
                        message = (
                            "The public demo model budget is exhausted. Please try again later."
                        )
                    else:
                        message = "The demo service is unavailable. Please retry shortly."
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
                # Starlette's disconnect uses level cancellation. Shield the bounded
                # cleanup so a second cancellation cannot interrupt provider aclose().
                with CancelScope(shield=True):
                    if not task.done() and not terminal_sent:
                        task.cancel()
                    done, _ = await asyncio.wait({task}, timeout=_PROVIDER_CLOSE_TIMEOUT_SECONDS)
                    if not done:
                        task.cancel()  # A stuck close must not hold the response open.
                    elif not task.cancelled():
                        with contextlib.suppress(Exception):
                            task.result()
                    if persist_store is not None and reservation is not None:
                        with contextlib.suppress(Exception):
                            await asyncio.to_thread(
                                persist_store.release_conversation_turn, reservation
                            )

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
