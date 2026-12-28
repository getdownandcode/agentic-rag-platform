"""FastAPI application entrypoint exposing /api/chat (SSE), /health, and /demo assets."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from agentic_rag.agent import FinancialAgent, Searcher, load_searcher
from agentic_rag.config import Settings, get_settings
from agentic_rag.finance import FinancialRepository, build_financial_repository
from agentic_rag.history import record_turn
from agentic_rag.models import ChatRequest, ErrorEvent, HealthResponse, StatusEvent
from agentic_rag.providers import (
    LLMProvider,
    ProviderError,
    build_provider,
    describe_active_provider,
)

logger = logging.getLogger(__name__)

_DONE = object()
_UNSET = object()

_ALLOWED_DEMO_MEDIA_TYPES: dict[str, str] = {
    ".csv": "text/csv; charset=utf-8",
    ".pdf": "application/pdf",
}


def format_sse_event(event: str, payload: BaseModel | dict[str, Any]) -> str:
    """Serialize a named SSE event frame with JSON data."""
    data = payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(
    *,
    settings: Settings | None = None,
    searcher: Searcher | None = None,
    finance_repo: FinancialRepository | None = None,
    provider: LLMProvider | None | object = _UNSET,
    agent: FinancialAgent | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    active_settings = settings if settings is not None else get_settings()

    fastapi_app = FastAPI(
        title="Agentic Financial RAG API",
        version="0.1.0",
    )
    fastapi_app.state.settings = active_settings
    fastapi_app.state.searcher = searcher
    fastapi_app.state.finance_repo = finance_repo
    fastapi_app.state.provider = provider
    fastapi_app.state.agent = agent

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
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
    async def chat(request: ChatRequest) -> StreamingResponse:
        async def event_stream() -> AsyncIterator[str]:
            queue: asyncio.Queue[tuple[str | object, Any]] = asyncio.Queue()

            async def push_status(message: str) -> None:
                queue.put_nowait(("status", StatusEvent(message=message)))

            async def run_job() -> None:
                cfg: Settings = fastapi_app.state.settings
                owned_provider: LLMProvider | None = None
                try:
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
                            owned_provider = build_provider(cfg)
                            active_provider = owned_provider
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

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return fastapi_app


app = create_app()
