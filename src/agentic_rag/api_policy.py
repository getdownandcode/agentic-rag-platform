"""Request shapes and access-policy checks used by the FastAPI routes."""

from __future__ import annotations

import json
import os
from typing import Any

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agentic_rag.auth import normalize_email, validate_password
from agentic_rag.config import Settings
from agentic_rag.models import DocumentIdentifier
from agentic_rag.samples import READONLY_SAMPLE_WORKSPACE_ID
from agentic_rag.workspace_store import (
    WorkspaceStore,
    validate_conversation_id,
    validate_workspace_id,
)

MAX_METADATA_CHARS = 16_384
_MAX_METADATA_DEPTH = 32


class RegisterRequest(BaseModel):
    """Request body accepted by POST /api/auth/register."""

    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=8, max_length=256)
    display_name: str | None = Field(default=None, max_length=120)

    @field_validator("email")
    @classmethod
    def _validate_email(cls, value: str) -> str:
        return normalize_email(value)

    @field_validator("password")
    @classmethod
    def _validate_password(cls, value: str) -> str:
        return validate_password(value)


class LoginRequest(BaseModel):
    """Request body accepted by POST /api/auth/login."""

    email: str = Field(..., min_length=1, max_length=254)
    password: str = Field(..., min_length=1, max_length=512)


class CreateWorkspaceRequest(BaseModel):
    """Request body accepted by POST /api/workspaces."""

    name: str = Field(..., min_length=1, max_length=120)


class CreateConversationRequest(BaseModel):
    """Request body accepted by POST /api/workspaces/{workspace_id}/conversations."""

    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(default="New chat", min_length=1, max_length=120)
    conversation_id: str | None = Field(
        default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$"
    )
    selected_document_ids: list[DocumentIdentifier] | None = Field(default=None, max_length=200)


class UpdateConversationRequest(BaseModel):
    """Request body accepted by PATCH /api/workspaces/{workspace_id}/conversations/{conversation_id}."""

    model_config = ConfigDict(str_strip_whitespace=True)

    title: str | None = Field(default=None, min_length=1, max_length=120)
    selected_document_ids: list[DocumentIdentifier] | None = Field(default=None, max_length=200)


class DocumentPreviewRequest(BaseModel):
    """Private excerpt and heading selectors travel in a body, never a URL."""

    page: int | None = Field(default=None, ge=1, le=2_147_483_647)
    section: str | None = Field(default=None, max_length=300)
    row: int | None = Field(default=None, ge=1, le=2_147_483_647)
    row_end: int | None = Field(default=None, ge=1, le=2_147_483_647)
    excerpt: str | None = Field(default=None, max_length=1000)
    chunk_id: str | None = Field(default=None, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")


def parse_workspace_id(raw_workspace_id: str) -> str:
    try:
        return validate_workspace_id(raw_workspace_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def parse_conversation_id(raw_conversation_id: str) -> str:
    try:
        return validate_conversation_id(raw_conversation_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def is_sandbox_mode(cfg: Settings) -> bool:
    if cfg.auth_enabled:
        return False
    return (
        not cfg.effective_uploads_enabled
        and cfg.effective_sandbox_mode
        and cfg.sandbox_storage_available
    )


def require_uploads_enabled(cfg: Settings) -> None:
    if not cfg.effective_uploads_enabled:
        raise HTTPException(
            status_code=403,
            detail="Document uploads and workspace mutations are disabled in read-only demo mode.",
        )


def is_hosted_demo(cfg: Settings) -> bool:
    return not cfg.effective_uploads_enabled or os.environ.get("VERCEL") == "1"


def require_writable_workspace(cfg: Settings, workspace_id: str) -> None:
    if is_hosted_demo(cfg) and workspace_id == READONLY_SAMPLE_WORKSPACE_ID:
        raise HTTPException(status_code=403, detail="Sample workspace is read-only.")


def require_owned_workspace(
    store: WorkspaceStore,
    workspace_id: str,
    user_id: str,
    *,
    not_found: str = "Workspace not found.",
) -> None:
    if store.get_workspace_owner(workspace_id) != user_id:
        raise HTTPException(status_code=404, detail=not_found)


def parse_upload_metadata(raw: str | None) -> dict[str, Any] | None:
    """Parse a bounded JSON object before a file or index row is created."""
    if raw is None:
        return None
    if len(raw) > MAX_METADATA_CHARS:
        raise HTTPException(413, f"metadata must not exceed {MAX_METADATA_CHARS} characters.")
    if not raw.strip():
        return None
    try:
        loaded = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise HTTPException(400, "metadata must be valid JSON.") from exc
    if not isinstance(loaded, dict):
        raise HTTPException(400, "metadata must be a JSON object.")
    pending = [(loaded, 0)]
    while pending:
        value, depth = pending.pop()
        if depth > _MAX_METADATA_DEPTH:
            raise HTTPException(400, "metadata is nested too deeply.")
        if isinstance(value, dict):
            pending.extend((item, depth + 1) for item in value.values())
        elif isinstance(value, list):
            pending.extend((item, depth + 1) for item in value)
    try:
        # Python accepts NaN/Infinity, exponent overflow and escaped lone
        # surrogates by default; none is safely representable in our responses.
        json.dumps(loaded, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except (ValueError, RecursionError) as exc:
        raise HTTPException(400, "metadata must contain finite numbers and valid text.") from exc
    # These provenance fields belong to the trusted internal sample loaders.
    return {k: v for k, v in loaded.items() if k not in {"source_url", "sample_collection"}}
