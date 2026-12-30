"""Signed ephemeral sandbox sessions, TTL cleanup, and SQLite-backed rate limits."""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import secrets
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import Request, Response

from agentic_rag.config import Settings
from agentic_rag.sandbox_blob import LimitDecision, current_budget
from agentic_rag.workspace_store import WorkspaceStore

if TYPE_CHECKING:
    from agentic_rag.indexer import WorkspaceIndexer

logger = logging.getLogger(__name__)

SANDBOX_COOKIE_NAME = "rag_sandbox_sid"
SANDBOX_WORKSPACE_NAME = "Temporary Sandbox"
SANDBOX_RATE_WINDOW_SECONDS = 900


class SandboxManager:
    """Manages HMAC-signed visitor sandboxes, expiry purging, wiping, and rate limits."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: WorkspaceStore,
        rate_window_seconds: int = SANDBOX_RATE_WINDOW_SECONDS,
    ) -> None:
        self.settings = settings
        self.store = store
        self.rate_window_seconds = rate_window_seconds
        if settings.sandbox_secret:
            self._secret = settings.sandbox_secret.encode("utf-8")
        else:
            self._secret = secrets.token_bytes(32)

    def _sign(self, token: str) -> str:
        return hmac.new(self._secret, token.encode("utf-8"), hashlib.sha256).hexdigest()

    @staticmethod
    def _workspace_id_from_sig(sig_hex: str) -> str:
        return f"sb-{sig_hex[:16]}"

    def resolve_or_mint_session(self, request: Request) -> tuple[str, bool, str | None]:
        """Validate the visitor's signed cookie or mint a new ephemeral sandbox session.

        Returns ``(workspace_id, is_new, cookie_value)``. ``cookie_value`` is ``None`` when
        an existing cookie verified cleanly.
        """
        cached = getattr(request.state, "sandbox_identity", None)
        if cached is not None:
            return cached
        raw = request.cookies.get(SANDBOX_COOKIE_NAME)
        if raw and "." in raw:
            token, provided_sig = raw.split(".", 1)
            token = token.strip()
            provided_sig = provided_sig.strip().lower()
            if token and len(provided_sig) == 64:
                expected_sig = self._sign(token)
                if hmac.compare_digest(provided_sig, expected_sig):
                    return self._workspace_id_from_sig(expected_sig), False, None

        token = secrets.token_urlsafe(24)
        sig = self._sign(token)
        cookie_value = f"{token}.{sig}"
        request.state.sandbox_identity = self._workspace_id_from_sig(sig), True, cookie_value
        return request.state.sandbox_identity

    def client_ip_hash(self, request: Request) -> str:
        """Hash the client IP with the signing secret so raw IPs are never stored."""
        forwarded = request.headers.get("x-forwarded-for", "")
        if os.environ.get("VERCEL") == "1":
            forwarded = request.headers.get("x-vercel-forwarded-for", forwarded)
        if forwarded.strip():
            raw_ip = forwarded.split(",", 1)[0].strip()
        elif request.client is not None and request.client.host:
            raw_ip = request.client.host.strip()
        else:
            raw_ip = "unknown"
        return hmac.new(self._secret, raw_ip.encode("utf-8"), hashlib.sha256).hexdigest()[:24]

    def attach_cookie(
        self,
        response: Response,
        cookie_value: str,
        request: Request,
        ttl_seconds: int,
    ) -> None:
        """Attach the signed HttpOnly sandbox cookie to an outgoing response."""
        forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",", 1)[0].strip()
        is_secure = request.url.scheme == "https" or forwarded_proto.lower() == "https"
        response.set_cookie(
            key=SANDBOX_COOKIE_NAME,
            value=cookie_value,
            max_age=ttl_seconds,
            path="/",
            httponly=True,
            samesite="lax",
            secure=is_secure,
        )

    def refresh_cookie(self, response: Response, request: Request, minted: str | None) -> None:
        """Keep the browser's signed cookie alive for the newly extended document lifetime."""
        value = minted or request.cookies.get(SANDBOX_COOKIE_NAME)
        if value:
            self.attach_cookie(response, value, request, self.settings.sandbox_ttl_seconds)

    def _check_pair(
        self,
        *,
        action: str,
        ip_hash: str,
        workspace_id: str,
        limit: int,
        now: float | None = None,
    ) -> LimitDecision:
        budget = current_budget.get()
        if budget is not None:
            if action == "chat":
                available = budget.check_attempts_available(now=now)
                if not available.allowed:
                    return available
            return budget.consume(
                action,
                ip=ip_hash,
                workspace=workspace_id,
                limit=limit,
                window=self.rate_window_seconds,
                now=now,
            )
        allowed_ip, retry_ip = self.store.consume_rate_limit(
            f"{action}:ip:{ip_hash}",
            limit=limit,
            window_seconds=self.rate_window_seconds,
            now=now,
        )
        if not allowed_ip:
            return LimitDecision(False, retry_ip, "visitor_window")
        allowed_ws, retry_ws = self.store.consume_rate_limit(
            f"{action}:ws:{workspace_id}",
            limit=limit,
            window_seconds=self.rate_window_seconds,
            now=now,
        )
        if not allowed_ws:
            return LimitDecision(False, retry_ws, "visitor_window")
        return LimitDecision(True)

    def check_upload_rate(
        self,
        ip_hash: str,
        workspace_id: str,
        *,
        now: float | None = None,
    ) -> LimitDecision:
        """Consume an upload rate-limit slot for the visitor IP and sandbox workspace."""
        return self._check_pair(
            action="upload",
            ip_hash=ip_hash,
            workspace_id=workspace_id,
            limit=self.settings.sandbox_uploads_per_window,
            now=now,
        )

    def check_chat_rate(
        self,
        ip_hash: str,
        workspace_id: str,
        *,
        now: float | None = None,
    ) -> LimitDecision:
        """Consume a chat rate-limit slot for the visitor IP and sandbox workspace."""
        return self._check_pair(
            action="chat",
            ip_hash=ip_hash,
            workspace_id=workspace_id,
            limit=self.settings.sandbox_chats_per_window,
            now=now,
        )

    def wipe_session(self, workspace_id: str, indexer: WorkspaceIndexer) -> int:
        """Delete a single sandbox workspace's vectors, DB rows, FTS index, and disk files."""
        docs = self.store.list_documents(workspace_id)
        doc_ids = [str(doc["id"]) for doc in docs]
        if doc_ids:
            with indexer._deleted_lock:
                indexer._deleted_ids.update(doc_ids)
        if indexer.qdrant_index.enabled:
            for doc_id in doc_ids:
                try:
                    indexer.qdrant_index.delete_document_vectors(
                        workspace_id=workspace_id,
                        document_id=doc_id,
                    )
                except Exception as exc:
                    logger.warning(
                        "Could not delete Qdrant vectors for sandbox %s doc %s: %s",
                        workspace_id,
                        doc_id,
                        exc,
                    )

        self.store.delete_workspace_conversations(workspace_id)
        storage_paths = self.store.delete_sandbox_workspace(workspace_id)
        files_root = indexer._files_root.resolve()
        removed_files = 0
        for raw_path in storage_paths:
            target = Path(raw_path).resolve()
            if target.is_relative_to(files_root) and target.exists():
                target.unlink(missing_ok=True)
                removed_files += 1
            parent = target.parent
            if parent.is_dir() and parent.is_relative_to(files_root) and parent != files_root:
                try:
                    parent.rmdir()
                except OSError:
                    pass

        ws_dir = (files_root / workspace_id).resolve()
        if ws_dir.is_dir() and ws_dir.is_relative_to(files_root) and ws_dir != files_root:
            for child in list(ws_dir.rglob("*")):
                if child.is_file() or child.is_symlink():
                    child.unlink(missing_ok=True)
                    removed_files += 1
            for child in sorted(ws_dir.rglob("*"), key=lambda p: len(p.parts), reverse=True):
                if child.is_dir():
                    try:
                        child.rmdir()
                    except OSError:
                        pass
            try:
                ws_dir.rmdir()
            except OSError:
                pass

        return removed_files

    def purge_expired(self, indexer: WorkspaceIndexer, *, now_iso: str | None = None) -> int:
        """Purge all expired sandbox workspaces and return the count removed."""
        expired_ids = self.store.list_expired_sandbox_ids(now_iso=now_iso)
        for wid in expired_ids:
            try:
                self.wipe_session(wid, indexer)
            except Exception as exc:
                logger.warning("Could not purge expired sandbox %s: %s", wid, exc)
        return len(expired_ids)
