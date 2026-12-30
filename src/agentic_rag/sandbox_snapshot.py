"""One bounded, private per-visitor snapshot; SQLite is only a request-local index."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import re
import sqlite3
import tempfile
import time
import uuid
import zipfile
from contextvars import ContextVar
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import HTTPException
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse

from agentic_rag.config import Settings
from agentic_rag.indexer import WorkspaceIndexer
from agentic_rag.sandbox_blob import Budget, Objects, StorageConflict, current_budget, unavailable
from agentic_rag.table_tools import WorkspaceTableEngine
from agentic_rag.workspace_retrieval import WorkspaceSearcher
from agentic_rag.workspace_store import WorkspaceStore

MAX_RAW = 96 * 1024 * 1024
MAX_BLOB = 48 * 1024 * 1024
current: ContextVar[Snapshot | None] = ContextVar("visitor_snapshot", default=None)


class Snapshot:
    """Only server-derived workspace IDs and fixed ZIP member names are used on disk."""

    def __init__(self, cfg: Settings, objects: Objects) -> None:
        self.settings = cfg
        self.objects = objects
        self.tmp: tempfile.TemporaryDirectory | None = None
        self.store: WorkspaceStore | None = None
        self.expiry: int | None = None
        self.mutating = False
        self.resetting = False
        self.previous: str | None = None

    def _read_version(self, wid: str):
        assert re.fullmatch(r"sb-[a-f0-9]{16}", wid)
        self.wid = wid
        self.key = f"rag-v1/sessions/{wid}"
        old = self.objects.read(self.key)
        self.previous = old.etag if old else None
        return old

    def begin_reset(self, wid: str) -> None:
        """Fence a wipe with the old ETag without restoring or decoding any documents."""
        assert self.store is None
        self._read_version(wid)
        self.mutating = self.resetting = True

    def open(self, wid: str, *, mutate: bool) -> None:
        assert re.fullmatch(r"sb-[a-f0-9]{16}", wid)
        self.mutating |= mutate
        if self.store is not None:
            assert self.wid == wid
            return
        old = self._read_version(wid)
        root = self.settings.effective_storage_dir / "files"
        root.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=root)
        local = Path(self.tmp.name)
        db = local / "workspace.db"
        cfg = self.settings.model_copy(
            update={
                "storage_dir": local,
                "workspace_db_path": db,
                "qdrant_url": None,
                "qdrant_path": None,
            }
        )
        if old:
            if len(old.data) > MAX_BLOB:
                raise unavailable()
            try:
                with zipfile.ZipFile(io.BytesIO(old.data)) as z:
                    members = z.infolist()
                    names = {member.filename for member in members}
                    if (
                        len(members) != len(names)
                        or len(names) > self.settings.sandbox_max_docs + 2
                        or sum(i.file_size for i in members) > MAX_RAW
                    ):
                        raise unavailable()
                    manifest = json.loads(z.read("manifest"))
                    if not isinstance(manifest, dict) or type(manifest.get("expires")) is not int:
                        raise unavailable()
                    self.expiry = manifest["expires"]
                    if self.expiry > int(time.time()) and "db" in names:
                        db.write_bytes(z.read("db"))
                        self.store = WorkspaceStore(db)
                        docs = self.store.list_documents(wid)
                        if any(ws["id"] != wid for ws in self.store.list_workspaces()) or names != {
                            "manifest",
                            "db",
                            *("files/" + str(doc["id"]) for doc in docs),
                        }:
                            raise unavailable()
                        for doc in docs:
                            ident = str(doc["id"])
                            if not re.fullmatch("[a-f0-9]{32}", ident):
                                raise unavailable()
                            folder = local / "files" / wid / ident
                            folder.mkdir(parents=True)
                            target = folder / "original"
                            original = z.read("files/" + ident)
                            if (
                                len(original) != doc["size_bytes"]
                                or hashlib.sha256(original).hexdigest() != doc["sha256"]
                            ):
                                raise unavailable()
                            target.write_bytes(original)
                            with self.store._connect() as c:
                                c.execute(
                                    "UPDATE documents SET storage_path=? WHERE id=? AND workspace_id=?",
                                    (str(target), ident, wid),
                                )
                    elif self.expiry > int(time.time()) and names != {"manifest"}:
                        raise unavailable()
                    else:
                        self.expiry = None
            except (KeyError, ValueError, TypeError, OSError, sqlite3.Error, zipfile.BadZipFile):
                raise unavailable() from None
        self.store = self.store or WorkspaceStore(db)
        self.indexer = WorkspaceIndexer(settings=cfg, store=self.store)
        self.searcher = WorkspaceSearcher(store=self.store, qdrant_index=self.indexer.qdrant_index)
        self.tables = WorkspaceTableEngine(self.store)

    def commit(self) -> None:
        if self.resetting:
            docs = []
            has_db = False
        else:
            assert self.store and self.tmp
            docs = self.store.list_documents(self.wid)
            has_db = bool(docs) or bool(self.store.list_conversations(self.wid))
        out = io.BytesIO()
        expiry = int(time.time()) + self.settings.sandbox_ttl_seconds
        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            # Nonce gives even an empty wipe a new ETag. An in-flight stale upload
            # cannot recreate a wiped session by racing a conditional create.
            z.writestr("manifest", json.dumps({"expires": expiry, "generation": uuid.uuid4().hex}))
            if has_db:
                # VACUUM INTO yields a coherent standalone DB without WAL or freed pages.
                compact = Path(self.tmp.name) / "snapshot.db"
                with self.store._connect() as c:
                    c.execute("VACUUM INTO ?", (str(compact),))
                total = compact.stat().st_size + sum(int(d["size_bytes"]) for d in docs)
                if total > MAX_RAW:
                    raise HTTPException(
                        413, "Indexed workspace is too large; use a smaller document."
                    )
                z.write(compact, "db")
            for doc in docs:
                original = Path(doc["storage_path"]).resolve()
                if (
                    not original.is_relative_to(Path(self.tmp.name).resolve())
                    or not original.is_file()
                ):
                    raise unavailable()
                z.write(original, "files/" + doc["id"])
        if out.tell() > MAX_BLOB:
            raise HTTPException(413, "Indexed workspace is too large; use a smaller document.")
        try:
            self.objects.put(self.key, out.getvalue(), self.previous)
        except StorageConflict:
            raise HTTPException(
                409, "This sandbox changed in another request. Refresh and retry."
            ) from None

    def close(self) -> None:
        if self.store:
            self.store.close()
        if self.tmp:
            self.tmp.cleanup()


def _same_origin_mutation(scope) -> bool:
    """Defend cookie-authenticated browser mutations beyond SameSite=Lax alone."""
    if scope["method"] not in {"POST", "PUT", "PATCH", "DELETE"}:
        return True
    headers = Headers(scope=scope)
    origin = headers.get("origin")
    if not origin:
        # Direct API clients do not supply Fetch Metadata; browser cross-site
        # navigations/forms, when supplied, should never mutate this workspace.
        return headers.get("sec-fetch-site") not in {"cross-site", "same-site"}
    try:
        requested = urlsplit(origin)
    except ValueError:
        return False
    host = headers.get("host", "")
    scheme = scope.get("scheme", "https")
    if os.environ.get("VERCEL") == "1":
        # Vercel's HTTPS frontend supplies the request's original Host. Do not
        # allow a separate client-controlled forwarded host to authorize Origin.
        scheme = "https"
    return bool(
        requested.scheme == scheme
        and requested.netloc.casefold() == host.casefold()
        and not (requested.path or requested.query or requested.fragment)
    )


class HostedSandboxMiddleware:
    """Commit successful mutations before acknowledging them; clean up after streaming."""

    def __init__(self, app, *, settings: Settings, budget: Budget | None):
        self.app, self.settings, self.budget = app, settings, budget

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/api/"):
            return await self.app(scope, receive, send)
        if not _same_origin_mutation(scope):
            return await JSONResponse(
                {"detail": "This demo only accepts browser changes from its own origin."},
                status_code=403,
                headers={"Cache-Control": "private, no-store"},
            )(scope, receive, send)
        snapshot = Snapshot(self.settings, self.budget.objects) if self.budget else None
        token, budget_token = current.set(snapshot), current_budget.set(self.budget)
        replaced = False

        async def intercept(message):
            nonlocal replaced
            if replaced:
                return
            if message["type"] == "http.response.start" and scope["path"] != "/api/config":
                # Hosted workspace lists, document metadata and chat streams can all
                # contain session-scoped information, even if the route is not a file.
                MutableHeaders(scope=message)["Cache-Control"] = "private, no-store"
            if (
                message["type"] == "http.response.start"
                and message["status"] < 300
                and snapshot
                and snapshot.mutating
            ):
                try:
                    await asyncio.to_thread(snapshot.commit)
                except HTTPException as exc:
                    replaced = True
                    await JSONResponse(
                        {"detail": exc.detail},
                        status_code=exc.status_code,
                        headers={**(exc.headers or {}), "Cache-Control": "private, no-store"},
                    )(scope, receive, send)
                    return
            await send(message)

        try:
            await self.app(scope, receive, intercept)
        finally:
            if snapshot:
                await asyncio.to_thread(snapshot.close)
            current_budget.reset(budget_token)
            current.reset(token)
