"""One bounded, private per-visitor snapshot; SQLite is only a request-local index."""

from __future__ import annotations

import asyncio
import io
import json
import re
import sqlite3
import tempfile
import time
import uuid
import zipfile
from contextvars import ContextVar
from pathlib import Path

from fastapi import HTTPException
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
        self.previous: str | None = None

    def open(self, wid: str, *, mutate: bool) -> None:
        assert re.fullmatch(r"sb-[a-f0-9]{16}", wid)
        self.mutating |= mutate
        if self.store is not None:
            assert self.wid == wid
            return
        self.wid = wid
        self.key = f"rag-v1/sessions/{wid}"
        old = self.objects.read(self.key)
        self.previous = old.etag if old else None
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
            try:
                with zipfile.ZipFile(io.BytesIO(old.data)) as z:
                    if len(old.data) > MAX_BLOB or sum(i.file_size for i in z.infolist()) > MAX_RAW:
                        raise unavailable()
                    self.expiry = int(json.loads(z.read("manifest"))["expires"])
                    if self.expiry > int(time.time()) and "db" in z.namelist():
                        db.write_bytes(z.read("db"))
                        self.store = WorkspaceStore(db)
                        for doc in self.store.list_documents(wid):
                            ident = str(doc["id"])
                            if not re.fullmatch("[a-f0-9]{32}", ident):
                                raise unavailable()
                            folder = local / "files" / wid / ident
                            folder.mkdir(parents=True)
                            target = folder / "original"
                            target.write_bytes(z.read("files/" + ident))
                            with self.store._connect() as c:
                                c.execute(
                                    "UPDATE documents SET storage_path=? WHERE id=? AND workspace_id=?",
                                    (str(target), ident, wid),
                                )
                    else:
                        self.expiry = None
            except (KeyError, ValueError, OSError, sqlite3.Error, zipfile.BadZipFile):
                raise unavailable() from None
        self.store = self.store or WorkspaceStore(db)
        self.indexer = WorkspaceIndexer(settings=cfg, store=self.store)
        self.searcher = WorkspaceSearcher(store=self.store, qdrant_index=self.indexer.qdrant_index)
        self.tables = WorkspaceTableEngine(self.store)

    def commit(self) -> None:
        assert self.store and self.tmp
        docs = self.store.list_documents(self.wid)
        out = io.BytesIO()
        expiry = int(time.time()) + self.settings.sandbox_ttl_seconds
        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            # Nonce gives even an empty wipe a new ETag. An in-flight stale upload
            # cannot recreate a wiped session by racing a conditional create.
            z.writestr("manifest", json.dumps({"expires": expiry, "generation": uuid.uuid4().hex}))
            if docs:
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


class HostedSandboxMiddleware:
    """Commit successful mutations before acknowledging them; clean up after streaming."""

    def __init__(self, app, *, settings: Settings, budget: Budget | None):
        self.app, self.settings, self.budget = app, settings, budget

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/api/"):
            return await self.app(scope, receive, send)
        snapshot = Snapshot(self.settings, self.budget.objects) if self.budget else None
        token, budget_token = current.set(snapshot), current_budget.set(self.budget)
        replaced = False

        async def intercept(message):
            nonlocal replaced
            if replaced:
                return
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
                        {"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers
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
