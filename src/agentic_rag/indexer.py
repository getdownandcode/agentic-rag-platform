"""Bounded single-worker document indexer with optional Qdrant vector sync."""

from __future__ import annotations

import hashlib
import logging
import queue
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any

from agentic_rag.config import Settings
from agentic_rag.embeddings import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    build_dense_embedder,
    build_sparse_embedder,
)
from agentic_rag.parsers import (
    FORMAT_MEDIA_TYPES,
    UnsupportedFormatError,
    detect_format,
    parse_document,
    sanitize_filename,
    validate_file_bytes,
)
from agentic_rag.workspace_store import WorkspaceStore

logger = logging.getLogger(__name__)


class QdrantWorkspaceIndex:
    """Workspace- and document-scoped Qdrant index (remote URL or embedded disk path)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._collection = settings.qdrant_collection
        self._client: Any | None = None
        self._dense: Any | None = None
        self._sparse: Any | None = None
        self._lock = threading.Lock()

    @property
    def embedding_model(self) -> str:
        return self._settings.embedding_model

    @property
    def enabled(self) -> bool:
        return bool(
            self._settings.retrieval_mode in {"dense", "hybrid"}
            and (self._settings.qdrant_url or self._settings.qdrant_path)
        )

    def _get_client(self) -> Any:
        if self._client is None:
            from qdrant_client import QdrantClient

            if self._settings.qdrant_url:
                kwargs: dict[str, Any] = {"url": self._settings.qdrant_url}
                if self._settings.qdrant_api_key:
                    kwargs["api_key"] = self._settings.qdrant_api_key
                self._client = QdrantClient(**kwargs)
            elif self._settings.qdrant_path is not None:
                self._settings.qdrant_path.mkdir(parents=True, exist_ok=True)
                self._client = QdrantClient(path=str(self._settings.qdrant_path))
            else:
                raise RuntimeError("Qdrant URL or path is not configured.")
        return self._client

    def _get_dense(self) -> Any:
        if self._dense is None:
            self._dense = build_dense_embedder(self._settings.embedding_model)
        return self._dense

    def _get_sparse(self) -> Any:
        if self._sparse is None:
            self._sparse = build_sparse_embedder(self._settings.sparse_model)
        return self._sparse

    def _ensure_collection(self, client: Any, vector_size: int) -> None:
        from qdrant_client import models

        if client.collection_exists(collection_name=self._collection):
            return
        kwargs: dict[str, Any] = {
            "collection_name": self._collection,
            "vectors_config": {
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                )
            },
        }
        if self._settings.retrieval_mode == "hybrid":
            kwargs["sparse_vectors_config"] = {
                SPARSE_VECTOR_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF)
            }
        client.create_collection(**kwargs)
        for field_name in ("workspace_id", "document_id"):
            client.create_payload_index(
                collection_name=self._collection,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )

    def replace_document_vectors(
        self,
        *,
        workspace_id: str,
        document_id: str,
        filename: str,
        file_format: str,
        chunks: list[Any],
    ) -> None:
        if not self.enabled:
            return
        from qdrant_client import models

        with self._lock:
            self.delete_document_vectors(workspace_id=workspace_id, document_id=document_id)
            if not chunks:
                return
            client = self._get_client()
            dense_embedder = self._get_dense()
            texts = [f"{c.heading_path}\n{c.text}" if c.heading_path else c.text for c in chunks]
            dense_vecs = dense_embedder.embed_documents(texts)
            sparse_vecs = (
                self._get_sparse().embed_documents(texts)
                if self._settings.retrieval_mode == "hybrid"
                else None
            )
            self._ensure_collection(client, len(dense_vecs[0]))
            points = []
            for idx, chunk in enumerate(chunks):
                vectors: dict[str, Any] = {DENSE_VECTOR_NAME: dense_vecs[idx]}
                if sparse_vecs is not None:
                    sv = sparse_vecs[idx]
                    vectors[SPARSE_VECTOR_NAME] = models.SparseVector(
                        indices=sv.indices, values=sv.values
                    )
                points.append(
                    models.PointStruct(
                        id=chunk.id,
                        vector=vectors,
                        payload={
                            "chunk_id": chunk.id,
                            "workspace_id": workspace_id,
                            "document_id": document_id,
                            "filename": filename,
                            "format": file_format,
                            "page": chunk.page,
                            "section": chunk.section,
                            "heading_path": chunk.heading_path,
                            "row_start": chunk.row_start,
                            "row_end": chunk.row_end,
                            "location_label": chunk.location_label,
                            "text": chunk.text,
                        },
                    )
                )
            client.upsert(collection_name=self._collection, points=points)

    def delete_document_vectors(self, *, workspace_id: str, document_id: str) -> None:
        if not self.enabled:
            return
        from qdrant_client import models

        client = self._get_client()
        if not client.collection_exists(collection_name=self._collection):
            return
        flt = models.Filter(
            must=[
                models.FieldCondition(
                    key="workspace_id", match=models.MatchValue(value=workspace_id)
                ),
                models.FieldCondition(
                    key="document_id", match=models.MatchValue(value=document_id)
                ),
            ]
        )
        client.delete(
            collection_name=self._collection,
            points_selector=models.FilterSelector(filter=flt),
        )

    def search(
        self,
        *,
        workspace_id: str,
        query: str,
        document_ids: list[str] | None = None,
        limit: int = 8,
    ) -> list[tuple[str, float]]:
        if not self.enabled:
            return []
        if document_ids is not None and len(document_ids) == 0:
            return []
        from qdrant_client import models

        with self._lock:
            client = self._get_client()
            if not client.collection_exists(collection_name=self._collection):
                return []
            must: list[Any] = [
                models.FieldCondition(
                    key="workspace_id", match=models.MatchValue(value=workspace_id)
                )
            ]
            if document_ids is not None:
                must.append(
                    models.FieldCondition(
                        key="document_id", match=models.MatchAny(any=list(document_ids))
                    )
                )
            flt = models.Filter(must=must)
            dense_vec = self._get_dense().embed_query(query)
            if self._settings.retrieval_mode == "hybrid":
                sparse_vec = self._get_sparse().embed_query(query)
                resp = client.query_points(
                    collection_name=self._collection,
                    prefetch=[
                        models.Prefetch(
                            query=dense_vec,
                            using=DENSE_VECTOR_NAME,
                            filter=flt,
                            limit=limit,
                        ),
                        models.Prefetch(
                            query=models.SparseVector(
                                indices=sparse_vec.indices, values=sparse_vec.values
                            ),
                            using=SPARSE_VECTOR_NAME,
                            filter=flt,
                            limit=limit,
                        ),
                    ],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=limit,
                    with_payload=True,
                )
            else:
                resp = client.query_points(
                    collection_name=self._collection,
                    query=dense_vec,
                    using=DENSE_VECTOR_NAME,
                    query_filter=flt,
                    limit=limit,
                    with_payload=True,
                )
            out: list[tuple[str, float]] = []
            for point in getattr(resp, "points", []):
                payload = getattr(point, "payload", None) or {}
                cid = str(payload.get("chunk_id") or point.id)
                out.append((cid, float(point.score)))
            return out


class WorkspaceIndexer:
    """Single-worker bounded background indexer keeping RAM usage safe on 8 GB hosts."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: WorkspaceStore,
        qdrant_index: QdrantWorkspaceIndex | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.qdrant_index = qdrant_index or QdrantWorkspaceIndex(settings)
        self._queue: queue.Queue[tuple[str, str, str] | None] = queue.Queue()
        self._deleted_lock = threading.Lock()
        self._deleted_ids: set[str] = set()
        self._worker: threading.Thread | None = None
        self._lifecycle_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._files_root = (settings.effective_storage_dir / "files").resolve()

    def start(self) -> bool:
        """Start one worker and recover persisted jobs exactly once for its lifecycle."""
        with self._lifecycle_lock:
            if self._worker is not None and self._worker.is_alive():
                return False
            # The previous worker may have stopped before draining its queue or
            # sentinel. The database owns pending jobs; reconstruct from it.
            self._queue = queue.Queue()
            self._stop_event.clear()
            for job_id, ws_id, doc_id in self.store.recover_stuck_jobs():
                self._queue.put((job_id, ws_id, doc_id))
            self._worker = threading.Thread(
                target=self._run_loop,
                name="rag-indexer-worker",
                daemon=True,
            )
            self._worker.start()
            return True

    def stop(self, timeout: float = 5.0) -> None:
        with self._lifecycle_lock:
            worker = self._worker
            if worker is None:
                return
            self._stop_event.set()
            self._queue.put(None)
            worker.join(timeout=timeout)
            # Never discard a still-running worker and start a second one.
            if not worker.is_alive():
                self._worker = None

    def _schedule(self, job: tuple[str, str, str], *, start_worker: bool) -> None:
        with self._lifecycle_lock:
            # A fresh startup already queues every persisted pending job,
            # including the caller's new job.
            if start_worker and self.start():
                return
            self._queue.put(job)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            item = self._queue.get()
            try:
                if item is None:
                    return
                job_id, ws_id, doc_id = item
                self._process_job(job_id, ws_id, doc_id)
            finally:
                self._queue.task_done()

    def _is_deleted(self, document_id: str) -> bool:
        with self._deleted_lock:
            return document_id in self._deleted_ids

    def _storage_target(self, workspace_id: str, document_id: str, filename: str) -> Path:
        safe = sanitize_filename(filename)
        ws_dir = (self._files_root / workspace_id / document_id).resolve()
        if not ws_dir.is_relative_to(self._files_root):
            raise ValueError("Resolved storage directory escapes storage root.")
        ws_dir.mkdir(parents=True, exist_ok=True)
        return ws_dir / safe

    def save_and_enqueue(
        self,
        *,
        workspace_id: str,
        filename: str,
        content: bytes,
        metadata: dict[str, Any] | None = None,
        start_worker: bool = True,
        run_sync: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        """Validate, deduplicate, persist original bytes, and queue indexing.

        Returns (document_dict, is_duplicate).
        """
        safe_name = sanitize_filename(filename)
        file_format = detect_format(safe_name)
        validate_file_bytes(file_format, content)
        if len(content) > self.settings.max_upload_bytes:
            raise ValueError(
                f"File exceeds maximum size of {self.settings.max_upload_bytes // (1024 * 1024)} MB."
            )

        self.store.ensure_workspace(workspace_id)
        digest = hashlib.sha256(content).hexdigest()
        existing = self.store.find_document_by_hash(workspace_id, digest)
        if existing is not None:
            return existing, True

        # Persist the original before making its DB row visible. A concurrent
        # duplicate may win the unique digest constraint; discard only our own
        # candidate file and use the winner's document.
        doc_id = uuid.uuid4().hex
        target = self._storage_target(workspace_id, doc_id, safe_name)
        try:
            target.write_bytes(content)
            doc = self.store.create_document(
                workspace_id=workspace_id,
                document_id=doc_id,
                filename=safe_name,
                file_format=file_format,
                media_type=FORMAT_MEDIA_TYPES[file_format],
                sha256=digest,
                size_bytes=len(content),
                storage_path=str(target),
                metadata=metadata,
                status="queued",
            )
        except Exception as exc:
            try:
                target.unlink(missing_ok=True)
                target.parent.rmdir()
            except OSError:
                logger.warning("Could not remove an unindexed upload candidate.")
            if isinstance(exc, sqlite3.IntegrityError):
                existing = self.store.find_document_by_hash(workspace_id, digest)
                if existing is not None:
                    return existing, True
            raise

        job = self.store.enqueue_job(workspace_id, doc["id"])
        with self._deleted_lock:
            self._deleted_ids.discard(doc["id"])
        if run_sync:
            self._process_job(job["id"], workspace_id, doc["id"])
            refreshed = self.store.get_document(workspace_id, doc["id"])
            return refreshed or doc, False
        self._schedule((job["id"], workspace_id, doc["id"]), start_worker=start_worker)
        return doc, False

    def enqueue_retry(
        self,
        workspace_id: str,
        document_id: str,
        *,
        start_worker: bool = True,
        run_sync: bool = False,
    ) -> dict[str, Any] | None:
        doc = self.store.get_document(workspace_id, document_id)
        if doc is None:
            return None
        with self._deleted_lock:
            self._deleted_ids.discard(document_id)
        job = self.store.enqueue_job(workspace_id, document_id)
        if run_sync:
            self._process_job(job["id"], workspace_id, document_id)
            return self.store.get_document(workspace_id, document_id)
        self._schedule((job["id"], workspace_id, document_id), start_worker=start_worker)
        return self.store.get_document(workspace_id, document_id)

    def _process_job(self, job_id: str, workspace_id: str, document_id: str) -> None:
        if self._is_deleted(document_id):
            return
        doc = self.store.get_document(workspace_id, document_id)
        if doc is None:
            return

        if not self.store.mark_job_started(job_id, workspace_id, document_id):
            return
        try:
            storage_path = doc.get("storage_path")
            if not storage_path or not Path(storage_path).is_file():
                raise UnsupportedFormatError("Original file is unavailable. Upload it again.")

            result = parse_document(
                Path(storage_path),
                workspace_id=workspace_id,
                document_id=document_id,
                filename=doc["filename"],
                file_format=doc["format"],
                pdf_parser=self.settings.pdf_parser,
            )
            if not result.chunks and result.table is None:
                raise UnsupportedFormatError(
                    "No readable text or rows were extracted. Check the file."
                )

            if self._is_deleted(document_id):
                return

            if self.qdrant_index.enabled:
                self.qdrant_index.replace_document_vectors(
                    workspace_id=workspace_id,
                    document_id=document_id,
                    filename=doc["filename"],
                    file_format=doc["format"],
                    chunks=result.chunks,
                )

            if self._is_deleted(document_id):
                if self.qdrant_index.enabled:
                    self.qdrant_index.delete_document_vectors(
                        workspace_id=workspace_id, document_id=document_id
                    )
                return

            self.store.replace_document_content(
                workspace_id,
                document_id,
                result.chunks,
                result.table,
            )
            self.store.mark_job_finished(job_id, workspace_id, document_id, "ready")
        except Exception as exc:
            # Raw parser/storage/provider diagnostics can include private file
            # names, contents, local paths or credentials. Only explicitly
            # constructed input-validation messages are safe for the owner.
            logger.warning("Indexing failed (%s)", type(exc).__name__)
            if not self._is_deleted(document_id):
                message = (
                    str(exc).strip()[:500]
                    if isinstance(exc, UnsupportedFormatError)
                    else "Indexing failed. Check that the file is valid and retry."
                ) or "Indexing failed. Check the file and retry."
                self.store.mark_job_finished(
                    job_id, workspace_id, document_id, "failed", error_message=message
                )

    def wait_until_idle(self, timeout: float = 30.0) -> None:
        """Wait for queued jobs (primarily for tests)."""
        import time

        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks > 0 and time.monotonic() < deadline:
            time.sleep(0.02)

    def delete_document(self, workspace_id: str, document_id: str) -> dict[str, Any] | None:
        """Remove document DB rows, chunks, table rows, Qdrant vectors, and stored file."""
        with self._deleted_lock:
            doc = self.store.delete_document(workspace_id, document_id)
            if doc is None:
                return None
            self._deleted_ids.add(document_id)
        try:
            self.qdrant_index.delete_document_vectors(
                workspace_id=workspace_id, document_id=document_id
            )
        except Exception as exc:
            logger.warning("Could not delete Qdrant vectors (%s)", type(exc).__name__)
        storage_path = doc.get("storage_path")
        if storage_path:
            target = Path(storage_path).resolve()
            if target.is_relative_to(self._files_root):
                target.unlink(missing_ok=True)
                parent = target.parent
                if parent.is_dir() and parent.is_relative_to(self._files_root):
                    try:
                        parent.rmdir()
                    except OSError:
                        pass
        return doc
