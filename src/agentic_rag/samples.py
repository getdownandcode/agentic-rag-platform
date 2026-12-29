"""Bundled HarborDesk documents and the historical Microsoft sample loader."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

from agentic_rag.parsers import (
    FORMAT_MEDIA_TYPES,
    detect_format,
    make_workspace_chunk_id,
    parse_document,
)
from agentic_rag.workspace_store import (
    StoredChunkInput,
    StoredTableInput,
    WorkspaceStore,
    validate_workspace_id,
)

SAMPLE_COLLECTION = "microsoft-10k"
READONLY_SAMPLE_WORKSPACE_ID = "sample"
HARBORDESK_SAMPLE_COLLECTION = "harbordesk"
HARBORDESK_SAMPLE_NAME = "HarborDesk Sample"
_HARBORDESK_FILENAMES = (
    "harbordesk-pricing-sla-2026.pdf",
    "harbordesk-enterprise-addendum.docx",
    "harbordesk-security-handbook.md",
    "harbordesk-incident-runbook.txt",
    "harbordesk-q3-cloud-spend.csv",
)


def _strip_fragment(url: str | None) -> str | None:
    if not url:
        return None
    return url.split("#", 1)[0] or None


def _load_chunks_by_year(demo_data_dir: Path) -> dict[int, list[dict[str, Any]]]:
    chunks_path = demo_data_dir / "chunks.jsonl"
    if not chunks_path.is_file():
        return {}
    by_year: dict[int, list[dict[str, Any]]] = {}
    for line in chunks_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        item = json.loads(raw)
        year_val = item.get("year")
        if not isinstance(year_val, int):
            continue
        by_year.setdefault(year_val, []).append(item)
    return dict(sorted(by_year.items()))


def _render_year_markdown(year: int, entries: list[dict[str, Any]]) -> str:
    company = str(entries[0].get("company") or "Microsoft Corporation")
    lines = [f"# {company} FY{year} Form 10-K Summary", ""]
    for entry in entries:
        title = str(entry.get("title") or f"FY{year} Form 10-K")
        page = entry.get("page")
        heading = f"## {title}" + (f" (Page {page})" if isinstance(page, int) else "")
        lines.append(heading)
        lines.append("")
        lines.append(str(entry.get("text") or "").strip())
        if entry.get("url"):
            lines.append("")
            lines.append(f"Source: {entry['url']}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _build_year_chunks(
    *,
    workspace_id: str,
    document_id: str,
    year: int,
    entries: list[dict[str, Any]],
) -> list[StoredChunkInput]:
    chunks: list[StoredChunkInput] = []
    for idx, entry in enumerate(entries):
        text = str(entry.get("text") or "").strip()
        if not text:
            continue
        title = str(entry.get("title") or f"Microsoft FY{year} Form 10-K").strip()
        section = title.split("|", 1)[1].strip() if "|" in title else title
        page = entry.get("page") if isinstance(entry.get("page"), int) else None
        url = entry.get("url") if isinstance(entry.get("url"), str) else None
        location_label = f"Page {page}" if page is not None else section
        chunks.append(
            StoredChunkInput(
                id=make_workspace_chunk_id(workspace_id, document_id, idx, text),
                text=text,
                page=page,
                section=section,
                heading_path=title,
                location_label=location_label,
                metadata={
                    "sample_collection": SAMPLE_COLLECTION,
                    "source_url": url,
                    "company": entry.get("company"),
                    "year": year,
                },
            )
        )
    return chunks


def _deterministic_sample_doc_id(workspace_id: str, key: str) -> str:
    return uuid.uuid5(uuid.NAMESPACE_URL, f"sample:{workspace_id}:{key}").hex


def _enrich_csv_chunks(
    chunks: list[StoredChunkInput],
    table: StoredTableInput | None,
) -> list[StoredChunkInput]:
    row_urls: dict[int, str] = {}
    if table is not None:
        for row_num, rec in table.rows:
            src = str(rec.get("source_url") or "").strip()
            if src:
                row_urls[row_num] = src

    enriched: list[StoredChunkInput] = []
    for chunk in chunks:
        chunk_meta = dict(chunk.metadata or {})
        chunk_meta["sample_collection"] = SAMPLE_COLLECTION
        if chunk.row_start is not None:
            for rn in range(chunk.row_start, (chunk.row_end or chunk.row_start) + 1):
                if rn in row_urls:
                    chunk_meta["source_url"] = row_urls[rn]
                    break
        enriched.append(
            StoredChunkInput(
                id=chunk.id,
                text=chunk.text,
                page=chunk.page,
                section=chunk.section,
                heading_path=chunk.heading_path,
                row_start=chunk.row_start,
                row_end=chunk.row_end,
                location_label=chunk.location_label,
                metadata=chunk_meta,
            )
        )
    return enriched


def load_microsoft_sample_into_workspace(
    store: WorkspaceStore,
    workspace_id: str,
    demo_data_dir: Path,
) -> list[dict[str, Any]]:
    """Idempotently load optional Microsoft 10-K sample documents into a workspace."""
    wid = validate_workspace_id(workspace_id)
    store.ensure_workspace(wid)
    base_dir = demo_data_dir.resolve()
    loaded: list[dict[str, Any]] = []

    by_year = _load_chunks_by_year(base_dir)
    for year, entries in by_year.items():
        if not entries:
            continue
        short_yr = str(year)[-2:]
        filename = f"microsoft-fy{short_yr}-10k-summary.md"
        md_text = _render_year_markdown(year, entries)
        md_bytes = md_text.encode("utf-8")
        digest = hashlib.sha256(md_bytes).hexdigest()

        existing = store.find_document_by_hash(wid, digest)
        if existing is not None:
            loaded.append(existing)
            continue

        base_url = _strip_fragment(
            next((e.get("url") for e in entries if isinstance(e.get("url"), str)), None)
        )
        doc_id = _deterministic_sample_doc_id(wid, filename)
        doc_meta: dict[str, Any] = {
            "sample_collection": SAMPLE_COLLECTION,
            "company": entries[0].get("company") or "Microsoft Corporation",
            "year": year,
        }
        if base_url:
            doc_meta["source_url"] = base_url

        doc = store.create_document(
            workspace_id=wid,
            filename=filename,
            file_format="md",
            media_type=FORMAT_MEDIA_TYPES["md"],
            sha256=digest,
            size_bytes=len(md_bytes),
            storage_path=None,
            metadata=doc_meta,
            status="indexing",
            document_id=doc_id,
        )
        chunks = _build_year_chunks(
            workspace_id=wid,
            document_id=doc["id"],
            year=year,
            entries=entries,
        )
        ready_doc = store.replace_document_content(wid, doc["id"], chunks, table=None)
        if ready_doc is not None:
            loaded.append(ready_doc)

    csv_path = base_dir / "financials.csv"
    if csv_path.is_file():
        csv_bytes = csv_path.read_bytes()
        digest = hashlib.sha256(csv_bytes).hexdigest()
        existing_csv = store.find_document_by_hash(wid, digest)
        if existing_csv is not None:
            loaded.append(existing_csv)
        else:
            filename = "microsoft-financials.csv"
            doc_id = _deterministic_sample_doc_id(wid, filename)
            doc_meta = {
                "sample_collection": SAMPLE_COLLECTION,
                "source_url": "/demo/financials.csv",
            }
            doc = store.create_document(
                workspace_id=wid,
                filename=filename,
                file_format="csv",
                media_type=FORMAT_MEDIA_TYPES["csv"],
                sha256=digest,
                size_bytes=len(csv_bytes),
                storage_path=None,
                metadata=doc_meta,
                status="indexing",
                document_id=doc_id,
            )
            parsed = parse_document(
                csv_path,
                workspace_id=wid,
                document_id=doc["id"],
                filename=filename,
                file_format="csv",
            )
            enriched_chunks = _enrich_csv_chunks(parsed.chunks, parsed.table)
            ready_csv = store.replace_document_content(
                wid,
                doc["id"],
                enriched_chunks,
                table=parsed.table,
            )
            if ready_csv is not None:
                loaded.append(ready_csv)

    return loaded


def harbordesk_sample_files(sample_data_dir: Path) -> list[Path]:
    """Return the bundled source files in display order."""
    base_dir = sample_data_dir.resolve()
    return [path for name in _HARBORDESK_FILENAMES if (path := base_dir / name).is_file()]


def build_harbordesk_sample_store(sample_data_dir: Path) -> WorkspaceStore:
    """Index the bundled sample once in a dedicated in-memory FTS5 store."""
    wid = READONLY_SAMPLE_WORKSPACE_ID
    store = WorkspaceStore(":memory:")
    try:
        store.ensure_workspace(wid, HARBORDESK_SAMPLE_NAME, is_sample=True)
        for path in reversed(harbordesk_sample_files(sample_data_dir)):
            doc_id = path.stem
            file_format = detect_format(path.name)
            content = path.read_bytes()
            parsed = parse_document(
                path,
                workspace_id=wid,
                document_id=doc_id,
                filename=path.name,
                file_format=file_format,
            )
            store.create_document(
                workspace_id=wid,
                filename=path.name,
                file_format=file_format,
                media_type=FORMAT_MEDIA_TYPES[file_format],
                sha256=hashlib.sha256(content).hexdigest(),
                size_bytes=len(content),
                storage_path=str(path),
                metadata={"sample_collection": HARBORDESK_SAMPLE_COLLECTION},
                status="indexing",
                document_id=doc_id,
            )
            store.replace_document_content(wid, doc_id, parsed.chunks, parsed.table)
    except Exception:
        store.close()
        raise
    return store
