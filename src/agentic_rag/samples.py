"""Optional Microsoft 10-K sample loader and read-only demo descriptors."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

from agentic_rag.parsers import FORMAT_MEDIA_TYPES, make_workspace_chunk_id, parse_document
from agentic_rag.workspace_store import (
    StoredChunkInput,
    StoredTableInput,
    WorkspaceStore,
    validate_workspace_id,
)

SAMPLE_COLLECTION = "microsoft-10k"
READONLY_SAMPLE_WORKSPACE_ID = "sample"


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


def describe_readonly_sample_documents(demo_data_dir: Path) -> list[dict[str, Any]]:
    """Return read-only sample document descriptors without writing anything to disk."""
    base_dir = demo_data_dir.resolve()
    docs: list[dict[str, Any]] = []

    by_year = _load_chunks_by_year(base_dir)
    for year, entries in by_year.items():
        if not entries:
            continue
        short_yr = str(year)[-2:]
        filename = f"microsoft-fy{short_yr}-10k-summary.md"
        md_bytes = _render_year_markdown(year, entries).encode("utf-8")
        base_url = _strip_fragment(
            next((e.get("url") for e in entries if isinstance(e.get("url"), str)), None)
        )
        doc_meta: dict[str, Any] = {
            "sample_collection": SAMPLE_COLLECTION,
            "company": entries[0].get("company") or "Microsoft Corporation",
            "year": year,
        }
        if base_url:
            doc_meta["source_url"] = base_url
        docs.append(
            {
                "id": f"sample-msft-fy{short_yr}",
                "workspace_id": READONLY_SAMPLE_WORKSPACE_ID,
                "filename": filename,
                "format": "md",
                "media_type": FORMAT_MEDIA_TYPES["md"],
                "sha256": hashlib.sha256(md_bytes).hexdigest(),
                "size_bytes": len(md_bytes),
                "status": "ready",
                "error_message": None,
                "chunk_count": sum(1 for e in entries if str(e.get("text") or "").strip()),
                "table_row_count": 0,
                "metadata": doc_meta,
                "created_at": "",
                "updated_at": "",
                "indexed_at": "",
            }
        )

    csv_path = base_dir / "financials.csv"
    if csv_path.is_file():
        csv_bytes = csv_path.read_bytes()
        parsed = parse_document(
            csv_path,
            workspace_id=READONLY_SAMPLE_WORKSPACE_ID,
            document_id="sample-msft-financials",
            filename="microsoft-financials.csv",
            file_format="csv",
        )
        row_count = len(parsed.table.rows) if parsed.table is not None else 0
        docs.append(
            {
                "id": "sample-msft-financials",
                "workspace_id": READONLY_SAMPLE_WORKSPACE_ID,
                "filename": "microsoft-financials.csv",
                "format": "csv",
                "media_type": FORMAT_MEDIA_TYPES["csv"],
                "sha256": hashlib.sha256(csv_bytes).hexdigest(),
                "size_bytes": len(csv_bytes),
                "status": "ready",
                "error_message": None,
                "chunk_count": len(parsed.chunks),
                "table_row_count": row_count,
                "metadata": {
                    "sample_collection": SAMPLE_COLLECTION,
                    "source_url": "/demo/financials.csv",
                },
                "created_at": "",
                "updated_at": "",
                "indexed_at": "",
            }
        )

    return docs


def build_readonly_sample_preview(
    demo_data_dir: Path,
    document_id: str,
    *,
    page: int | None = None,
    section: str | None = None,
    row: int | None = None,
    excerpt: str | None = None,
) -> dict[str, Any] | None:
    """Build a citation preview payload for read-only sample documents without disk writes."""
    docs = describe_readonly_sample_documents(demo_data_dir)
    doc = next((d for d in docs if d["id"] == document_id), None)
    if doc is None:
        return None

    base_dir = demo_data_dir.resolve()
    if document_id == "sample-msft-financials":
        csv_path = base_dir / "financials.csv"
        if not csv_path.is_file():
            return None
        parsed = parse_document(
            csv_path,
            workspace_id=READONLY_SAMPLE_WORKSPACE_ID,
            document_id=document_id,
            filename=doc["filename"],
            file_format="csv",
        )
        if parsed.table is None:
            return None
        columns = parsed.table.columns
        rows = parsed.table.rows
        table_rows = [
            {
                "row_number": rn,
                "values": [data.get(col, "") for col in columns],
                "data": data,
                "highlighted": row is not None and rn == row,
            }
            for rn, data in rows[:60]
        ]
        location_label = f"Row {row}" if row is not None else f"{len(rows)} rows"
        return {
            "document": doc,
            "location_label": location_label,
            "format": "csv",
            "page": None,
            "section": None,
            "row_start": row,
            "row_end": row,
            "highlight_excerpt": excerpt,
            "blocks": [],
            "table": {
                "columns": columns,
                "numeric_columns": parsed.table.numeric_columns,
                "total_rows": len(rows),
                "rows": table_rows,
            },
            "content_url": "/demo/financials.csv",
        }

    by_year = _load_chunks_by_year(base_dir)
    target_year = doc["metadata"].get("year")
    entries = by_year.get(target_year, []) if isinstance(target_year, int) else []
    chunks = _build_year_chunks(
        workspace_id=READONLY_SAMPLE_WORKSPACE_ID,
        document_id=document_id,
        year=target_year if isinstance(target_year, int) else 0,
        entries=entries,
    )
    excerpt_norm = (excerpt or "").strip().lower()
    section_norm = (section or "").strip().lower()
    blocks: list[dict[str, Any]] = []
    first_match: StoredChunkInput | None = None
    for chunk in chunks:
        sec_val = (chunk.section or "").lower()
        hp_val = (chunk.heading_path or "").lower()
        matched = bool(
            (page is not None and chunk.page == page)
            or (section_norm and (section_norm == sec_val or section_norm in hp_val))
            or (excerpt_norm and excerpt_norm in chunk.text.lower())
        )
        if matched and first_match is None:
            first_match = chunk
        blocks.append(
            {
                "id": chunk.id,
                "text": chunk.text,
                "page": chunk.page,
                "section": chunk.section,
                "heading": chunk.heading_path or chunk.section,
                "line_start": None,
                "line_end": None,
                "location_label": chunk.location_label,
                "highlighted": matched,
            }
        )

    matched_url = (
        first_match.metadata.get("source_url")
        if first_match and first_match.metadata
        else doc["metadata"].get("source_url")
    )
    return {
        "document": doc,
        "location_label": first_match.location_label if first_match else doc["filename"],
        "format": "md",
        "page": first_match.page if first_match else page,
        "section": first_match.section if first_match else section,
        "row_start": None,
        "row_end": None,
        "highlight_excerpt": excerpt,
        "blocks": blocks,
        "table": None,
        "content_url": matched_url,
    }


def get_readonly_sample_markdown(demo_data_dir: Path, document_id: str) -> tuple[str, str] | None:
    """Return (filename, markdown_text) for a read-only sample summary document."""
    by_year = _load_chunks_by_year(demo_data_dir.resolve())
    for year, entries in by_year.items():
        short_yr = str(year)[-2:]
        if document_id == f"sample-msft-fy{short_yr}":
            return (
                f"microsoft-fy{short_yr}-10k-summary.md",
                _render_year_markdown(year, entries),
            )
    return None
