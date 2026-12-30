"""Workspace document presentation; callers must authorize document access first."""

from __future__ import annotations

import math
from typing import Any

from fastapi import HTTPException

from agentic_rag.workspace_store import WorkspaceStore

_PREVIEW_TABLE_WINDOW = 60
_PREVIEW_MAX_BLOCKS = 80


def _json_compatible(value: Any) -> Any:
    """Render legacy non-finite JSON as null rather than breaking an entire response."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _json_compatible(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_compatible(item) for item in value]
    return value


def public_document(doc: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-compatible document without internal filesystem paths."""
    cleaned = dict(doc)
    cleaned.pop("storage_path", None)
    # Older versions accepted JSON NaN/Infinity. Those records may still exist;
    # preserve the rest of the document and serialize invalid scalars as null.
    if "metadata" in cleaned:
        try:
            cleaned["metadata"] = _json_compatible(cleaned["metadata"])
        except RecursionError:
            cleaned["metadata"] = {}
    return cleaned


def reconstruct_markdown_from_chunks(filename: str, chunks: list[dict[str, Any]]) -> str:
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


def build_document_preview(
    *,
    store: WorkspaceStore,
    workspace_id: str,
    doc: dict[str, Any],
    page: int | None = None,
    section: str | None = None,
    row: int | None = None,
    row_end: int | None = None,
    excerpt: str | None = None,
    chunk_id: str | None = None,
) -> dict[str, Any]:
    """Build a bounded citation preview from the already-authorized document."""
    pub = public_document(doc)
    doc_id = doc["id"]
    doc_format = doc["format"]
    base_content_url = f"/api/workspaces/{workspace_id}/documents/{doc_id}/content"
    # Only internal legacy sample records may reference external source assets.
    # Uploaded originals always retain their workspace-scoped citation links.
    stored_original = bool(doc.get("storage_path"))
    doc_source_url = None if stored_original else (doc.get("metadata") or {}).get("source_url")

    chunks = store.list_document_chunks(workspace_id, doc_id)
    if chunk_id is not None:
        located = next((chunk for chunk in chunks if chunk["id"] == chunk_id), None)
        if located is None:
            raise HTTPException(404, "Citation location not found.")
        if doc_format == "csv":
            row, row_end = located["row_start"], located["row_end"]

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
        for chunk in chunks:
            r_start = chunk.get("row_start")
            r_end = chunk.get("row_end")
            if row is not None and r_start is not None and r_end is not None:
                if r_start <= row <= r_end:
                    matched_start, matched_end = r_start, r_end
                    matched_chunk_url = (
                        None if stored_original else (chunk.get("metadata") or {}).get("source_url")
                    )
                    break
            if excerpt_norm and excerpt_norm in chunk["text"].lower():
                if r_start is not None and r_end is not None:
                    matched_start, matched_end = r_start, r_end
                matched_chunk_url = (
                    None if stored_original else (chunk.get("metadata") or {}).get("source_url")
                )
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

    excerpt_norm = (excerpt or "").strip().lower()
    section_norm = (section or "").strip().lower()
    matched_indices: list[int] = []
    for idx, chunk in enumerate(chunks):
        sec_val = (chunk.get("section") or "").lower()
        hp_val = (chunk.get("heading_path") or "").lower()
        is_match = (
            chunk["id"] == chunk_id
            if chunk_id is not None
            else bool(
                (page is not None and chunk.get("page") == page)
                or (section_norm and (section_norm == sec_val or section_norm in hp_val))
                or (excerpt_norm and excerpt_norm in chunk["text"].lower())
            )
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
        (first_match.get("metadata") or {}).get("source_url")
        if first_match and not stored_original
        else None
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
