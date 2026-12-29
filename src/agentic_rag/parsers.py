"""Multi-format document parsers (PDF, DOCX, Markdown, TXT, CSV) with rich provenance."""

from __future__ import annotations

import csv
import hashlib
import re
import shutil
import subprocess
import uuid
import zipfile
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from agentic_rag.workspace_store import StoredChunkInput, StoredTableInput

SUPPORTED_FORMATS: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".md": "md",
    ".markdown": "md",
    ".txt": "txt",
    ".csv": "csv",
}

FORMAT_MEDIA_TYPES: dict[str, str] = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "md": "text/markdown; charset=utf-8",
    "txt": "text/plain; charset=utf-8",
    "csv": "text/csv; charset=utf-8",
}

_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_EQUALS_HEADING_RE = re.compile(r"^={2,}\s*(.+?)\s*={2,}$")
_NUMBERED_HEADING_RE = re.compile(r"^\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,80}$")
_TOP_LEVEL_PDF_HEADING_RE = re.compile(r"^\d+\.\s+[A-Z][^\n]{2,78}$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_NUMERIC_CLEAN_RE = re.compile(r"^[+-]?\$?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?$")
_CHUNK_NAMESPACE = uuid.UUID("72b4e5a1-3c9f-51d0-9b48-11f90c2e6a42")


class UnsupportedFormatError(ValueError):
    """Raised when an uploaded file format is unsupported or invalid."""


@dataclass(frozen=True, slots=True)
class ParseResult:
    """Extracted text chunks and optional structured table from a single document."""

    chunks: list[StoredChunkInput]
    table: StoredTableInput | None = None


def sanitize_filename(raw_name: str) -> str:
    """Return a clean, single-segment filename without traversal or control characters."""
    cleaned = _CONTROL_RE.sub("", (raw_name or "").replace("\\", "/")).strip()
    base = cleaned.split("/")[-1].strip()
    base = base.strip(".")
    if not base:
        return "document.txt"
    safe = re.sub(r"[^A-Za-z0-9._() -]+", "_", base).strip()
    return (safe or "document.txt")[:180]


def detect_format(filename: str) -> str:
    """Map filename extension to a normalized supported format identifier."""
    suffix = Path(filename).suffix.lower()
    fmt = SUPPORTED_FORMATS.get(suffix)
    if fmt is None:
        supported = ", ".join(sorted(SUPPORTED_FORMATS))
        raise UnsupportedFormatError(
            f"Unsupported file extension {suffix or '(none)'!r}. Supported: {supported}."
        )
    return fmt


def validate_file_bytes(file_format: str, content: bytes) -> None:
    """Perform lightweight magic-byte and binary sanity validation."""
    if not content:
        raise UnsupportedFormatError("Uploaded file is empty.")
    if file_format == "pdf" and not content.lstrip()[:16].startswith(b"%PDF-"):
        raise UnsupportedFormatError(
            "File does not appear to be a valid PDF (%PDF- header missing)."
        )
    if file_format == "docx" and not content[:4].startswith(b"PK"):
        raise UnsupportedFormatError("File does not appear to be a valid DOCX archive.")
    if file_format in {"txt", "md", "csv"} and b"\x00" in content[:4096]:
        raise UnsupportedFormatError(f"Binary NUL bytes found in {file_format.upper()} file.")


def make_workspace_chunk_id(workspace_id: str, document_id: str, ord_idx: int, text: str) -> str:
    digest = hashlib.sha256(
        f"{workspace_id}:{document_id}:{ord_idx}:{text}".encode("utf-8")
    ).hexdigest()
    return str(uuid.uuid5(_CHUNK_NAMESPACE, digest))


def parse_numeric_value(raw: Any) -> Decimal | None:
    """Parse a clean numeric cell string (optionally with $, commas, or %) into Decimal."""
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw).strip()
    if not text:
        return None
    if not _NUMERIC_CLEAN_RE.fullmatch(text):
        return None
    normalized = text.replace("$", "").replace(",", "").replace("%", "").replace(" ", "")
    try:
        value = Decimal(normalized)
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def _split_long_block(text: str, *, max_chars: int = 1200, overlap_chars: int = 160) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_chars:
        return [stripped]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", stripped) if p.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    def flush() -> None:
        if current:
            chunks.append("\n\n".join(current).strip())

    for para in paragraphs:
        if len(para) > max_chars:
            flush()
            current = []
            current_len = 0
            words = para.split()
            buf: list[str] = []
            buf_len = 0
            for word in words:
                extra = len(word) if not buf else len(word) + 1
                if buf and buf_len + extra > max_chars:
                    piece = " ".join(buf)
                    chunks.append(piece)
                    overlap: list[str] = []
                    o_len = 0
                    for prev in reversed(buf):
                        add = len(prev) if not overlap else len(prev) + 1
                        if o_len + add > min(overlap_chars, max_chars // 3):
                            break
                        overlap.append(prev)
                        o_len += add
                    buf = list(reversed(overlap))
                    buf_len = sum(len(w) for w in buf) + max(0, len(buf) - 1)
                buf.append(word)
                buf_len += len(word) if len(buf) == 1 else len(word) + 1
            if buf:
                chunks.append(" ".join(buf))
            continue

        added = len(para) if not current else len(para) + 2
        if current and current_len + added > max_chars:
            flush()
            tail = current[-1] if overlap_chars > 0 and len(current[-1]) <= overlap_chars else ""
            current = [tail] if tail else []
            current_len = len(tail)
        current.append(para)
        current_len += len(para) if len(current) == 1 else len(para) + 2

    flush()
    return chunks


def _looks_like_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 90:
        return False
    if _NUMBERED_HEADING_RE.match(s):
        return True
    if s.endswith((".", ",", ";", "!", "?")):
        return False
    words = s.split()
    if 1 <= len(words) <= 8 and (s.isupper() or s.istitle()):
        return True
    return False


def _parse_markdown_lines(
    raw_text: str,
    *,
    workspace_id: str,
    document_id: str,
    max_chars: int = 1200,
) -> list[StoredChunkInput]:
    lines = raw_text.splitlines()
    heading_stack: list[tuple[int, str]] = []
    sections: list[tuple[str | None, str | None, int, int, list[str]]] = []
    current_lines: list[str] = []
    section_start = 1

    def flush_section(end_line: int) -> None:
        text = "\n".join(current_lines).strip()
        if not text:
            return
        heading_path = " > ".join(title for _, title in heading_stack) or None
        section_name = heading_stack[-1][1] if heading_stack else None
        sections.append(
            (section_name, heading_path, section_start, max(section_start, end_line), [text])
        )

    for line_no, line in enumerate(lines, start=1):
        match = _ATX_HEADING_RE.match(line.strip())
        if match:
            flush_section(line_no - 1)
            current_lines = []
            level = len(match.group(1))
            title = match.group(2).strip()
            heading_stack = [(lvl, t) for lvl, t in heading_stack if lvl < level]
            heading_stack.append((level, title))
            section_start = line_no
            current_lines.append(line)
        else:
            current_lines.append(line)
    flush_section(len(lines) or 1)

    chunks: list[StoredChunkInput] = []
    for section_name, heading_path, start_ln, end_ln, body_parts in sections:
        joined = "\n".join(body_parts)
        for piece in _split_long_block(joined, max_chars=max_chars):
            loc = (
                f"Section: {heading_path} (lines {start_ln}-{end_ln})"
                if heading_path
                else f"Lines {start_ln}-{end_ln}"
            )
            chunks.append(
                StoredChunkInput(
                    id=make_workspace_chunk_id(workspace_id, document_id, len(chunks), piece),
                    text=piece,
                    section=section_name,
                    heading_path=heading_path,
                    location_label=loc,
                    metadata={"line_start": start_ln, "line_end": end_ln},
                )
            )
    return chunks


def _parse_plain_text(
    raw_text: str,
    *,
    workspace_id: str,
    document_id: str,
    max_chars: int = 1200,
) -> list[StoredChunkInput]:
    lines = raw_text.splitlines()
    blocks: list[tuple[str | None, int, int, str]] = []
    current_heading: str | None = None
    buf: list[str] = []
    start_ln = 1

    def flush(end_ln: int) -> None:
        text = "\n".join(buf).strip()
        if text:
            blocks.append((current_heading, start_ln, max(start_ln, end_ln), text))

    for line_no, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            buf.append("")
            continue
        eq_match = _EQUALS_HEADING_RE.match(stripped)
        if eq_match:
            flush(line_no - 1)
            buf = [line]
            start_ln = line_no
            current_heading = eq_match.group(1).strip()
            continue
        prev_blank = (line_no == 1) or (not lines[line_no - 2].strip())
        next_blank = (line_no == len(lines)) or (not lines[line_no].strip())
        if prev_blank and next_blank and _looks_like_heading(stripped):
            flush(line_no - 1)
            buf = [stripped]
            start_ln = line_no
            current_heading = stripped
        else:
            if not buf:
                start_ln = line_no
            buf.append(line)
    flush(len(lines) or 1)

    chunks: list[StoredChunkInput] = []
    for heading, s_ln, e_ln, text in blocks:
        for piece in _split_long_block(text, max_chars=max_chars):
            loc = f"Section: {heading} (lines {s_ln}-{e_ln})" if heading else f"Lines {s_ln}-{e_ln}"
            chunks.append(
                StoredChunkInput(
                    id=make_workspace_chunk_id(workspace_id, document_id, len(chunks), piece),
                    text=piece,
                    section=heading,
                    heading_path=heading,
                    location_label=loc,
                    metadata={"line_start": s_ln, "line_end": e_ln},
                )
            )
    return chunks


def _extract_docx_with_python_docx(path: Path) -> list[tuple[str | None, str | None, str]]:
    from docx import Document
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))
    heading_stack: list[tuple[int, str]] = []
    sections: list[tuple[str | None, str | None, list[str]]] = []
    current_lines: list[str] = []

    def flush() -> None:
        text = "\n\n".join(line for line in current_lines if line.strip()).strip()
        if text:
            sec = heading_stack[-1][1] if heading_stack else None
            hp = " > ".join(t for _, t in heading_stack) or None
            sections.append((sec, hp, [text]))

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name or "").strip() if para.style else ""
            heading_match = re.match(r"Heading\s+(\d+)", style_name, re.IGNORECASE)
            if heading_match:
                flush()
                current_lines = []
                level = int(heading_match.group(1))
                heading_stack = [(lvl, t) for lvl, t in heading_stack if lvl < level]
                heading_stack.append((level, text))
                current_lines.append(text)
            elif style_name.lower() == "title":
                flush()
                current_lines = []
                heading_stack = [(0, text)]
                current_lines.append(text)
            else:
                current_lines.append(text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            rows_md: list[str] = []
            for r_idx, row in enumerate(table.rows):
                cells = [cell.text.replace("\n", " ").strip() for cell in row.cells]
                rows_md.append("| " + " | ".join(cells) + " |")
                if r_idx == 0:
                    rows_md.append("| " + " | ".join("---" for _ in cells) + " |")
            if rows_md:
                current_lines.append("\n".join(rows_md))

    flush()
    return [(sec, hp, parts[0]) for sec, hp, parts in sections]


def _extract_docx_stdlib(path: Path) -> list[tuple[str | None, str | None, str]]:
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(path) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    body = root.find("w:body", ns)
    if body is None:
        return []
    heading_stack: list[tuple[int, str]] = []
    sections: list[tuple[str | None, str | None, str]] = []
    current_lines: list[str] = []

    def flush() -> None:
        text = "\n\n".join(current_lines).strip()
        if text:
            sec = heading_stack[-1][1] if heading_stack else None
            hp = " > ".join(t for _, t in heading_stack) or None
            sections.append((sec, hp, text))

    for elem in body:
        tag = elem.tag.split("}")[-1]
        if tag == "p":
            texts = [t.text or "" for t in elem.findall(".//w:t", ns)]
            text = "".join(texts).strip()
            if not text:
                continue
            pstyle = elem.find(".//w:pStyle", ns)
            val = pstyle.attrib.get(f"{{{ns['w']}}}val", "") if pstyle is not None else ""
            match = re.match(r"Heading(\d+)", val, re.IGNORECASE)
            if match:
                flush()
                current_lines = [text]
                level = int(match.group(1))
                heading_stack = [(lvl, t) for lvl, t in heading_stack if lvl < level]
                heading_stack.append((level, text))
            else:
                current_lines.append(text)
        elif tag == "tbl":
            rows_md: list[str] = []
            for r_idx, tr in enumerate(elem.findall("w:tr", ns)):
                cells = [
                    " ".join((t.text or "") for t in tc.findall(".//w:t", ns)).strip()
                    for tc in tr.findall("w:tc", ns)
                ]
                rows_md.append("| " + " | ".join(cells) + " |")
                if r_idx == 0:
                    rows_md.append("| " + " | ".join("---" for _ in cells) + " |")
            if rows_md:
                current_lines.append("\n".join(rows_md))

    flush()
    return sections


def _parse_docx(
    path: Path,
    *,
    workspace_id: str,
    document_id: str,
    max_chars: int = 1200,
) -> list[StoredChunkInput]:
    try:
        sections = _extract_docx_with_python_docx(path)
    except ImportError:
        sections = _extract_docx_stdlib(path)

    chunks: list[StoredChunkInput] = []
    for sec, heading_path, text in sections:
        for piece in _split_long_block(text, max_chars=max_chars):
            loc = f"Section: {heading_path}" if heading_path else "Document body"
            chunks.append(
                StoredChunkInput(
                    id=make_workspace_chunk_id(workspace_id, document_id, len(chunks), piece),
                    text=piece,
                    section=sec,
                    heading_path=heading_path,
                    location_label=loc,
                )
            )
    return chunks


def _split_pdf_page_sections(
    cleaned_lines: list[str],
    default_section: str | None,
) -> list[tuple[str | None, str]]:
    """Split a PDF page on blank-line-preceded top-level numbered headings when multiple exist."""
    heading_indices: list[int] = []
    for idx, raw_line in enumerate(cleaned_lines):
        stripped = raw_line.strip()
        if not stripped or stripped.endswith("."):
            continue
        prev_blank = idx == 0 or not cleaned_lines[idx - 1].strip()
        if prev_blank and _TOP_LEVEL_PDF_HEADING_RE.match(stripped):
            heading_indices.append(idx)

    if len(heading_indices) < 2:
        page_text = "\n".join(cleaned_lines).strip()
        return [(default_section, page_text)] if page_text else []

    sections: list[tuple[str | None, str]] = []
    preamble = "\n".join(cleaned_lines[: heading_indices[0]]).strip()
    if preamble:
        sections.append((default_section, preamble))
    for pos, start_idx in enumerate(heading_indices):
        end_idx = heading_indices[pos + 1] if pos + 1 < len(heading_indices) else len(cleaned_lines)
        heading_text = cleaned_lines[start_idx].strip()[:90]
        body = "\n".join(cleaned_lines[start_idx:end_idx]).strip()
        if body:
            sections.append((heading_text, body))
    return sections


def _page_text_to_chunks(
    raw_page: str,
    *,
    page_no: int,
    workspace_id: str,
    document_id: str,
    start_ord: int,
    max_chars: int,
) -> list[StoredChunkInput]:
    cleaned_lines = [line.rstrip() for line in raw_page.splitlines()]
    page_text = "\n".join(cleaned_lines).strip()
    if not page_text:
        return []
    nonempty_lines = [ln.strip() for ln in cleaned_lines if ln.strip()]
    default_section: str | None = None
    for candidate in nonempty_lines[:10]:
        if _NUMBERED_HEADING_RE.match(candidate):
            default_section = candidate[:90]
            break
        atx_match = _ATX_HEADING_RE.match(candidate)
        if atx_match:
            default_section = atx_match.group(2).strip()[:90]
            break
        eq_match = _EQUALS_HEADING_RE.match(candidate)
        if eq_match:
            default_section = eq_match.group(1).strip()[:90]
            break
    if default_section is None and nonempty_lines and _looks_like_heading(nonempty_lines[0]):
        default_section = nonempty_lines[0][:90]
    page_chunks: list[StoredChunkInput] = []
    for section, section_text in _split_pdf_page_sections(cleaned_lines, default_section):
        for piece in _split_long_block(section_text, max_chars=max_chars):
            loc = f"Page {page_no}" + (f" · {section}" if section else "")
            page_chunks.append(
                StoredChunkInput(
                    id=make_workspace_chunk_id(
                        workspace_id, document_id, start_ord + len(page_chunks), piece
                    ),
                    text=piece,
                    page=page_no,
                    section=section,
                    heading_path=section,
                    location_label=loc,
                )
            )
    return page_chunks


def _parse_pdf_pdftotext(
    path: Path,
    *,
    workspace_id: str,
    document_id: str,
    max_chars: int = 1200,
) -> list[StoredChunkInput]:
    pdftotext = shutil.which("pdftotext")
    if pdftotext is None:
        return []
    proc = subprocess.run(
        [pdftotext, "-layout", str(path), "-"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        return []

    raw_pages = proc.stdout.split("\f")
    chunks: list[StoredChunkInput] = []
    for page_no, raw_page in enumerate(raw_pages, start=1):
        chunks.extend(
            _page_text_to_chunks(
                raw_page,
                page_no=page_no,
                workspace_id=workspace_id,
                document_id=document_id,
                start_ord=len(chunks),
                max_chars=max_chars,
            )
        )
    return chunks


def _parse_pdf_pypdf(
    path: Path,
    *,
    workspace_id: str,
    document_id: str,
    max_chars: int = 1200,
) -> list[StoredChunkInput]:
    try:
        from pypdf import PdfReader
    except ImportError:
        return []
    reader = PdfReader(str(path))
    chunks: list[StoredChunkInput] = []
    for page_no, page in enumerate(reader.pages, start=1):
        raw_page = page.extract_text() or ""
        chunks.extend(
            _page_text_to_chunks(
                raw_page,
                page_no=page_no,
                workspace_id=workspace_id,
                document_id=document_id,
                start_ord=len(chunks),
                max_chars=max_chars,
            )
        )
    return chunks


def _parse_pdf_docling(
    path: Path,
    *,
    workspace_id: str,
    document_id: str,
    filename: str,
    max_chars: int = 1200,
) -> list[StoredChunkInput]:
    from agentic_rag.ingest import extract_chunks_from_pdf

    doc_chunks = extract_chunks_from_pdf(
        path,
        company="Workspace Document",
        year=2025,
        source_url=f"/api/workspaces/{workspace_id}/documents/{document_id}/content",
        title_prefix=Path(filename).stem,
        max_chars=max_chars,
        overlap_chars=150,
    )
    chunks: list[StoredChunkInput] = []
    for item in doc_chunks:
        section = item.title.strip() or None
        loc = f"Page {item.page}" + (f" · {section}" if section else "")
        chunks.append(
            StoredChunkInput(
                id=make_workspace_chunk_id(workspace_id, document_id, len(chunks), item.text),
                text=item.text,
                page=item.page,
                section=section,
                heading_path=section,
                location_label=loc,
            )
        )
    return chunks


def _parse_pdf(
    path: Path,
    *,
    workspace_id: str,
    document_id: str,
    filename: str,
    pdf_parser: str = "auto",
    max_chars: int = 1200,
) -> list[StoredChunkInput]:
    if pdf_parser == "docling":
        return _parse_pdf_docling(
            path,
            workspace_id=workspace_id,
            document_id=document_id,
            filename=filename,
            max_chars=max_chars,
        )
    chunks = _parse_pdf_pdftotext(
        path,
        workspace_id=workspace_id,
        document_id=document_id,
        max_chars=max_chars,
    )
    if chunks or pdf_parser == "pdftotext":
        return chunks
    chunks = _parse_pdf_pypdf(
        path,
        workspace_id=workspace_id,
        document_id=document_id,
        max_chars=max_chars,
    )
    if chunks:
        return chunks
    return _parse_pdf_docling(
        path,
        workspace_id=workspace_id,
        document_id=document_id,
        filename=filename,
        max_chars=max_chars,
    )


def _normalize_headers(raw_headers: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    cleaned: list[str] = []
    for idx, header in enumerate(raw_headers, start=1):
        name = header.strip() or f"column_{idx}"
        count = seen.get(name.lower(), 0)
        seen[name.lower()] = count + 1
        cleaned.append(name if count == 0 else f"{name}_{count + 1}")
    return cleaned


def _parse_csv(
    path: Path,
    *,
    workspace_id: str,
    document_id: str,
    rows_per_chunk: int = 12,
) -> ParseResult:
    raw_text = path.read_text(encoding="utf-8-sig", errors="replace")
    reader = csv.reader(raw_text.splitlines())
    raw_rows = list(reader)
    if not raw_rows:
        return ParseResult(chunks=[], table=None)

    headers = _normalize_headers(raw_rows[0])
    parsed_rows: list[tuple[int, dict[str, str]]] = []
    numeric_hits: dict[str, int] = {col: 0 for col in headers}
    non_empty_counts: dict[str, int] = {col: 0 for col in headers}

    for row_number, raw_row in enumerate(raw_rows[1:], start=2):
        if not any(cell.strip() for cell in raw_row):
            continue
        padded = list(raw_row) + [""] * max(0, len(headers) - len(raw_row))
        record: dict[str, str] = {}
        for col, val in zip(headers, padded[: len(headers)], strict=True):
            cleaned_val = val.strip()
            record[col] = cleaned_val
            if cleaned_val:
                non_empty_counts[col] += 1
                if parse_numeric_value(cleaned_val) is not None:
                    numeric_hits[col] += 1
        parsed_rows.append((row_number, record))

    numeric_columns = [
        col
        for col in headers
        if non_empty_counts[col] > 0 and numeric_hits[col] == non_empty_counts[col]
    ]

    table = StoredTableInput(
        columns=headers,
        numeric_columns=numeric_columns,
        rows=parsed_rows,
        header_row=1,
    )

    chunks: list[StoredChunkInput] = []
    for start in range(0, len(parsed_rows), rows_per_chunk):
        batch = parsed_rows[start : start + rows_per_chunk]
        r_start = batch[0][0]
        r_end = batch[-1][0]
        lines = [f"Columns: {', '.join(headers)}"]
        for row_num, rec in batch:
            formatted = ", ".join(f"{col}={rec[col]}" for col in headers if rec[col] != "")
            lines.append(f"Row {row_num}: {formatted}")
        text = "\n".join(lines)
        loc = f"Row {r_start}" if r_start == r_end else f"Rows {r_start}-{r_end}"
        chunks.append(
            StoredChunkInput(
                id=make_workspace_chunk_id(workspace_id, document_id, len(chunks), text),
                text=text,
                row_start=r_start,
                row_end=r_end,
                location_label=loc,
                metadata={"columns": headers, "numeric_columns": numeric_columns},
            )
        )

    return ParseResult(chunks=chunks, table=table)


def parse_document(
    path: Path,
    *,
    workspace_id: str,
    document_id: str,
    filename: str,
    file_format: str,
    pdf_parser: str = "auto",
    max_chars: int = 1200,
) -> ParseResult:
    """Parse an uploaded file into provenance-preserving chunks and an optional table."""
    if file_format == "csv":
        return _parse_csv(path, workspace_id=workspace_id, document_id=document_id)
    if file_format == "md":
        raw = path.read_text(encoding="utf-8-sig", errors="replace")
        return ParseResult(
            chunks=_parse_markdown_lines(
                raw, workspace_id=workspace_id, document_id=document_id, max_chars=max_chars
            )
        )
    if file_format == "txt":
        raw = path.read_text(encoding="utf-8-sig", errors="replace")
        return ParseResult(
            chunks=_parse_plain_text(
                raw, workspace_id=workspace_id, document_id=document_id, max_chars=max_chars
            )
        )
    if file_format == "docx":
        return ParseResult(
            chunks=_parse_docx(
                path, workspace_id=workspace_id, document_id=document_id, max_chars=max_chars
            )
        )
    if file_format == "pdf":
        return ParseResult(
            chunks=_parse_pdf(
                path,
                workspace_id=workspace_id,
                document_id=document_id,
                filename=filename,
                pdf_parser=pdf_parser,
                max_chars=max_chars,
            )
        )
    raise UnsupportedFormatError(f"Unsupported format: {file_format!r}")
