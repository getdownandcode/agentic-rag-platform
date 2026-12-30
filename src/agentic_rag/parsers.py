"""Multi-format document parsers (PDF, DOCX, Markdown, TXT, CSV) with rich provenance."""

from __future__ import annotations

import csv
import hashlib
import io
import re
import shutil
import subprocess
import time
import uuid
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from agentic_rag.table_identifiers import is_identifier_column
from agentic_rag.table_text import format_evidence_row, inline_table_text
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
_MAX_DOCX_UNCOMPRESSED_BYTES = 32 * 1024 * 1024
_MAX_DOCX_MEMBERS = 2048
_MAX_PDF_PAGES = 300
_MAX_PDF_PAGE_CHARS = 100_000
_MAX_PDF_TEXT_CHARS = 2_000_000
_MAX_PDF_OUTPUT_BYTES = 8 * 1024 * 1024
_MAX_PDF_STREAM_BYTES = 16 * 1024 * 1024
_MAX_PDF_EXTRACTION_SECONDS = 45.0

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
    if file_format == "docx":
        if not content[:4].startswith(b"PK"):
            raise UnsupportedFormatError("File does not appear to be a valid DOCX archive.")
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                files = archive.infolist()
                if (
                    len(files) > _MAX_DOCX_MEMBERS
                    or sum(f.file_size for f in files) > _MAX_DOCX_UNCOMPRESSED_BYTES
                ):
                    raise UnsupportedFormatError("DOCX contents exceed the safe extraction limits.")
                if "word/document.xml" not in archive.namelist():
                    raise UnsupportedFormatError("DOCX is missing its main document.")
        except zipfile.BadZipFile as exc:
            raise UnsupportedFormatError(
                "File does not appear to be a valid DOCX archive."
            ) from exc
    if file_format in {"txt", "md", "csv"} and b"\x00" in content:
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
    if max_chars < 1:
        raise ValueError("max_chars must be positive.")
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
    # Very long unbroken tokens and paragraph overlap can exceed max_chars. Keep
    # their complete text, but never feed an unbounded chunk to the index/model.
    overlap = max(0, min(overlap_chars, max_chars // 3))
    bounded: list[str] = []
    for chunk in chunks:
        if len(chunk) <= max_chars:
            bounded.append(chunk)
        else:
            start = 0
            while start < len(chunk):
                bounded.append(chunk[start : start + max_chars])
                if start + max_chars >= len(chunk):
                    break
                start += max_chars - overlap
    return bounded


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


def _check_pdf_page_count(count: int) -> None:
    if count > _MAX_PDF_PAGES:
        raise UnsupportedFormatError(
            f"PDF contains more than {_MAX_PDF_PAGES} pages. Split it into smaller documents."
        )


def _check_pdf_text_limit(raw_page: str, total_chars: int) -> int:
    total = total_chars + len(raw_page)
    if len(raw_page) > _MAX_PDF_PAGE_CHARS or total > _MAX_PDF_TEXT_CHARS:
        raise UnsupportedFormatError(
            "PDF text exceeds the safe extraction limit. Split the document."
        )
    return total


def _run_pdf_text_process(command: list[str]) -> str | None:
    """Drain only bounded output; kill a slow or oversized extractor without retaining stderr."""
    deadline = time.monotonic() + _MAX_PDF_EXTRACTION_SECONDS
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        assert proc.stdout is not None
        # A blocking pipe read runs separately so the same hard timeout also
        # applies on platforms where selectors cannot wait on subprocess pipes.
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(proc.stdout.read, _MAX_PDF_OUTPUT_BYTES + 1)
            try:
                raw = future.result(timeout=max(0, deadline - time.monotonic()))
                if len(raw) > _MAX_PDF_OUTPUT_BYTES:
                    raise UnsupportedFormatError(
                        "PDF text exceeds the safe extraction limit. Split the document."
                    )
                proc.wait(timeout=max(0, deadline - time.monotonic()))
            except (TimeoutError, subprocess.TimeoutExpired) as exc:
                raise UnsupportedFormatError(
                    "PDF extraction exceeded its time limit. Split the document."
                ) from exc
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            if proc.returncode != 0:
                return None
            return raw.decode("utf-8", errors="replace")


@contextmanager
def _bounded_pdf_reader(path: Path) -> Iterator[Any]:
    """Apply pypdf's scoped security limits without changing other readers globally."""
    from pypdf import PdfReader, apply_configuration
    from pypdf.errors import LimitReachedError, PdfReadError

    size = _MAX_PDF_STREAM_BYTES
    try:
        with apply_configuration(
            maximum_declared_stream_length=size,
            array_based_stream_maximum_output_length=size,
            jbig2_maximum_output_length=size,
            lzw_maximum_output_length=size,
            run_length_maximum_output_length=size,
            zlib_maximum_output_length=size,
            brotli_maximum_output_length=size,
            image_maximum_buffer_size=size,
            stream_decoding_work_maximum_length=4 * size,
            stream_parsing_work_maximum_count=300_000,
            page_tree_maximum_entries=max(1000, 8 * _MAX_PDF_PAGES),
            page_tree_maximum_depth=64,
            page_tree_maximum_page_entries=150_000,
            xform_maximum_invocations_per_extraction=1000,
        ):
            with PdfReader(
                str(path),
                xref_stream_maximum_entries=100_000,
                xref_rebuild_maximum_entries=100_000,
            ) as reader:
                if reader.is_encrypted:
                    raise UnsupportedFormatError(
                        "Password-protected PDFs are not supported. Upload an unlocked copy."
                    )
                _check_pdf_page_count(len(reader.pages))
                yield reader
    except (LimitReachedError, MemoryError, RecursionError) as exc:
        raise UnsupportedFormatError(
            "PDF exceeds the safe extraction limits. Split the document."
        ) from exc
    except PdfReadError as exc:
        raise UnsupportedFormatError("PDF is malformed or could not be read safely.") from exc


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
    # Request one extra page to detect oversized PDFs instead of silently
    # truncating them or processing arbitrarily many pages.
    output = _run_pdf_text_process(
        [
            pdftotext,
            "-enc",
            "UTF-8",
            "-layout",
            "-f",
            "1",
            "-l",
            str(_MAX_PDF_PAGES + 1),
            str(path),
            "-",
        ]
    )
    if output is None:
        return []

    raw_pages = output.split("\f")
    if raw_pages and not raw_pages[-1].strip():
        raw_pages.pop()  # pdftotext writes a closing page delimiter.
    _check_pdf_page_count(len(raw_pages))
    chunks: list[StoredChunkInput] = []
    total_chars = 0
    for page_no, raw_page in enumerate(raw_pages, start=1):
        total_chars = _check_pdf_text_limit(raw_page, total_chars)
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
    chunks: list[StoredChunkInput] = []
    total_chars = 0
    deadline = time.monotonic() + _MAX_PDF_EXTRACTION_SECONDS
    try:
        with _bounded_pdf_reader(path) as reader:
            for page_no, page in enumerate(reader.pages, start=1):
                if time.monotonic() > deadline:
                    raise UnsupportedFormatError(
                        "PDF extraction exceeded its time limit. Split the document."
                    )
                raw_page = page.extract_text() or ""
                if time.monotonic() > deadline:
                    raise UnsupportedFormatError(
                        "PDF extraction exceeded its time limit. Split the document."
                    )
                total_chars = _check_pdf_text_limit(raw_page, total_chars)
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
    except ImportError:
        return []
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

    # Even the optional local advanced parser must respect the PDF page cap.
    with _bounded_pdf_reader(path):
        pass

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
    page_lengths: dict[int, int] = {}
    total_chars = 0
    for item in doc_chunks:
        _check_pdf_page_count(item.page)
        total_chars = _check_pdf_text_limit(item.text, total_chars)
        page_lengths[item.page] = page_lengths.get(item.page, 0) + len(item.text)
        if page_lengths[item.page] > _MAX_PDF_PAGE_CHARS:
            raise UnsupportedFormatError(
                "PDF text exceeds the safe extraction limit. Split the document."
            )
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
    try:
        return _parse_pdf_docling(
            path,
            workspace_id=workspace_id,
            document_id=document_id,
            filename=filename,
            max_chars=max_chars,
        )
    except ImportError as exc:
        raise UnsupportedFormatError(
            "No readable PDF text was found. Upload a searchable PDF or run OCR before uploading."
        ) from exc


def _normalize_headers(raw_headers: list[str]) -> list[str]:
    names = [header.strip() or f"column_{idx}" for idx, header in enumerate(raw_headers, start=1)]
    reserved = {name.casefold() for name in names}
    seen: set[str] = set()
    cleaned: list[str] = []
    next_suffix: dict[str, int] = {}
    for name in names:
        key = name.casefold()
        if key not in seen:
            chosen = name
        else:
            suffix = next_suffix.get(key, 2)
            chosen = f"{name}_{suffix}"
            while chosen.casefold() in reserved or chosen.casefold() in seen:
                suffix += 1
                chosen = f"{name}_{suffix}"
            next_suffix[key] = suffix + 1
        seen.add(chosen.casefold())
        cleaned.append(chosen)
    return cleaned


def _read_utf8_text(path: Path) -> str:
    # Reject conversion loss instead of silently changing names, amounts or
    # evidence. Preserve original quoted CSV line breaks, including CRLF.
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            text = source.read()
    except UnicodeDecodeError:
        raise UnsupportedFormatError("Text must use valid UTF-8 encoding.") from None
    if "\x00" in text:
        raise UnsupportedFormatError("Text contains binary NUL bytes.")
    return text


def _parse_csv(
    path: Path,
    *,
    workspace_id: str,
    document_id: str,
    rows_per_chunk: int = 12,
) -> ParseResult:
    raw_text = _read_utf8_text(path)
    try:
        raw_rows = list(csv.reader(io.StringIO(raw_text, newline=""), strict=True))
    except csv.Error:
        raise UnsupportedFormatError(
            "CSV has malformed quoting or an oversized field. Export a valid CSV file."
        ) from None
    if not raw_rows:
        return ParseResult(chunks=[], table=None)

    headers = _normalize_headers(raw_rows[0])
    parsed_rows: list[tuple[int, dict[str, str]]] = []
    numeric_hits: dict[str, int] = {col: 0 for col in headers}
    non_empty_counts: dict[str, int] = {col: 0 for col in headers}

    for row_number, raw_row in enumerate(raw_rows[1:], start=2):
        if not any(cell.strip() for cell in raw_row):
            continue
        if len(raw_row) > len(headers) and any(cell.strip() for cell in raw_row[len(headers) :]):
            raise UnsupportedFormatError(
                f"CSV row {row_number} has values beyond the header columns."
            )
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
        if not is_identifier_column(col)
        and non_empty_counts[col] > 0
        and numeric_hits[col] == non_empty_counts[col]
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
        lines = ["Columns: " + ", ".join(inline_table_text(header) for header in headers)]
        for row_num, rec in batch:
            lines.append(format_evidence_row(row_num, rec, skip_empty=True))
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
        raw = _read_utf8_text(path)
        return ParseResult(
            chunks=_parse_markdown_lines(
                raw, workspace_id=workspace_id, document_id=document_id, max_chars=max_chars
            )
        )
    if file_format == "txt":
        raw = _read_utf8_text(path)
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
