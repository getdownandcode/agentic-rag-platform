"""Resource guards exercised with small, ordinary PDFs and harmless subprocesses."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest
from pypdf import PdfWriter, get_configuration
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from agentic_rag import parsers
from agentic_rag.parsers import UnsupportedFormatError, parse_document


def make_pdf(path: Path, pages: int = 1, text: str = "Simple ordinary text.", *, encrypted=False):
    with PdfWriter() as writer:
        for _ in range(pages):
            page = writer.add_blank_page(300, 300)
            font = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
            )
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 10 200 Td ({text}) Tj ET".encode("ascii"))
            page.replace_contents(stream)
        if encrypted:
            writer.encrypt("fictional-test-password")
        writer.write(path)


def parse(path, mode="auto"):
    return parse_document(
        path,
        workspace_id="fixture",
        document_id="test-pdf",
        filename=path.name,
        file_format="pdf",
        pdf_parser=mode,
    )


@pytest.mark.parametrize("mode", ["auto", "pdftotext", "docling"])
def test_page_limit_rejects_instead_of_silently_truncating(tmp_path, monkeypatch, mode):
    path = tmp_path / "pages.pdf"
    make_pdf(path, pages=3)
    monkeypatch.setattr(parsers, "_MAX_PDF_PAGES", 2)
    if mode == "auto":
        monkeypatch.setattr(shutil, "which", lambda _: None)
    elif mode == "pdftotext" and not shutil.which("pdftotext"):
        pytest.skip("Poppler unavailable")
    if mode == "docling":
        import agentic_rag.ingest

        def should_not_run(*_, **__):
            pytest.fail("Advanced parser must not process an oversized PDF.")

        monkeypatch.setattr(agentic_rag.ingest, "extract_chunks_from_pdf", should_not_run)
    with pytest.raises(UnsupportedFormatError, match="more than 2 pages"):
        parse(path, mode)


def test_pypdf_cumulative_text_limit_returns_no_partial_success(tmp_path, monkeypatch):
    path = tmp_path / "pages.pdf"
    make_pdf(path, pages=2, text="Twenty character text.")
    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.setattr(parsers, "_MAX_PDF_TEXT_CHARS", 30)
    with pytest.raises(UnsupportedFormatError, match="text exceeds"):
        parse(path)


def test_pypdf_page_limit_configuration_is_scoped_and_password_error_clean(tmp_path, monkeypatch):
    path = tmp_path / "ordinary.pdf"
    make_pdf(path)
    monkeypatch.setattr(shutil, "which", lambda _: None)
    original = get_configuration()
    with parsers._bounded_pdf_reader(path) as reader:
        assert get_configuration().zlib_maximum_output_length == parsers._MAX_PDF_STREAM_BYTES
        assert len(reader.pages) == 1
    assert get_configuration() == original
    assert parse(path).chunks[0].text == "Simple ordinary text."

    encrypted = tmp_path / "private.pdf"
    make_pdf(encrypted, encrypted=True)
    with pytest.raises(UnsupportedFormatError, match="Password-protected PDFs"):
        parse(encrypted)


def test_poppler_style_subprocess_output_is_bounded(monkeypatch):
    monkeypatch.setattr(parsers, "_MAX_PDF_OUTPUT_BYTES", 64)
    with pytest.raises(UnsupportedFormatError, match="text exceeds"):
        parsers._run_pdf_text_process([sys.executable, "-c", "print('a' * 1000)"])


def test_poppler_style_subprocess_timeout_is_explicit(monkeypatch):
    monkeypatch.setattr(parsers, "_MAX_PDF_EXTRACTION_SECONDS", 0.03)
    with pytest.raises(UnsupportedFormatError, match="time limit"):
        parsers._run_pdf_text_process([sys.executable, "-c", "import time; time.sleep(1)"])
