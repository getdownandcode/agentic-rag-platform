"""Ingestion pipeline, URL validation, stable IDs, optional Docling/Qdrant, and CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.parse import unquote, urlsplit, urlunsplit

from agentic_rag.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_SPARSE_MODEL,
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    DenseEmbedder,
    SparseEmbedder,
    build_dense_embedder,
    build_sparse_embedder,
)

REQUIRED_CHUNK_KEYS = frozenset({"company", "year", "page", "title", "text", "url"})
CHUNK_ID_NAMESPACE = uuid.UUID("6f9d2c4b-7f2a-5b3e-9a41-8c1d5e2f4a70")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_MAX_UNQUOTE_PASSES = 3


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _unquote_bounded(value: str) -> str:
    current = value
    for _ in range(_MAX_UNQUOTE_PASSES):
        decoded = unquote(current)
        if decoded == current:
            break
        current = decoded
    return current


def _has_unsafe_path_chars(path: str) -> bool:
    decoded = _unquote_bounded(path)
    if "\\" in path or "\\" in decoded:
        return True
    if _CONTROL_CHAR_RE.search(path) or _CONTROL_CHAR_RE.search(decoded):
        return True
    if any(segment == ".." for segment in decoded.split("/")):
        return True
    return False


def validate_source_url(url: str) -> str:
    """Validate that a source URL is either a safe relative path or an HTTPS URL."""
    if not isinstance(url, str):
        raise ValueError("Source URL must be a string.")
    cleaned = url.strip()
    if not cleaned:
        raise ValueError("Source URL must not be empty.")
    if _CONTROL_CHAR_RE.search(cleaned) or "\\" in cleaned:
        raise ValueError(f"Unsafe characters in source URL: {url!r}")

    parsed = urlsplit(cleaned)
    if parsed.scheme:
        scheme = parsed.scheme.lower()
        if scheme != "https":
            raise ValueError(
                f"Unsupported source URL scheme {parsed.scheme!r}; only HTTPS or safe relative paths are allowed."
            )
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("Source URL must not contain embedded credentials.")
        hostname = parsed.hostname
        if not hostname:
            raise ValueError(f"HTTPS source URL is missing a host: {url!r}")
        if _has_unsafe_path_chars(parsed.path):
            raise ValueError(f"Unsafe path segment in source URL: {url!r}")

        host_display = f"[{hostname.lower()}]" if ":" in hostname else hostname.lower()
        port = parsed.port
        netloc = f"{host_display}:{port}" if port is not None else host_display
        return urlunsplit((scheme, netloc, parsed.path, parsed.query, parsed.fragment))

    decoded_full = _unquote_bounded(cleaned)
    if (
        cleaned.startswith("//")
        or decoded_full.startswith("//")
        or parsed.netloc
        or "\\" in decoded_full
        or _CONTROL_CHAR_RE.search(decoded_full)
    ):
        raise ValueError(f"Unsafe relative source URL: {url!r}")
    if not parsed.path:
        raise ValueError(f"Relative source URL must include a document path: {url!r}")
    if _has_unsafe_path_chars(parsed.path):
        raise ValueError(f"Path traversal or unsafe segment in source URL: {url!r}")
    return cleaned


def stable_chunk_id(
    company: str,
    year: int,
    page: int,
    title: str,
    text: str,
    url: str,
) -> str:
    """Compute a deterministic UUIDv5 chunk ID suitable for deduplication and Qdrant."""
    if not isinstance(company, str) or not company.strip():
        raise ValueError("company must be a non-empty string.")
    if not _is_strict_int(year):
        raise ValueError("year must be an integer.")
    if not _is_strict_int(page) or page < 1:
        raise ValueError("page must be an integer >= 1.")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a non-empty string.")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string.")

    safe_url = validate_source_url(url)
    canonical_fields = [
        " ".join(company.strip().casefold().split()),
        year,
        page,
        " ".join(title.strip().split()),
        safe_url,
        " ".join(text.strip().split()),
    ]
    serialized = json.dumps(canonical_fields, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return str(uuid.uuid5(CHUNK_ID_NAMESPACE, digest))


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """Validated annual-report chunk ready for JSONL persistence or Qdrant upsert."""

    company: str
    year: int
    page: int
    title: str
    text: str
    url: str

    def __post_init__(self) -> None:
        if not isinstance(self.company, str) or not self.company.strip():
            raise ValueError("company must be a non-empty string.")
        if not _is_strict_int(self.year) or not (1900 <= self.year <= 2200):
            raise ValueError(f"year must be an integer in [1900, 2200], got {self.year!r}.")
        if not _is_strict_int(self.page) or self.page < 1:
            raise ValueError(f"page must be an integer >= 1, got {self.page!r}.")
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("title must be a non-empty string.")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("text must be a non-empty string.")
        safe_url = validate_source_url(self.url)
        object.__setattr__(self, "company", self.company.strip())
        object.__setattr__(self, "title", self.title.strip())
        object.__setattr__(self, "text", self.text.strip())
        object.__setattr__(self, "url", safe_url)

    @property
    def chunk_id(self) -> str:
        """Stable UUIDv5 identifier derived from chunk content and provenance."""
        return stable_chunk_id(
            company=self.company,
            year=self.year,
            page=self.page,
            title=self.title,
            text=self.text,
            url=self.url,
        )

    def to_jsonl_dict(self) -> dict[str, Any]:
        """Serialize to the exact demo chunks.jsonl schema."""
        return {
            "company": self.company,
            "year": self.year,
            "page": self.page,
            "title": self.title,
            "text": self.text,
            "url": self.url,
        }

    def to_payload(self) -> dict[str, Any]:
        """Serialize to Qdrant point payload including stable chunk_id."""
        payload = self.to_jsonl_dict()
        payload["chunk_id"] = self.chunk_id
        return payload


def deduplicate_chunks(chunks: Sequence[DocumentChunk]) -> list[DocumentChunk]:
    """Deduplicate chunks by stable chunk_id while preserving document order."""
    seen: set[str] = set()
    unique: list[DocumentChunk] = []
    for chunk in chunks:
        cid = chunk.chunk_id
        if cid in seen:
            continue
        seen.add(cid)
        unique.append(chunk)
    return unique


def load_chunks_jsonl(path: Path) -> list[DocumentChunk]:
    """Load and validate chunks from a JSONL file."""
    jsonl_path = Path(path)
    chunks: list[DocumentChunk] = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for lineno, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{jsonl_path}:{lineno}: invalid JSON ({exc.msg})") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{jsonl_path}:{lineno}: expected a JSON object.")
            missing = sorted(REQUIRED_CHUNK_KEYS - record.keys())
            if missing:
                raise ValueError(
                    f"{jsonl_path}:{lineno}: missing required fields: {', '.join(missing)}"
                )
            try:
                chunk = DocumentChunk(
                    company=record["company"],
                    year=record["year"],
                    page=record["page"],
                    title=record["title"],
                    text=record["text"],
                    url=record["url"],
                )
            except ValueError as exc:
                raise ValueError(f"{jsonl_path}:{lineno}: {exc}") from exc
            chunks.append(chunk)
    return chunks


def write_chunks_jsonl(chunks: Sequence[DocumentChunk], path: Path) -> None:
    """Write validated chunks to JSONL using the exact 6-field schema."""
    jsonl_path = Path(path)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=jsonl_path.parent, delete_on_close=False
    ) as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.to_jsonl_dict(), ensure_ascii=False) + "\n")
        handle.close()
        Path(handle.name).replace(jsonl_path)


def _split_text(text: str, *, max_chars: int, overlap_chars: int) -> list[str]:
    normalized = " ".join(text.split())
    if len(normalized) <= max_chars:
        return [normalized] if normalized else []

    words = [
        word[offset : offset + max_chars]
        for word in normalized.split()
        for offset in range(0, len(word), max_chars)
    ]
    pieces: list[str] = []
    current: list[str] = []
    current_len = 0

    for word in words:
        added_len = len(word) if not current else len(word) + 1
        if current and current_len + added_len > max_chars:
            pieces.append(" ".join(current))
            if overlap_chars > 0:
                overlap_words: list[str] = []
                overlap_len = 0
                for prev in reversed(current):
                    extra = len(prev) if not overlap_words else len(prev) + 1
                    if overlap_len + extra > min(overlap_chars, max_chars - len(word) - 1):
                        break
                    overlap_words.append(prev)
                    overlap_len += extra
                current = list(reversed(overlap_words))
                current_len = sum(len(w) for w in current) + max(0, len(current) - 1)
            else:
                current = []
                current_len = 0
        current.append(word)
        current_len += len(word) if len(current) == 1 else len(word) + 1

    if current:
        pieces.append(" ".join(current))
    return pieces


def _with_page_fragment(base_url: str, page: int) -> str:
    parsed = urlsplit(base_url)
    return validate_source_url(
        urlunsplit((parsed.scheme, parsed.netloc, parsed.path, parsed.query, f"page={page}"))
    )


def _extract_page_no(item: Any) -> int | None:
    prov = getattr(item, "prov", None)
    if prov:
        first = prov[0]
        page_no = getattr(first, "page_no", None)
        if _is_strict_int(page_no) and page_no >= 1:
            return page_no
    return None


def _normalize_item_label(item: Any) -> str:
    raw_label = getattr(item, "label", "")
    value = getattr(raw_label, "value", raw_label)
    return str(value).strip().lower()


def extract_chunks_from_pdf(
    pdf_path: Path | str,
    *,
    company: str,
    year: int,
    source_url: str,
    title_prefix: str = "",
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[DocumentChunk]:
    """Extract PDF chunks with page provenance, layout titles, and markdown tables via Docling."""
    if not isinstance(company, str) or not company.strip():
        raise ValueError("company must be a non-empty string.")
    if not _is_strict_int(year) or not (1900 <= year <= 2200):
        raise ValueError(f"year must be an integer in [1900, 2200], got {year!r}.")
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1.")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars.")

    base_url = validate_source_url(source_url)
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    try:
        from docling.document_converter import DocumentConverter
    except ImportError as exc:
        raise ImportError(
            "Optional dependency 'docling' is required for PDF ingestion. "
            "Install with: uv sync --extra ingest."
        ) from exc

    converter = DocumentConverter()
    result = converter.convert(path)
    document = result.document

    prefix = title_prefix.strip()
    current_title = prefix or f"{company.strip()} {year} Annual Report"
    chunks: list[DocumentChunk] = []

    for item, _level in document.iterate_items():
        page = _extract_page_no(item)
        label = _normalize_item_label(item)

        if label in {"section_header", "title"}:
            heading = str(getattr(item, "text", "")).strip()
            if heading:
                current_title = f"{prefix} - {heading}" if prefix else heading
            continue

        if page is None or label in {"page_header", "page_footer"}:
            continue

        item_url = _with_page_fragment(base_url, page)

        if "table" in label and hasattr(item, "export_to_markdown"):
            table_md = str(item.export_to_markdown(doc=document)).strip()
            if table_md:
                chunks.append(
                    DocumentChunk(
                        company=company,
                        year=year,
                        page=page,
                        title=current_title,
                        text=table_md,
                        url=item_url,
                    )
                )
            continue

        raw_text = str(getattr(item, "text", "")).strip()
        if not raw_text:
            continue

        for piece in _split_text(raw_text, max_chars=max_chars, overlap_chars=overlap_chars):
            chunks.append(
                DocumentChunk(
                    company=company,
                    year=year,
                    page=page,
                    title=current_title,
                    text=piece,
                    url=item_url,
                )
            )

    return deduplicate_chunks(chunks)


def _import_qdrant() -> tuple[Any, Any]:
    try:
        import qdrant_client
        from qdrant_client import models
    except ImportError as exc:
        raise ImportError(
            "Optional dependency 'qdrant-client' is required for Qdrant ingestion and search. "
            "Install with: pip install 'agentic-rag[retrieval]' (or pip install 'qdrant-client>=1.12')."
        ) from exc
    return qdrant_client, models


def validate_qdrant_url(qdrant_url: str | None) -> str:
    """Validate qdrant_url for remote HTTP(S) endpoints or ':memory:'."""
    if not isinstance(qdrant_url, str) or not qdrant_url.strip():
        raise ValueError("qdrant_url is required when using Qdrant dense or hybrid mode.")
    cleaned = qdrant_url.strip()
    if cleaned == ":memory:":
        return cleaned
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError(
            f"Invalid qdrant_url {qdrant_url!r}; expected ':memory:' or an http(s):// URL."
        )
    return cleaned


def build_qdrant_client(qdrant_url: str, qdrant_api_key: str | None = None) -> Any:
    """Lazily construct a QdrantClient without logging or exposing API keys."""
    validated_url = validate_qdrant_url(qdrant_url)
    qdrant_client, _models = _import_qdrant()
    if validated_url == ":memory:":
        return qdrant_client.QdrantClient(location=":memory:")
    kwargs: dict[str, Any] = {"url": validated_url}
    if qdrant_api_key:
        kwargs["api_key"] = qdrant_api_key
    return qdrant_client.QdrantClient(**kwargs)


def ensure_collection(
    client: Any,
    collection_name: str,
    *,
    vector_size: int,
    include_sparse: bool = True,
) -> None:
    """Create the Qdrant collection with named dense/sparse vectors and metadata indexes if absent."""
    if not collection_name or not collection_name.strip():
        raise ValueError("collection_name must be a non-empty string.")
    if not _is_strict_int(vector_size) or vector_size < 1:
        raise ValueError("vector_size must be an integer >= 1.")

    _qdrant_client, models = _import_qdrant()
    if client.collection_exists(collection_name=collection_name):
        return

    create_kwargs: dict[str, Any] = {
        "collection_name": collection_name,
        "vectors_config": {
            DENSE_VECTOR_NAME: models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            )
        },
    }
    if include_sparse:
        create_kwargs["sparse_vectors_config"] = {
            SPARSE_VECTOR_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF)
        }
    client.create_collection(**create_kwargs)

    client.create_payload_index(
        collection_name=collection_name,
        field_name="company",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    client.create_payload_index(
        collection_name=collection_name,
        field_name="year",
        field_schema=models.PayloadSchemaType.INTEGER,
    )


def upsert_chunks(
    client: Any,
    collection_name: str,
    chunks: Sequence[DocumentChunk],
    *,
    dense_embedder: DenseEmbedder,
    sparse_embedder: SparseEmbedder | None = None,
    batch_size: int = 64,
) -> int:
    """Deduplicate, embed in batches, and upsert chunks into Qdrant using stable UUIDv5 IDs."""
    if not _is_strict_int(batch_size) or batch_size < 1:
        raise ValueError("batch_size must be an integer >= 1.")

    _qdrant_client, models = _import_qdrant()
    unique_chunks = deduplicate_chunks(chunks)
    if not unique_chunks:
        return 0

    ensured = False
    for start in range(0, len(unique_chunks), batch_size):
        batch = unique_chunks[start : start + batch_size]
        texts = [f"{chunk.title}\n{chunk.text}" for chunk in batch]
        dense_vectors = dense_embedder.embed_documents(texts)
        if len(dense_vectors) != len(batch):
            raise RuntimeError(
                f"Dense embedder returned {len(dense_vectors)} vectors for batch of {len(batch)}."
            )

        sparse_vectors = None
        if sparse_embedder is not None:
            sparse_vectors = sparse_embedder.embed_documents(texts)
            if len(sparse_vectors) != len(batch):
                raise RuntimeError(
                    f"Sparse embedder returned {len(sparse_vectors)} vectors for batch of {len(batch)}."
                )

        if not ensured:
            ensure_collection(
                client,
                collection_name,
                vector_size=len(dense_vectors[0]),
                include_sparse=sparse_embedder is not None,
            )
            ensured = True

        points = []
        for idx, chunk in enumerate(batch):
            vector_payload: dict[str, Any] = {DENSE_VECTOR_NAME: dense_vectors[idx]}
            if sparse_vectors is not None:
                sv = sparse_vectors[idx]
                vector_payload[SPARSE_VECTOR_NAME] = models.SparseVector(
                    indices=sv.indices,
                    values=sv.values,
                )
            points.append(
                models.PointStruct(
                    id=chunk.chunk_id,
                    vector=vector_payload,
                    payload=chunk.to_payload(),
                )
            )
        client.upsert(collection_name=collection_name, points=points)

    return len(unique_chunks)


def build_parser() -> argparse.ArgumentParser:
    """Build the ingestion CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m agentic_rag.ingest",
        description="Ingest annual-report JSONL or PDF files into validated JSONL and/or Qdrant.",
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--input-jsonl", type=Path, help="Existing chunks.jsonl input file.")
    source_group.add_argument("--pdf", type=Path, help="PDF annual report path (requires Docling).")

    parser.add_argument("--company", type=str, help="Company name (required with --pdf).")
    parser.add_argument("--year", type=int, help="Report fiscal year (required with --pdf).")
    parser.add_argument(
        "--source-url",
        type=str,
        help="Safe relative path or HTTPS URL for citations (required with --pdf).",
    )
    parser.add_argument(
        "--title-prefix", type=str, default="", help="Optional prefix for extracted headings."
    )
    parser.add_argument(
        "--max-chars", type=int, default=1200, help="Max prose chunk size in characters."
    )
    parser.add_argument(
        "--overlap-chars", type=int, default=150, help="Word-boundary overlap between chunks."
    )

    parser.add_argument(
        "--output-jsonl", type=Path, help="Output path for validated, deduplicated chunks.jsonl."
    )
    parser.add_argument("--qdrant-url", type=str, help="Qdrant HTTP(S) URL or ':memory:'.")
    parser.add_argument(
        "--qdrant-api-key-env",
        type=str,
        default="QDRANT_API_KEY",
        help="Environment variable name holding the optional Qdrant API key.",
    )
    parser.add_argument(
        "--collection", type=str, default="annual_reports", help="Target Qdrant collection."
    )
    parser.add_argument("--embedding-model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--sparse-model", type=str, default=DEFAULT_SPARSE_MODEL)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--dense-only", action="store_true", help="Skip BM25 sparse vector generation."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for annual-report ingestion."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.output_jsonl is None and args.qdrant_url is None:
        parser.error("Provide at least one output target: --output-jsonl and/or --qdrant-url.")

    if args.pdf is not None:
        missing = [
            flag
            for flag, value in (
                ("--company", args.company),
                ("--year", args.year),
                ("--source-url", args.source_url),
            )
            if value is None
        ]
        if missing:
            parser.error(f"--pdf requires {', '.join(missing)}.")
        raw_chunks = extract_chunks_from_pdf(
            args.pdf,
            company=args.company,
            year=args.year,
            source_url=args.source_url,
            title_prefix=args.title_prefix,
            max_chars=args.max_chars,
            overlap_chars=args.overlap_chars,
        )
    else:
        raw_chunks = load_chunks_jsonl(args.input_jsonl)

    unique_chunks = deduplicate_chunks(raw_chunks)
    summary: dict[str, Any] = {
        "chunks": len(unique_chunks),
        "deduplicated": len(raw_chunks) - len(unique_chunks),
    }

    if args.output_jsonl is not None:
        write_chunks_jsonl(unique_chunks, args.output_jsonl)
        summary["output_jsonl"] = str(args.output_jsonl)

    if args.qdrant_url is not None:
        api_key = os.environ.get(args.qdrant_api_key_env) if args.qdrant_api_key_env else None
        client = build_qdrant_client(args.qdrant_url, qdrant_api_key=api_key)
        dense_embedder = build_dense_embedder(args.embedding_model)
        sparse_embedder = None if args.dense_only else build_sparse_embedder(args.sparse_model)
        upserted = upsert_chunks(
            client,
            args.collection,
            unique_chunks,
            dense_embedder=dense_embedder,
            sparse_embedder=sparse_embedder,
            batch_size=args.batch_size,
        )
        summary["qdrant_collection"] = args.collection
        summary["qdrant_upserted"] = upserted

    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
