"""Lazy embedding and reranking wrappers for optional fastembed dependencies."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_SPARSE_MODEL = "Qdrant/bm25"
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-base"

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


@dataclass(frozen=True, slots=True)
class SparseVectorData:
    """Plain-Python sparse vector representation compatible with Qdrant."""

    indices: list[int]
    values: list[float]


@runtime_checkable
class DenseEmbedder(Protocol):
    """Protocol for dense text embedders."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


@runtime_checkable
class SparseEmbedder(Protocol):
    """Protocol for sparse lexical (BM25) embedders."""

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVectorData]: ...

    def embed_query(self, query: str) -> SparseVectorData: ...


@runtime_checkable
class Reranker(Protocol):
    """Protocol for cross-encoder rerankers."""

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]: ...


def _to_float_list(vector: Any) -> list[float]:
    if hasattr(vector, "tolist"):
        vector = vector.tolist()
    return [float(x) for x in vector]


def _to_sparse_vector(vector: Any) -> SparseVectorData:
    indices = vector.indices
    values = vector.values
    if hasattr(indices, "tolist"):
        indices = indices.tolist()
    if hasattr(values, "tolist"):
        values = values.tolist()
    return SparseVectorData(
        indices=[int(i) for i in indices],
        values=[float(v) for v in values],
    )


def _import_fastembed_module() -> Any:
    try:
        import fastembed
    except ImportError as exc:
        raise ImportError(
            "Optional dependency 'fastembed' is required for dense/sparse embeddings "
            "and BGE reranking. Install with: pip install 'agentic-rag[retrieval]' "
            "(or pip install fastembed)."
        ) from exc
    return fastembed


class FastEmbedDenseEmbedder:
    """Lazily loaded BGE dense embedder backed by fastembed."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("embedding_model must be a non-empty string.")
        self.model_name = model_name.strip()
        self._model: Any | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            fastembed = _import_fastembed_module()
            try:
                text_embedding_cls = fastembed.TextEmbedding
            except AttributeError as exc:
                raise ImportError(
                    "Installed 'fastembed' package does not expose TextEmbedding. "
                    "Install a current version with: pip install 'fastembed>=0.4'."
                ) from exc
            self._model = text_embedding_cls(model_name=self.model_name, threads=1)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        return [_to_float_list(vec) for vec in model.embed(list(texts))]

    def embed_query(self, query: str) -> list[float]:
        model = self._get_model()
        if hasattr(model, "query_embed"):
            vectors = list(model.query_embed(query))
        else:
            vectors = list(model.embed([query]))
        if not vectors:
            raise RuntimeError(f"Dense embedder {self.model_name!r} returned no vector.")
        return _to_float_list(vectors[0])


class FastEmbedSparseEmbedder:
    """Lazily loaded BM25 sparse embedder backed by fastembed."""

    def __init__(self, model_name: str = DEFAULT_SPARSE_MODEL) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("sparse_model must be a non-empty string.")
        self.model_name = model_name.strip()
        self._model: Any | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            fastembed = _import_fastembed_module()
            try:
                sparse_cls = fastembed.SparseTextEmbedding
            except AttributeError as exc:
                raise ImportError(
                    "Installed 'fastembed' package does not expose SparseTextEmbedding. "
                    "Install a current version with: pip install 'fastembed>=0.4'."
                ) from exc
            self._model = sparse_cls(model_name=self.model_name, threads=1)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVectorData]:
        if not texts:
            return []
        model = self._get_model()
        return [_to_sparse_vector(vec) for vec in model.embed(list(texts))]

    def embed_query(self, query: str) -> SparseVectorData:
        model = self._get_model()
        if hasattr(model, "query_embed"):
            vectors = list(model.query_embed(query))
        else:
            vectors = list(model.embed([query]))
        if not vectors:
            raise RuntimeError(f"Sparse embedder {self.model_name!r} returned no vector.")
        return _to_sparse_vector(vectors[0])


class FastEmbedReranker:
    """Lazily loaded BGE cross-encoder reranker backed by fastembed."""

    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("rerank_model must be a non-empty string.")
        self.model_name = model_name.strip()
        self._model: Any | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
            except ImportError as exc:
                raise ImportError(
                    "Optional dependency 'fastembed' with cross-encoder support is required "
                    "for BGE reranking. Install with: pip install 'agentic-rag[retrieval]' "
                    "(or pip install 'fastembed>=0.4')."
                ) from exc
            self._model = TextCrossEncoder(model_name=self.model_name, threads=1)
        return self._model

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        model = self._get_model()
        scores = [float(score) for score in model.rerank(query, list(documents))]
        if len(scores) != len(documents):
            raise RuntimeError(
                f"Reranker {self.model_name!r} returned {len(scores)} scores "
                f"for {len(documents)} documents."
            )
        return scores


def build_dense_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL) -> FastEmbedDenseEmbedder:
    """Create a lazy fastembed dense embedder."""
    return FastEmbedDenseEmbedder(model_name=model_name)


def build_sparse_embedder(model_name: str = DEFAULT_SPARSE_MODEL) -> FastEmbedSparseEmbedder:
    """Create a lazy fastembed sparse BM25 embedder."""
    return FastEmbedSparseEmbedder(model_name=model_name)


def build_reranker(model_name: str = DEFAULT_RERANK_MODEL) -> FastEmbedReranker:
    """Create a lazy fastembed cross-encoder reranker."""
    return FastEmbedReranker(model_name=model_name)
