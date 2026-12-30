"""Compact pretrained Model2Vec encoder for bounded, serverless workspaces.

A single read-only matrix is shared across requests. The only cache contains the
public model weights, never workspace passages or queries.
"""

from __future__ import annotations

import json
import math
import re
import struct
import unicodedata
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path

MODEL = "minishlab/potion-base-2M"
REVISION = "389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da"
INDEX_VERSION = f"{REVISION}:body-schema-v1"
_DIM = 64
_VECTOR = struct.Struct(f"<{_DIM}f")
_WORD = re.compile(r"[^\W_]+|[^\w\s]|_", re.UNICODE)
_MODEL_DIR = Path(__file__).with_name("models") / "potion-base-2m"


class LocalEncoder:
    """Mean-pool pretrained English WordPiece vectors and L2-normalize once."""

    def __init__(self) -> None:
        vocab = (_MODEL_DIR / "vocab.txt").read_text(encoding="utf-8").splitlines()
        self.vocab = {word: i for i, word in enumerate(vocab)}
        data = (_MODEL_DIR / "model.safetensors").read_bytes()
        size = int.from_bytes(data[:8], "little")
        spec = json.loads(data[8 : 8 + size])["embeddings"]
        self.matrix = memoryview(data)[8 + size :]
        expected_size = len(vocab) * _VECTOR.size
        if (spec["dtype"], spec["shape"], spec["data_offsets"], len(self.matrix)) != (
            "F32",
            [len(vocab), _DIM],
            [0, expected_size],
            expected_size,
        ):
            raise ValueError("Invalid bundled semantic embedding matrix")

    def _wordpieces(self, word: str) -> list[int]:
        if word in self.vocab:
            return [self.vocab[word]]
        # BERT's greedy longest-match WordPiece, omitting [UNK] as Model2Vec does.
        if len(word) > 100:
            return []
        start, ids = 0, []
        while start < len(word):
            for end in range(len(word), start, -1):
                piece = ("" if start == 0 else "##") + word[start:end]
                if piece in self.vocab:
                    ids.append(self.vocab[piece])
                    start = end
                    break
            else:
                return []
        return ids

    def encode_chunk(self, text: str, *, table: bool) -> bytes:
        """Keep the schema and rows searchable even for a large chunk of numbers."""
        body = self.encode(text)
        heading = text.partition("\n")[0]
        return body + self.encode(heading) if table and heading.startswith("Columns:") else body

    def encode(self, text: str) -> bytes:
        text = "".join(
            c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn"
        )
        totals = [0.0] * _DIM
        for word in _WORD.findall(text):
            for index in self._wordpieces(word):
                for i, value in enumerate(_VECTOR.unpack_from(self.matrix, index * _VECTOR.size)):
                    totals[i] += value
        length = math.sqrt(sum(value * value for value in totals))
        return _VECTOR.pack(*(v / length if length else 0.0 for v in totals))


@lru_cache(maxsize=1)
def encoder() -> LocalEncoder:
    return LocalEncoder()


def similarities(query: bytes) -> Callable[[bytes], float]:
    """Build a cosine scorer once per query; stored f32 vectors are already unit length."""
    query_vector = _VECTOR.unpack(query)

    def score(passage: bytes) -> float:
        return max(
            sum(a * b for a, b in zip(query_vector, vector, strict=True))
            for vector in _VECTOR.iter_unpack(passage)
        )

    return score


def topic_matcher(
    query_terms: Sequence[str], *, minimum_coverage: float = 0.5
) -> Callable[[Sequence[str]], bool]:
    """Check that one incidental word did not dominate the pooled query vector.

    Compare query concepts to the strongest passage word, using the same learned
    model (not literal matching). Cache individual vectors only for this search.
    """
    encode_word = lru_cache(maxsize=512)(encoder().encode)
    query = [similarities(encode_word(word)) for word in query_terms[:24]]
    needed = max(1, math.ceil(len(query) * minimum_coverage))

    def supported(passage_terms: Sequence[str]) -> bool:
        vectors = [encode_word(word) for word in passage_terms[:256]]
        matched = 0
        for index, score in enumerate(query):
            if any(score(vector) >= 0.50 for vector in vectors):
                matched += 1
            if matched >= needed:
                return True
            if matched + len(query) - index - 1 < needed:
                break
        return False

    return supported


def topic_affinity(query_terms: Sequence[str]) -> Callable[[Sequence[str]], float]:
    """Mean best matching concept cosine for a confidence-based recall rescue."""
    encode_word = lru_cache(maxsize=512)(encoder().encode)
    queries = [similarities(encode_word(word)) for word in query_terms[:24]]

    def affinity(passage_terms: Sequence[str]) -> float:
        vectors = [encode_word(word) for word in passage_terms[:256]]
        if not vectors or not queries:
            return 0.0
        return sum(max(f(v) for v in vectors) for f in queries) / len(queries)

    return affinity
