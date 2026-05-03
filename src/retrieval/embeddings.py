from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


class DenseEmbeddingModel:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._load().encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


@dataclass(frozen=True)
class SparseVector:
    indices: list[int]
    values: list[float]


class SparseVectorizer:
    """Small deterministic hashing vectorizer for Qdrant sparse vectors."""

    def __init__(self, buckets: int = 1_000_003):
        self.buckets = buckets

    def _tokenize(self, text: str) -> list[str]:
        return [token.lower() for token in TOKEN_RE.findall(text)]

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> SparseVector:
        counts = Counter(self._tokenize(text))
        if not counts:
            return SparseVector(indices=[], values=[])
        indices: list[int] = []
        values: list[float] = []
        norm = math.sqrt(sum(value * value for value in counts.values())) or 1.0
        for token, count in sorted(counts.items()):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
            indices.append(int.from_bytes(digest, "big") % self.buckets)
            values.append(count / norm)
        return SparseVector(indices=indices, values=values)
