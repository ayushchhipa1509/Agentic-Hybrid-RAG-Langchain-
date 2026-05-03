from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from src.config import Settings, get_settings
from src.ingest.loaders import Document
from src.retrieval.embeddings import SparseVector


@dataclass
class RetrievedChunk:
    content: str
    score: float
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "score": self.score,
            "metadata": self.metadata,
        }


def _point_id(content_hash: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, content_hash))


class QdrantHybridStore:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from qdrant_client import QdrantClient

            self._client = QdrantClient(url=self.settings.qdrant_url)
        return self._client

    def ensure_collection(self) -> None:
        from qdrant_client import models

        collections = self.client.get_collections().collections
        if any(collection.name == self.settings.qdrant_collection for collection in collections):
            return
        self.client.create_collection(
            collection_name=self.settings.qdrant_collection,
            vectors_config={
                self.settings.dense_vector_name: models.VectorParams(
                    size=self.settings.dense_vector_size,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                self.settings.sparse_vector_name: models.SparseVectorParams()
            },
        )

    def reset_collection(self) -> None:
        existing = self.client.get_collections().collections
        if any(collection.name == self.settings.qdrant_collection for collection in existing):
            self.client.delete_collection(self.settings.qdrant_collection)
        self.ensure_collection()

    def upsert_chunks(
        self,
        chunks: list[Document],
        dense_vectors: list[list[float]],
        sparse_vectors: list[SparseVector],
    ) -> tuple[int, int]:
        from qdrant_client import models

        points = []
        skipped = 0
        for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors, strict=True):
            content_hash = chunk.metadata["content_hash"]
            point_id = _point_id(content_hash)
            if self._exists(point_id):
                skipped += 1
                continue
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        self.settings.dense_vector_name: dense,
                        self.settings.sparse_vector_name: models.SparseVector(
                            indices=sparse.indices,
                            values=sparse.values,
                        ),
                    },
                    payload={
                        **chunk.metadata,
                        "page_content": chunk.page_content,
                    },
                )
            )

        if points:
            self.client.upsert(
                collection_name=self.settings.qdrant_collection,
                points=points,
                wait=True,
            )
        return len(points), skipped

    def _exists(self, point_id: str) -> bool:
        try:
            found = self.client.retrieve(
                collection_name=self.settings.qdrant_collection,
                ids=[point_id],
                with_vectors=False,
            )
            return bool(found)
        except Exception:
            return False

    def search_dense(
        self, query_vector: list[float], filters: dict[str, Any] | None, limit: int
    ) -> list[RetrievedChunk]:
        response = self.client.query_points(
            collection_name=self.settings.qdrant_collection,
            query=query_vector,
            using=self.settings.dense_vector_name,
            query_filter=self._build_filter(filters),
            limit=limit,
            with_payload=True,
        )
        results = getattr(response, "points", response)
        return [self._to_retrieved(point) for point in results]

    def search_sparse(
        self, query_vector: SparseVector, filters: dict[str, Any] | None, limit: int
    ) -> list[RetrievedChunk]:
        from qdrant_client import models

        if not query_vector.indices:
            return []
        response = self.client.query_points(
            collection_name=self.settings.qdrant_collection,
            query=models.SparseVector(
                indices=query_vector.indices,
                values=query_vector.values,
            ),
            using=self.settings.sparse_vector_name,
            query_filter=self._build_filter(filters),
            limit=limit,
            with_payload=True,
        )
        results = getattr(response, "points", response)
        return [self._to_retrieved(point) for point in results]

    def _build_filter(self, filters: dict[str, Any] | None):
        if not filters:
            return None
        from qdrant_client import models

        must = []
        for key, value in filters.items():
            if value in (None, "", []):
                continue
            if isinstance(value, list):
                must.append(models.FieldCondition(key=key, match=models.MatchAny(any=value)))
            else:
                must.append(models.FieldCondition(key=key, match=models.MatchValue(value=value)))
        return models.Filter(must=must) if must else None

    def _to_retrieved(self, point: Any) -> RetrievedChunk:
        payload = dict(point.payload or {})
        content = payload.pop("page_content", "")
        return RetrievedChunk(
            content=content,
            score=float(getattr(point, "score", 0.0)),
            metadata=payload,
        )
