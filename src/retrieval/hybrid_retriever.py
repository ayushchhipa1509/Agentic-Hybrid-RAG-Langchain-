from __future__ import annotations

from typing import Any

from src.config import Settings, get_settings
from src.retrieval.embeddings import DenseEmbeddingModel, SparseVectorizer
from src.retrieval.qdrant_store import QdrantHybridStore, RetrievedChunk
from src.retrieval.rerank import reciprocal_rank_fusion


def hybrid_search(
    query: str,
    filters: dict[str, Any] | None = None,
    top_k: int | None = None,
    settings: Settings | None = None,
    store: QdrantHybridStore | None = None,
    dense_model: DenseEmbeddingModel | None = None,
    sparse_vectorizer: SparseVectorizer | None = None,
) -> list[RetrievedChunk]:
    settings = settings or get_settings()
    top_k = top_k or settings.final_top_k
    dense_model = dense_model or DenseEmbeddingModel(settings.embedding_model)
    sparse_vectorizer = sparse_vectorizer or SparseVectorizer()
    store = store or QdrantHybridStore(settings)

    dense_query = dense_model.embed_query(query)
    sparse_query = sparse_vectorizer.embed_query(query)
    dense_results = store.search_dense(dense_query, filters, settings.top_k_dense)
    sparse_results = store.search_sparse(sparse_query, filters, settings.top_k_sparse)
    return reciprocal_rank_fusion([dense_results, sparse_results], top_k=top_k)
