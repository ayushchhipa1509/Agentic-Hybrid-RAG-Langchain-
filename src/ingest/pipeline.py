from __future__ import annotations

from dataclasses import dataclass, field
from typing import BinaryIO

from src.config import Settings, get_settings
from src.ingest.chunking import split_documents
from src.ingest.loaders import load_uploaded_files
from src.retrieval.embeddings import DenseEmbeddingModel, SparseVectorizer
from src.retrieval.qdrant_store import QdrantHybridStore


@dataclass
class IngestionReport:
    files_seen: int = 0
    documents_loaded: int = 0
    chunks_indexed: int = 0
    chunks_skipped: int = 0
    errors: list[str] = field(default_factory=list)


def index_files(
    files: list[BinaryIO],
    settings: Settings | None = None,
    store: QdrantHybridStore | None = None,
    dense_model: DenseEmbeddingModel | None = None,
    sparse_vectorizer: SparseVectorizer | None = None,
) -> IngestionReport:
    settings = settings or get_settings()
    docs, errors = load_uploaded_files(files)
    chunks = split_documents(docs, settings)

    if not chunks:
        return IngestionReport(
            files_seen=len(files),
            documents_loaded=len(docs),
            errors=errors,
        )

    dense_model = dense_model or DenseEmbeddingModel(settings.embedding_model)
    sparse_vectorizer = sparse_vectorizer or SparseVectorizer()
    store = store or QdrantHybridStore(settings)
    store.ensure_collection()

    dense_vectors = dense_model.embed_documents([chunk.page_content for chunk in chunks])
    sparse_vectors = sparse_vectorizer.embed_documents([chunk.page_content for chunk in chunks])
    indexed, skipped = store.upsert_chunks(chunks, dense_vectors, sparse_vectors)

    return IngestionReport(
        files_seen=len(files),
        documents_loaded=len(docs),
        chunks_indexed=indexed,
        chunks_skipped=skipped,
        errors=errors,
    )
