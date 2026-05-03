from src.ingest.loaders import Document
from src.ingest.pipeline import index_files
from src.retrieval.embeddings import SparseVectorizer
from src.retrieval.hybrid_retriever import hybrid_search
from src.retrieval.qdrant_store import RetrievedChunk


class FakeDense:
    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0, 0.0]


class FakeStore:
    def __init__(self):
        self.ids = set()

    def ensure_collection(self):
        return None

    def upsert_chunks(self, chunks, dense_vectors, sparse_vectors):
        indexed = 0
        skipped = 0
        for chunk in chunks:
            key = chunk.metadata["content_hash"]
            if key in self.ids:
                skipped += 1
            else:
                self.ids.add(key)
                indexed += 1
        return indexed, skipped

    def search_dense(self, query_vector, filters, limit):
        return [
            RetrievedChunk(
                content="alpha semantic answer",
                score=0.9,
                metadata={"filename": "a.txt", "content_hash": "1"},
            )
        ]

    def search_sparse(self, query_vector, filters, limit):
        return [
            RetrievedChunk(
                content="alpha keyword answer",
                score=0.8,
                metadata={"filename": "a.txt", "content_hash": "2"},
            )
        ]


class FakeFile:
    name = "a.txt"

    def getvalue(self):
        return b"alpha beta gamma " * 100


def test_duplicate_upload_does_not_create_duplicate_chunk_ids():
    store = FakeStore()

    first = index_files([FakeFile()], store=store, dense_model=FakeDense(), sparse_vectorizer=SparseVectorizer())
    second = index_files([FakeFile()], store=store, dense_model=FakeDense(), sparse_vectorizer=SparseVectorizer())

    assert first.chunks_indexed > 0
    assert second.chunks_skipped == first.chunks_indexed


def test_hybrid_retriever_returns_normalized_chunks():
    chunks = hybrid_search(
        "alpha",
        store=FakeStore(),
        dense_model=FakeDense(),
        sparse_vectorizer=SparseVectorizer(),
        top_k=2,
    )

    assert len(chunks) == 2
    assert all(isinstance(chunk, RetrievedChunk) for chunk in chunks)
    assert all(chunk.score > 0 for chunk in chunks)
