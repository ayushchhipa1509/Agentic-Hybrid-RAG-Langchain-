from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from src.config import Settings, get_settings
from src.ingest.loaders import Document


def _fallback_split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    step = max(chunk_size - chunk_overlap, 1)
    while start < len(text):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


def split_documents(
    documents: list[Document], settings: Settings | None = None
) -> list[Document]:
    settings = settings or get_settings()
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(documents)
    except Exception:
        chunks = []
        for doc in documents:
            for chunk_text in _fallback_split_text(
                doc.page_content, settings.chunk_size, settings.chunk_overlap
            ):
                chunks.append(Document(page_content=chunk_text, metadata=dict(doc.metadata)))

    indexed_at = datetime.now(timezone.utc).isoformat()
    normalized = []
    for idx, chunk in enumerate(chunks):
        content = chunk.page_content.strip()
        if not content:
            continue
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        metadata = {
            **dict(chunk.metadata),
            "chunk_index": idx,
            "chunk_id": f"{dict(chunk.metadata).get('filename', 'doc')}::{content_hash[:16]}",
            "content_hash": content_hash,
            "indexed_at": indexed_at,
        }
        normalized.append(Document(page_content=content, metadata=metadata))
    return normalized
