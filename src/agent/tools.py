from __future__ import annotations

from typing import Any

from src.retrieval.hybrid_retriever import hybrid_search


def retrieve_documents(
    query: str, filters: dict[str, Any] | None = None, top_k: int = 5
) -> list[dict[str, Any]]:
    return [chunk.to_dict() for chunk in hybrid_search(query, filters=filters, top_k=top_k)]
