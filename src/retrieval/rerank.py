from __future__ import annotations

from src.retrieval.qdrant_store import RetrievedChunk


def reciprocal_rank_fusion(
    result_sets: list[list[RetrievedChunk]], top_k: int, k: int = 60
) -> list[RetrievedChunk]:
    fused: dict[str, tuple[RetrievedChunk, float]] = {}
    for results in result_sets:
        for rank, chunk in enumerate(results, start=1):
            key = chunk.metadata.get("content_hash") or chunk.content
            score = 1.0 / (k + rank)
            existing = fused.get(key)
            if existing:
                fused[key] = (existing[0], existing[1] + score)
            else:
                fused[key] = (chunk, score)

    ranked = sorted(fused.values(), key=lambda item: item[1], reverse=True)
    return [
        RetrievedChunk(content=chunk.content, score=score, metadata=chunk.metadata)
        for chunk, score in ranked[:top_k]
    ]
