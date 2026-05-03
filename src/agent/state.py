from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    question: str
    rewritten_question: str
    chat_history: list[dict[str, str]]
    filters: dict[str, Any] | None
    route: str
    retry_count: int
    retrieved_chunks: list[dict[str, Any]]
    verification_score: float
    final_answer: str
    citations: list[dict[str, Any]]
    trace: list[str]


@dataclass
class AgentResponse:
    answer: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    route: str = "document_retrieval"
    verification_score: float = 0.0
    trace: list[str] = field(default_factory=list)
