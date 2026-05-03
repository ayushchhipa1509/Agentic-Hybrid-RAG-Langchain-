from __future__ import annotations

import re
from typing import Any, Callable

from src.agent.prompts import ANSWER_SYSTEM_PROMPT
from src.agent.state import AgentResponse, AgentState
from src.agent.tools import retrieve_documents
from src.config import Settings, get_settings

try:
    from langchain_core.runnables import RunnableConfig
except Exception:  # pragma: no cover - only used if langchain_core is unavailable
    RunnableConfig = dict[str, Any]  # type: ignore[assignment]


AMBIGUOUS_PATTERNS = {
    "explain",
    "summarize",
    "tell me more",
    "what about it",
    "help",
}


def _get_llm(settings: Settings):
    from langchain_groq import ChatGroq

    return ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=0.1,
    )


def _route_question(question: str, history: list[dict[str, str]] | None = None) -> str:
    normalized = question.strip().lower()
    if not normalized:
        return "clarify"
    if normalized in {"hi", "hello", "hey", "thanks", "thank you"}:
        return "conversation"
    if normalized in AMBIGUOUS_PATTERNS or len(normalized.split()) <= 2:
        return "clarify"
    return "document_retrieval"


def _token_overlap_score(question: str, chunks: list[dict[str, Any]]) -> float:
    q_tokens = set(re.findall(r"[a-z0-9_]+", question.lower()))
    q_tokens = {token for token in q_tokens if len(token) > 2}
    if not q_tokens or not chunks:
        return 0.0
    context = " ".join(chunk.get("content", "") for chunk in chunks).lower()
    c_tokens = set(re.findall(r"[a-z0-9_]+", context))
    return len(q_tokens & c_tokens) / max(len(q_tokens), 1)


def _rewrite_query(question: str, llm: Any | None = None) -> str:
    if llm is None:
        return question
    try:
        response = llm.invoke(
            [
                ("system", "Rewrite this user question as a concise retrieval query."),
                ("human", question),
            ]
        )
        return str(response.content).strip() or question
    except Exception:
        return question


def _format_context(chunks: list[dict[str, Any]]) -> str:
    lines = []
    for idx, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata", {})
        source = metadata.get("filename") or metadata.get("source") or "unknown"
        chunk_id = metadata.get("chunk_index", idx)
        lines.append(f"[{idx}] source={source} chunk={chunk_id}\n{chunk.get('content', '')}")
    return "\n\n".join(lines)


def _build_citations(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    citations = []
    for chunk in chunks:
        metadata = chunk.get("metadata", {})
        citations.append(
            {
                "source": metadata.get("filename") or metadata.get("source"),
                "chunk_id": metadata.get("chunk_id"),
                "chunk_index": metadata.get("chunk_index"),
                "score": chunk.get("score", 0.0),
                "preview": chunk.get("content", "")[:300],
            }
        )
    return citations


def _answer_with_llm(question: str, chunks: list[dict[str, Any]], llm: Any | None) -> str:
    if not chunks:
        return "The documents do not contain enough evidence to answer that."
    if llm is None:
        source = chunks[0].get("metadata", {}).get("filename", "source")
        return (
            "I found relevant context, but no Groq API key is configured for generation. "
            f"Most relevant source: {source}."
        )
    context = _format_context(chunks)
    response = llm.invoke(
        [
            ("system", ANSWER_SYSTEM_PROMPT),
            ("human", f"Question: {question}\n\nContext:\n{context}"),
        ]
    )
    return str(response.content).strip()


class FallbackAgent:
    def __init__(
        self,
        settings: Settings | None = None,
        retriever: Callable[[str, dict[str, Any] | None, int], list[dict[str, Any]]] | None = None,
        llm: Any | None = None,
    ):
        self.settings = settings or get_settings()
        self.retriever = retriever or retrieve_documents
        self.llm = llm if llm is not None else (_get_llm(self.settings) if self.settings.groq_api_key else None)

    def invoke(self, state: AgentState, config: RunnableConfig | None = None) -> AgentState:
        question = state.get("question", "")
        trace = list(state.get("trace", []))
        route = _route_question(question, state.get("chat_history"))
        trace.append(f"route={route}")

        if route == "conversation":
            return {
                **state,
                "route": route,
                "final_answer": "Hi, I am ready. Upload documents and ask me grounded questions.",
                "verification_score": 1.0,
                "citations": [],
                "retrieved_chunks": [],
                "trace": trace,
            }
        if route == "clarify":
            return {
                **state,
                "route": route,
                "final_answer": "Can you clarify what document, topic, or detail you want me to use?",
                "verification_score": 0.0,
                "citations": [],
                "retrieved_chunks": [],
                "trace": trace,
            }

        query = state.get("rewritten_question") or question
        chunks = self.retriever(query, state.get("filters"), self.settings.final_top_k)
        trace.append(f"retrieved={len(chunks)}")
        score = _token_overlap_score(question, chunks)
        trace.append(f"verification_score={score:.2f}")

        retry_count = state.get("retry_count", 0)
        if score < 0.18 and retry_count < 1:
            rewritten = _rewrite_query(question, self.llm)
            trace.append(f"retry_query={rewritten}")
            chunks = self.retriever(rewritten, state.get("filters"), self.settings.final_top_k)
            score = max(score, _token_overlap_score(question, chunks))
            trace.append(f"retry_verification_score={score:.2f}")

        if score < 0.12:
            answer = "The documents do not contain enough evidence to answer that."
        else:
            answer = _answer_with_llm(question, chunks, self.llm)

        return {
            **state,
            "route": route,
            "retrieved_chunks": chunks,
            "verification_score": score,
            "final_answer": answer,
            "citations": _build_citations(chunks[: self.settings.final_top_k]) if score >= 0.12 else [],
            "trace": trace,
        }


def build_agent(
    settings: Settings | None = None,
    retriever: Callable[[str, dict[str, Any] | None, int], list[dict[str, Any]]] | None = None,
    llm: Any | None = None,
):
    settings = settings or get_settings()
    fallback = FallbackAgent(settings=settings, retriever=retriever, llm=llm)
    try:
        from langgraph.graph import END, START, StateGraph

        graph = StateGraph(AgentState)
        graph.add_node("agent", lambda state: fallback.invoke(state))
        graph.add_edge(START, "agent")
        graph.add_edge("agent", END)
        return graph.compile()
    except Exception:
        return fallback


def answer_question(
    question: str,
    thread_id: str,
    filters: dict[str, Any] | None = None,
    chat_history: list[dict[str, str]] | None = None,
    agent: Any | None = None,
) -> AgentResponse:
    agent = agent or build_agent()
    state: AgentState = {
        "question": question,
        "chat_history": chat_history or [],
        "filters": filters,
        "retry_count": 0,
        "trace": [f"thread_id={thread_id}"],
    }
    result = agent.invoke(state, {"configurable": {"thread_id": thread_id}})
    return AgentResponse(
        answer=result.get("final_answer", ""),
        citations=result.get("citations", []),
        retrieved_chunks=result.get("retrieved_chunks", []),
        route=result.get("route", "document_retrieval"),
        verification_score=float(result.get("verification_score", 0.0)),
        trace=result.get("trace", []),
    )
