from __future__ import annotations

import uuid

import streamlit as st

from src.agent.graph import answer_question
from src.ingest.pipeline import index_files
from src.retrieval.qdrant_store import QdrantHybridStore


def _init_state() -> None:
    st.session_state.setdefault("thread_id", str(uuid.uuid4()))
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("last_response", None)


def render_sidebar() -> tuple[dict, int]:
    st.sidebar.header("Documents")
    uploads = st.sidebar.file_uploader(
        "Upload files",
        accept_multiple_files=True,
        help="PDF, TXT, Markdown, CSV, JSON, DOCX, PPTX, HTML, and other best-effort formats.",
    )

    top_k = st.sidebar.slider("Final results", min_value=1, max_value=10, value=5)
    selected_types = st.sidebar.multiselect(
        "Filter by file type",
        options=["pdf", "txt", "md", "csv", "json", "docx", "pptx", "html"],
    )
    filters = {"file_type": selected_types} if selected_types else {}

    if st.sidebar.button("Index files", type="primary", disabled=not uploads):
        with st.sidebar.status("Indexing documents...", expanded=True) as status:
            try:
                report = index_files(list(uploads))
                st.write(f"Files seen: {report.files_seen}")
                st.write(f"Documents loaded: {report.documents_loaded}")
                st.write(f"Chunks indexed: {report.chunks_indexed}")
                st.write(f"Chunks skipped: {report.chunks_skipped}")
                for error in report.errors:
                    st.warning(error)
                status.update(label="Indexing complete", state="complete")
            except Exception as exc:
                st.error(str(exc))
                status.update(label="Indexing failed", state="error")

    if st.sidebar.button("Reset Qdrant collection"):
        try:
            QdrantHybridStore().reset_collection()
            st.sidebar.success("Collection reset.")
        except Exception as exc:
            st.sidebar.error(str(exc))

    return filters, top_k


def render_chat(filters: dict, top_k: int) -> None:
    st.title("Agentic Hybrid RAG")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a question about your indexed documents")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Routing, retrieving, and verifying evidence..."):
            response = answer_question(
                question=question,
                thread_id=st.session_state.thread_id,
                filters=filters,
                chat_history=st.session_state.messages[:-1],
            )
        st.markdown(response.answer)
        st.session_state.messages.append({"role": "assistant", "content": response.answer})
        st.session_state.last_response = response

    response = st.session_state.last_response
    if response:
        with st.expander("Citations", expanded=bool(response.citations)):
            if not response.citations:
                st.caption("No citations for this answer.")
            for citation in response.citations:
                st.markdown(
                    f"**{citation.get('source') or 'unknown'}** "
                    f"`{citation.get('chunk_index')}` score `{citation.get('score'):.4f}`"
                )
                st.caption(citation.get("preview", ""))

        with st.expander("Debug trace"):
            st.write(
                {
                    "route": response.route,
                    "verification_score": response.verification_score,
                    "top_k": top_k,
                    "trace": response.trace,
                }
            )


def render_app() -> None:
    st.set_page_config(page_title="Agentic Hybrid RAG", layout="wide")
    _init_state()
    filters, top_k = render_sidebar()
    render_chat(filters, top_k)
