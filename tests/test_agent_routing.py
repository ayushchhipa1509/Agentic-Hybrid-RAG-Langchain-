from src.agent.graph import answer_question, build_agent


def fake_retriever(query, filters, top_k):
    return [
        {
            "content": "LangGraph routes document questions and Qdrant retrieves hybrid evidence.",
            "score": 0.9,
            "metadata": {
                "filename": "architecture.md",
                "chunk_id": "architecture::1",
                "chunk_index": 0,
            },
        }
    ]


def empty_retriever(query, filters, top_k):
    return []


def test_agent_routes_document_questions_to_retrieval():
    agent = build_agent(retriever=fake_retriever, llm=None)
    response = answer_question(
        "How does LangGraph route document questions?",
        thread_id="test",
        agent=agent,
    )

    assert response.route == "document_retrieval"
    assert response.retrieved_chunks
    assert response.verification_score > 0


def test_agent_asks_for_clarification_when_question_is_vague():
    agent = build_agent(retriever=fake_retriever, llm=None)
    response = answer_question("Explain", thread_id="test", agent=agent)

    assert response.route == "clarify"
    assert "clarify" in response.answer.lower()


def test_agent_refuses_when_context_is_weak():
    agent = build_agent(retriever=empty_retriever, llm=None)
    response = answer_question("What is the deployment strategy?", thread_id="test", agent=agent)

    assert response.route == "document_retrieval"
    assert "do not contain enough evidence" in response.answer
    assert response.citations == []
