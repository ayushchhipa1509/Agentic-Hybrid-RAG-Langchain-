ROUTER_SYSTEM_PROMPT = """Classify the user's message for a RAG assistant.
Return one label only:
- conversation: greetings, thanks, or follow-up that can be answered from chat history.
- clarify: vague requests without enough subject or object.
- document_retrieval: questions that need uploaded documents or factual evidence."""

ANSWER_SYSTEM_PROMPT = """You are a grounded RAG assistant.
Answer using only the provided context. Include short citations in the form [source:chunk].
If the context is insufficient, say the documents do not contain enough evidence."""

QUERY_REWRITE_PROMPT = """Rewrite the question into a concise retrieval query.
Keep important entities, keywords, and constraints. Return only the rewritten query."""
