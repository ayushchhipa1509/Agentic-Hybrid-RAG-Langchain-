# Agentic Hybrid RAG With LangChain, Streamlit, Groq, HF Embeddings, and Qdrant

A local, Docker-first Agentic Hybrid RAG app. Upload documents, index them into Qdrant, and chat with a router + verifier RAG assistant powered by Groq and Hugging Face sentence embeddings.

## What It Builds

- Streamlit app for upload, indexing, chat, citations, and retrieval trace.
- Hybrid retrieval with dense sentence embeddings plus sparse keyword vectors in Qdrant.
- Agentic flow that routes questions, retrieves evidence, verifies context quality, retries once with a rewritten query, and answers only when grounded.
- Broad best-effort file parsing with graceful unsupported-file errors.

## Setup

1. Create and activate a Python 3.11+ environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies.

```powershell
pip install -e ".[dev]"
```

3. Copy environment variables.

```powershell
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` in `.env`.

4. Start Qdrant.

```powershell
docker compose up -d
```

5. Run the app.

```powershell
streamlit run app.py
```

## Usage

1. Upload files in the sidebar.
2. Click **Index files**.
3. Ask questions in the chat.
4. Expand citations and debug trace to inspect retrieved chunks, route, and verification score.

## Environment

```env
GROQ_API_KEY=
GROQ_MODEL=llama-3.3-70b-versatile
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=agentic_hybrid_rag
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHUNK_SIZE=900
CHUNK_OVERLAP=150
```

## Troubleshooting

- If indexing fails with a Qdrant connection error, run `docker compose up -d` and confirm `http://localhost:6333/dashboard` opens.
- If a file cannot be parsed, convert it to PDF, TXT, Markdown, CSV, JSON, DOCX, PPTX, or HTML and upload again.
- If the first embedding call is slow, the Hugging Face model is likely downloading locally.
- If answers are missing, confirm `GROQ_API_KEY` is present and valid.

## Tests

```powershell
pytest
```
