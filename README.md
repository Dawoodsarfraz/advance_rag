# Advance RAG

Advance Retrieval-Augmented Generation system using FastAPI, Streamlit, ChromaDB, and Ollama.

## Prerequisites

- Python >= 3.11
- [uv](https://docs.astral.sh/uv/) package manager
- Ollama running locally with a model pulled (e.g., `ollama pull qwen3.5:2b`)

## Setup

```bash
uv sync
```

## Running

Start the backend (terminal 1):

```bash
uv run uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Start the frontend (terminal 2):

```bash
uv run streamlit run frontend/app.py
```

## API Docs

Visit http://localhost:8000/docs for interactive Swagger UI.

## Architecture

```
Upload: File -> Parse -> Chunk -> Embed -> Store in ChromaDB
Query:  Question -> Embed -> Retrieve top-k chunks -> LLM generates answer
```
![Final Output](naive_rag.png)
