import requests

from backend.config import settings

NAIVE_PROMPT_TEMPLATE = """You are a helpful assistant. Answer the user's question based ONLY on the provided context. If the context does not contain enough information to answer, say so clearly.

Context:
{context}

Question: {question}

Answer:"""

ADVANCED_PROMPT_TEMPLATE = """You are a precise research assistant. Answer the question using ONLY the provided sources.

Instructions:
- Synthesize information across multiple sources when relevant.
- If sources contain conflicting information, acknowledge the conflict.
- Cite source numbers in your answer, e.g. [Source 1].
- If the sources do not contain enough information, state that clearly.
- Be concise but thorough.

Sources:
{context}

Question: {question}

Answer:"""


def _call_ollama(prompt: str) -> str:
    """Send a prompt to Ollama and return the response text."""
    response = requests.post(
        f"{settings.OLLAMA_BASE_URL}/api/generate",
        json={
            "model": settings.OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "think": False,
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["response"]


def _build_context(context_chunks: list[dict]) -> str:
    """Format chunks into numbered source blocks."""
    parts = []
    for i, chunk in enumerate(context_chunks, 1):
        source_label = chunk.get("document_name", "Unknown")
        parts.append(f"[Source {i}] ({source_label}):\n{chunk['text']}")
    return "\n\n".join(parts)


def generate_answer(question: str, context_chunks: list[dict]) -> str:
    """
    Naive RAG generation: simple prompt template.
    """
    context_parts = []
    for i, chunk in enumerate(context_chunks, 1):
        context_parts.append(f"[Source {i}]: {chunk['text']}")
    context = "\n\n".join(context_parts)

    prompt = NAIVE_PROMPT_TEMPLATE.format(context=context, question=question)
    return _call_ollama(prompt)


def generate_answer_advanced(question: str, context_chunks: list[dict]) -> str:
    """
    Advanced RAG generation: structured prompt with source citation instructions.
    """
    context = _build_context(context_chunks)
    prompt = ADVANCED_PROMPT_TEMPLATE.format(context=context, question=question)
    return _call_ollama(prompt)
