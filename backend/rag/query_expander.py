import requests

from backend.config import settings

EXPANSION_PROMPT = """Generate {n} different versions of the following question.
Each version should capture the same intent but use different wording or perspective.
Return ONLY the questions, one per line, no numbering or bullets.

Original question: {question}

Alternative questions:"""


def expand_query(question: str, n: int | None = None) -> list[str]:
    """
    Use the Ollama LLM to generate alternate phrasings of a query.

    This improves recall by retrieving chunks that match different
    wordings of the same question. Returns the original + expanded queries.
    """
    n = n or settings.NUM_QUERY_EXPANSIONS

    prompt = EXPANSION_PROMPT.format(n=n, question=question)

    try:
        response = requests.post(
            f"{settings.OLLAMA_BASE_URL}/api/generate",
            json={
                "model": settings.OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": 200},
                "think": False,
            },
            timeout=60,
        )
        response.raise_for_status()

        raw = response.json()["response"].strip()
        # Parse lines, filter empty ones
        expanded = [q.strip() for q in raw.split("\n") if q.strip()]
        # Limit to requested count
        expanded = expanded[:n]
    except Exception:
        # If expansion fails, just use the original query
        expanded = []

    # Always include the original query first
    return [question] + expanded
