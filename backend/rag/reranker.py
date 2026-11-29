from sentence_transformers import CrossEncoder

from backend.config import settings

_model: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    """Lazy-load the cross-encoder reranker (singleton)."""
    global _model
    if _model is None:
        _model = CrossEncoder(settings.RERANKER_MODEL)
    return _model


def rerank(query: str, chunks: list[dict], top_k: int | None = None) -> list[dict]:
    """
    Re-score retrieved chunks using a cross-encoder.

    Takes (query, chunk_text) pairs, scores them, and returns the top_k
    most relevant chunks sorted by relevance score (descending).

    Each chunk dict must have a "text" key. A "rerank_score" key is added.
    """
    if not chunks:
        return []

    top_k = top_k or settings.RERANKER_TOP_K
    model = get_reranker()

    pairs = [(query, chunk["text"]) for chunk in chunks]
    scores = model.predict(pairs)

    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = float(score)

    ranked = sorted(chunks, key=lambda c: c["rerank_score"], reverse=True)
    return ranked[:top_k]
