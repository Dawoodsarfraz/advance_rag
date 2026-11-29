import re


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Naive chunking: fixed-size character chunks with overlap.
    Returns a list of chunk strings. Empty/whitespace-only chunks are discarded.
    """
    if not text or not text.strip():
        return []

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def semantic_chunk_text(
    text: str, min_size: int = 100, max_size: int = 1000
) -> list[str]:
    """
    Semantic chunking: split on sentence boundaries, then merge small
    sentences into chunks that respect min/max size constraints.

    Preserves complete sentences so chunks are more meaningful
    than arbitrary character splits.
    """
    if not text or not text.strip():
        return []

    # Split into sentences (handles ., !, ? followed by whitespace)
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        return []

    chunks = []
    current_chunk = ""

    for sentence in sentences:
        # If adding this sentence exceeds max_size and we already have content
        if current_chunk and len(current_chunk) + len(sentence) + 1 > max_size:
            if len(current_chunk) >= min_size:
                chunks.append(current_chunk.strip())
                current_chunk = sentence
            else:
                current_chunk += " " + sentence
        else:
            if current_chunk:
                current_chunk += " " + sentence
            else:
                current_chunk = sentence

    # Don't lose the last chunk
    if current_chunk.strip():
        if len(current_chunk.strip()) < min_size and chunks:
            chunks[-1] = chunks[-1] + " " + current_chunk.strip()
        else:
            chunks.append(current_chunk.strip())

    return chunks
