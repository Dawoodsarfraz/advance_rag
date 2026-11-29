import chromadb
from rank_bm25 import BM25Okapi

from backend.config import settings
from backend.rag.embedder import embed_texts

_client: chromadb.ClientAPI | None = None


def get_client() -> chromadb.ClientAPI:
    """Lazy-load persistent ChromaDB client (singleton)."""
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=settings.CHROMA_DB_DIR)
    return _client


def get_collection() -> chromadb.Collection:
    """Get or create the documents collection."""
    client = get_client()
    return client.get_or_create_collection(
        name=settings.CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(doc_id: str, filename: str, chunks: list[str]) -> int:
    """
    Embed and store chunks in ChromaDB.
    Each chunk gets a unique ID: "{doc_id}_{chunk_index}".
    Returns number of chunks added.
    """
    if not chunks:
        return 0

    collection = get_collection()
    embeddings = embed_texts(chunks)

    ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
    metadatas = [
        {"doc_id": doc_id, "filename": filename, "chunk_index": i}
        for i in range(len(chunks))
    ]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return len(chunks)


def query_chunks(question: str, top_k: int = 5) -> list[dict]:
    """
    Naive retrieval: embed the question, search ChromaDB, return top-k results.
    Returns list of dicts with keys: text, document_name, chunk_index.
    """
    collection = get_collection()

    if collection.count() == 0:
        return []

    query_embedding = embed_texts([question])

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas"],
    )

    sources = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        sources.append(
            {
                "text": doc,
                "document_name": meta["filename"],
                "chunk_index": meta["chunk_index"],
            }
        )
    return sources


# ---------------------------------------------------------------------------
# Advanced retrieval: hybrid search (vector + BM25) with Reciprocal Rank Fusion
# ---------------------------------------------------------------------------


def _vector_search(query: str, top_k: int) -> list[dict]:
    """Pure vector similarity search via ChromaDB."""
    collection = get_collection()
    if collection.count() == 0:
        return []

    query_embedding = embed_texts([query])
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas"],
    )

    sources = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        sources.append(
            {
                "text": doc,
                "document_name": meta["filename"],
                "chunk_index": meta["chunk_index"],
            }
        )
    return sources


def _bm25_search(query: str, top_k: int) -> list[dict]:
    """BM25 keyword search over all stored chunks."""
    collection = get_collection()
    if collection.count() == 0:
        return []

    all_data = collection.get(include=["documents", "metadatas"])
    documents = all_data["documents"]
    metadatas = all_data["metadatas"]

    if not documents:
        return []

    # Tokenize for BM25
    tokenized_corpus = [doc.lower().split() for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)
    query_tokens = query.lower().split()
    scores = bm25.get_scores(query_tokens)

    # Rank by BM25 score
    scored = list(zip(scores, documents, metadatas))
    scored.sort(key=lambda x: x[0], reverse=True)

    sources = []
    for score, doc, meta in scored[:top_k]:
        sources.append(
            {
                "text": doc,
                "document_name": meta["filename"],
                "chunk_index": meta["chunk_index"],
                "bm25_score": float(score),
            }
        )
    return sources


def _reciprocal_rank_fusion(
    result_lists: list[list[dict]], k: int = 60
) -> list[dict]:
    """
    Reciprocal Rank Fusion (RRF) to merge multiple ranked result lists.

    RRF score = sum( 1 / (k + rank) ) for each list where the doc appears.
    k=60 is the standard constant from the original RRF paper.
    """
    fused_scores: dict[str, float] = {}
    chunk_map: dict[str, dict] = {}

    for result_list in result_lists:
        for rank, chunk in enumerate(result_list):
            # Use text as unique key (same chunk from different searches)
            key = chunk["text"]
            if key not in fused_scores:
                fused_scores[key] = 0.0
                chunk_map[key] = chunk
            fused_scores[key] += 1.0 / (k + rank + 1)

    # Sort by fused score descending
    sorted_keys = sorted(fused_scores.keys(), key=lambda x: fused_scores[x], reverse=True)

    results = []
    for key in sorted_keys:
        chunk = chunk_map[key].copy()
        chunk["rrf_score"] = fused_scores[key]
        results.append(chunk)

    return results


def hybrid_query_chunks(
    queries: list[str], top_k: int | None = None
) -> list[dict]:
    """
    Advanced retrieval: run vector + BM25 search for each query,
    then merge with Reciprocal Rank Fusion.

    Args:
        queries: list of query strings (original + expanded).
        top_k: number of candidates to return (before reranking).

    Returns list of dicts with keys: text, document_name, chunk_index, rrf_score.
    """
    top_k = top_k or settings.RETRIEVAL_TOP_K

    all_results = []
    for query in queries:
        all_results.append(_vector_search(query, top_k))
        all_results.append(_bm25_search(query, top_k))

    fused = _reciprocal_rank_fusion(all_results)
    return fused[:top_k]


def delete_document(doc_id: str) -> None:
    """Delete all chunks belonging to a document."""
    collection = get_collection()
    collection.delete(where={"doc_id": doc_id})


def list_documents() -> list[dict]:
    """
    List all unique documents and their chunk counts.
    Returns list of dicts with keys: doc_id, filename, num_chunks.
    """
    collection = get_collection()

    if collection.count() == 0:
        return []

    all_data = collection.get(include=["metadatas"])

    doc_map: dict[str, dict] = {}
    for meta in all_data["metadatas"]:
        did = meta["doc_id"]
        if did not in doc_map:
            doc_map[did] = {
                "doc_id": did,
                "filename": meta["filename"],
                "num_chunks": 0,
            }
        doc_map[did]["num_chunks"] += 1

    return list(doc_map.values())
