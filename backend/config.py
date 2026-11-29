from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    # Paths
    CHROMA_DB_DIR: str = str(
        Path(__file__).resolve().parent.parent / "data" / "chroma_db"
    )
    CHROMA_COLLECTION_NAME: str = "documents"

    # Chunking (naive fallback)
    CHUNK_SIZE: int = 500  # characters
    CHUNK_OVERLAP: int = 50  # characters
    # Semantic chunking
    SEMANTIC_CHUNK_MIN: int = 100  # min chars per semantic chunk
    SEMANTIC_CHUNK_MAX: int = 1000  # max chars per semantic chunk

    # Embedding
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Reranker (cross-encoder, auto-downloaded from HuggingFace ~80MB)
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    RERANKER_TOP_K: int = 5  # final results after reranking

    # Ollama (used for LLM generation AND query expansion)
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen3.5:2b"

    # Retrieval
    TOP_K: int = 5  # final results for naive mode
    RETRIEVAL_TOP_K: int = 20  # candidates before reranking
    NUM_QUERY_EXPANSIONS: int = 3  # number of alternate queries

    # Hybrid search weights for Reciprocal Rank Fusion
    VECTOR_WEIGHT: float = 0.5
    BM25_WEIGHT: float = 0.5


settings = Settings()
