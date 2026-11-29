from pydantic import BaseModel


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    mode: str = "advanced"  # "naive" or "advanced"


class SourceChunk(BaseModel):
    text: str
    document_name: str
    chunk_index: int
    rerank_score: float | None = None


class PipelineInfo(BaseModel):
    """Details about the advanced RAG pipeline execution."""
    mode: str  # "naive" or "advanced"
    expanded_queries: list[str] | None = None
    candidates_before_rerank: int | None = None
    candidates_after_rerank: int | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    pipeline: PipelineInfo | None = None


class UploadRequest(BaseModel):
    chunking: str = "semantic"  # "naive" or "semantic"


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    num_chunks: int


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    num_chunks: int
    message: str


class DeleteResponse(BaseModel):
    doc_id: str
    message: str
