import uuid

from fastapi import FastAPI, Form, UploadFile, HTTPException

from backend.config import settings
from backend.models import (
    DeleteResponse,
    DocumentInfo,
    PipelineInfo,
    QueryRequest,
    QueryResponse,
    SourceChunk,
    UploadResponse,
)
from backend.rag.chunker import chunk_text, semantic_chunk_text
from backend.rag.generator import generate_answer, generate_answer_advanced
from backend.rag.parser import parse_document
from backend.rag.query_expander import expand_query
from backend.rag.reranker import rerank
from backend.rag.retriever import (
    add_chunks,
    delete_document,
    hybrid_query_chunks,
    list_documents,
    query_chunks,
)

app = FastAPI(title="Advanced RAG API")

ALLOWED_EXTENSIONS = {"pdf", "txt", "docx"}


@app.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile,
    chunking: str = Form(default="semantic"),
):
    """Upload a document, parse, chunk, embed, and store it."""
    suffix = (
        file.filename.rsplit(".", 1)[-1].lower()
        if file.filename and "." in file.filename
        else ""
    )
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400, detail=f"Unsupported file type: .{suffix}"
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Empty file")

    text = parse_document(file_bytes, file.filename)
    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="No text could be extracted from the document",
        )

    if chunking == "semantic":
        chunks = semantic_chunk_text(
            text, settings.SEMANTIC_CHUNK_MIN, settings.SEMANTIC_CHUNK_MAX
        )
    else:
        chunks = chunk_text(text, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)

    doc_id = uuid.uuid4().hex
    num_chunks = add_chunks(doc_id, file.filename, chunks)

    chunk_label = "semantic" if chunking == "semantic" else "naive"
    return UploadResponse(
        doc_id=doc_id,
        filename=file.filename,
        num_chunks=num_chunks,
        message=f"Processed '{file.filename}' into {num_chunks} chunks ({chunk_label} chunking).",
    )


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    """Accept a question, retrieve relevant chunks, generate an answer."""

    # --- Naive mode: same as before ---
    if req.mode == "naive":
        sources = query_chunks(req.question, top_k=req.top_k)

        if not sources:
            return QueryResponse(
                answer="No documents have been uploaded yet. Please upload some documents first.",
                sources=[],
                pipeline=PipelineInfo(mode="naive"),
            )

        answer = generate_answer(req.question, sources)

        return QueryResponse(
            answer=answer,
            sources=[
                SourceChunk(
                    text=s["text"],
                    document_name=s["document_name"],
                    chunk_index=s["chunk_index"],
                )
                for s in sources
            ],
            pipeline=PipelineInfo(mode="naive"),
        )

    # --- Advanced mode ---
    # Step 1: Query expansion
    expanded_queries = expand_query(req.question)

    # Step 2: Hybrid retrieval (vector + BM25 with RRF)
    candidates = hybrid_query_chunks(expanded_queries, top_k=settings.RETRIEVAL_TOP_K)

    if not candidates:
        return QueryResponse(
            answer="No documents have been uploaded yet. Please upload some documents first.",
            sources=[],
            pipeline=PipelineInfo(
                mode="advanced",
                expanded_queries=expanded_queries,
            ),
        )

    candidates_before = len(candidates)

    # Step 3: Cross-encoder reranking
    reranked = rerank(req.question, candidates, top_k=settings.RERANKER_TOP_K)
    candidates_after = len(reranked)

    # Step 4: Generate answer with advanced prompt
    answer = generate_answer_advanced(req.question, reranked)

    return QueryResponse(
        answer=answer,
        sources=[
            SourceChunk(
                text=s["text"],
                document_name=s["document_name"],
                chunk_index=s["chunk_index"],
                rerank_score=s.get("rerank_score"),
            )
            for s in reranked
        ],
        pipeline=PipelineInfo(
            mode="advanced",
            expanded_queries=expanded_queries,
            candidates_before_rerank=candidates_before,
            candidates_after_rerank=candidates_after,
        ),
    )


@app.get("/documents", response_model=list[DocumentInfo])
async def get_documents():
    """List all uploaded documents."""
    docs = list_documents()
    return [DocumentInfo(**d) for d in docs]


@app.delete("/documents/{doc_id}", response_model=DeleteResponse)
async def remove_document(doc_id: str):
    """Delete a document and all its chunks."""
    delete_document(doc_id)
    return DeleteResponse(doc_id=doc_id, message=f"Document {doc_id} deleted.")
