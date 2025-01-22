import uuid
import hashlib
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.config import settings
from app.parsers import parse_file
from app.chunker import split_text
from app.vectorstore import store
from app import rag

app = FastAPI(
    title="docmind",
    description="RAG-powered document intelligence API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


class QueryResponse(BaseModel):
    answer: str
    sources: list
    confidence: float
    model: str
    tokens_used: int


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "documents": len(store.get_documents()),
        "total_chunks": store.total_chunks,
        "embedding_model": settings.embedding_model,
        "llm_model": settings.openai_model,
    }


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        text = parse_file(file.filename, file_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not text.strip():
        raise HTTPException(status_code=400, detail="No text content extracted")

    doc_id = hashlib.md5(file_bytes).hexdigest()[:12]
    metadata = {
        "filename": file.filename,
        "size_bytes": len(file_bytes),
        "char_count": len(text),
    }

    chunks = split_text(text, doc_id=doc_id, metadata=metadata)
    added = await store.add_chunks(chunks)

    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "chunks_created": added,
        "char_count": len(text),
    }


@app.post("/query", response_model=QueryResponse)
async def query_documents(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    result = await rag.query(req.question, top_k=req.top_k)
    return QueryResponse(**result)


@app.get("/documents")
async def list_documents():
    return {"documents": store.get_documents(), "total_chunks": store.total_chunks}


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    removed = store.delete_document(doc_id)
    if removed == 0:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"doc_id": doc_id, "chunks_removed": removed}
