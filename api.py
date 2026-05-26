"""
FastAPI REST API — Agentic RAG Research Assistant
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import tempfile
import os
from pathlib import Path
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

app = FastAPI(
    title="Agentic RAG Research Assistant",
    description="Multi-agent RAG pipeline: Plan → Retrieve → Validate → Write",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str
    track_mlflow: bool = True


class SourceRef(BaseModel):
    source: str
    page: int
    relevance_score: float


class QueryResponse(BaseModel):
    answer: str
    confidence_score: float
    hallucination_risk: str
    latency_ms: int
    sources: List[SourceRef]


class IngestResponse(BaseModel):
    filename: str
    chunks_indexed: int
    status: str


@app.get("/health")
def health():
    return {"status": "ok", "model": os.getenv("OLLAMA_MODEL", "llama3.2")}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """Run the agentic RAG pipeline on a question."""
    index_path = os.getenv("FAISS_INDEX_PATH", "data/faiss_index")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=400, detail="No documents indexed. POST to /ingest first.")
    try:
        from pipelines.graph import AgenticRAGPipeline
        pipeline = AgenticRAGPipeline()
        answer = pipeline.run(request.question, track_mlflow=request.track_mlflow)
        if not answer:
            raise HTTPException(status_code=500, detail="Pipeline returned no answer")
        return QueryResponse(
            answer=answer.answer,
            confidence_score=answer.confidence_score,
            hallucination_risk=answer.hallucination_risk,
            latency_ms=answer.latency_ms,
            sources=[SourceRef(**s) for s in answer.sources],
        )
    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...)):
    """Ingest a PDF or DOCX file into the vector store."""
    if not file.filename.lower().endswith((".pdf", ".docx")):
        raise HTTPException(status_code=400, detail="Only PDF and DOCX files supported")
    try:
        from pipelines.ingest import load_documents, chunk_documents, build_vectorstore
        index_path = os.getenv("FAISS_INDEX_PATH", "data/faiss_index")
        contents = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name
        docs = load_documents(tmp_path)
        for d in docs:
            d.metadata["source"] = file.filename
        chunks = chunk_documents(docs)
        build_vectorstore(chunks, index_path)
        os.unlink(tmp_path)
        return IngestResponse(filename=file.filename, chunks_indexed=len(chunks), status="success")
    except Exception as e:
        logger.error(f"Ingest error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", 8000)),
        reload=True,
    )
