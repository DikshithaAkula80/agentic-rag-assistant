"""
Ingestion Pipeline
------------------
Ingests PDF and Word documents into a FAISS vector store.
- Chunks documents with overlap
- Assigns chunk IDs and metadata (source, page)
- Persists FAISS index to disk
"""

import os
import hashlib
from pathlib import Path
from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from loguru import logger
from dotenv import load_dotenv
import typer

load_dotenv()
app = typer.Typer()


def load_documents(file_path: str) -> List[Document]:
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext in [".docx", ".doc"]:
        loader = Docx2txtLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    docs = loader.load()
    logger.info(f"Loaded {len(docs)} pages from {file_path}")
    return docs


def chunk_documents(docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=int(os.getenv("CHUNK_SIZE", 512)),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", 64)),
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    # Add chunk IDs
    for i, chunk in enumerate(chunks):
        content_hash = hashlib.md5(chunk.page_content.encode()).hexdigest()[:8]
        chunk.metadata["chunk_id"] = f"chunk_{i}_{content_hash}"
        chunk.metadata["source"] = Path(chunk.metadata.get("source", "unknown")).name
    logger.info(f"Created {len(chunks)} chunks")
    return chunks


def build_vectorstore(chunks: List[Document], index_path: str) -> FAISS:
    embeddings = HuggingFaceEmbeddings(
        model_name=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    logger.info("Building FAISS index...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    os.makedirs(index_path, exist_ok=True)
    vectorstore.save_local(index_path)
    logger.info(f"FAISS index saved to {index_path}")
    return vectorstore


@app.command()
def ingest(
    file_path: str = typer.Argument(..., help="Path to PDF or DOCX file"),
    index_path: str = typer.Option(None, help="FAISS index output path"),
):
    """Ingest a document into the vector store."""
    index_path = index_path or os.getenv("FAISS_INDEX_PATH", "data/faiss_index")
    docs = load_documents(file_path)
    chunks = chunk_documents(docs)
    build_vectorstore(chunks, index_path)
    logger.info(f"✅ Ingestion complete — {len(chunks)} chunks indexed")


@app.command()
def ingest_directory(
    dir_path: str = typer.Argument(..., help="Directory containing PDFs/DOCXs"),
    index_path: str = typer.Option(None, help="FAISS index output path"),
):
    """Ingest all documents in a directory."""
    index_path = index_path or os.getenv("FAISS_INDEX_PATH", "data/faiss_index")
    all_chunks = []
    for f in Path(dir_path).glob("**/*"):
        if f.suffix.lower() in [".pdf", ".docx", ".doc"]:
            try:
                docs = load_documents(str(f))
                all_chunks.extend(chunk_documents(docs))
            except Exception as e:
                logger.warning(f"Skipping {f}: {e}")
    if all_chunks:
        build_vectorstore(all_chunks, index_path)
        logger.info(f"✅ Ingested {len(all_chunks)} chunks from {dir_path}")
    else:
        logger.warning("No documents found")


if __name__ == "__main__":
    app()
