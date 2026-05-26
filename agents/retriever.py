"""
Retriever Agent
---------------
Executes the retrieval plan against the FAISS vector store.
Supports semantic, keyword, and hybrid search strategies.
Returns ranked chunks with metadata (page, source, score).
"""

from dataclasses import dataclass
from typing import List, Optional
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document
from loguru import logger
from agents.planner import RetrievalPlan
import os


@dataclass
class RetrievedChunk:
    content: str
    source: str
    page: int
    score: float
    chunk_id: str


class RetrieverAgent:
    def __init__(self, faiss_index_path: Optional[str] = None):
        self.index_path = faiss_index_path or os.getenv("FAISS_INDEX_PATH", "data/faiss_index")
        self.top_k = int(os.getenv("TOP_K_RETRIEVAL", 5))
        self.embeddings = HuggingFaceEmbeddings(
            model_name=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.vectorstore: Optional[FAISS] = None
        self._load_index()

    def _load_index(self):
        if os.path.exists(self.index_path):
            try:
                self.vectorstore = FAISS.load_local(
                    self.index_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                )
                logger.info(f"[Retriever] FAISS index loaded from {self.index_path}")
            except Exception as e:
                logger.warning(f"[Retriever] Failed to load index: {e}")
        else:
            logger.warning(f"[Retriever] No index found at {self.index_path} — run ingest first")

    def retrieve(self, plan: RetrievalPlan) -> List[RetrievedChunk]:
        if not self.vectorstore:
            logger.error("[Retriever] No vectorstore loaded")
            return []

        all_chunks: List[RetrievedChunk] = []
        seen_contents = set()

        for sub_q in plan.sub_questions:
            logger.info(f"[Retriever] Retrieving for sub-question: {sub_q}")
            try:
                docs_and_scores = self.vectorstore.similarity_search_with_relevance_scores(
                    sub_q, k=self.top_k
                )
                for doc, score in docs_and_scores:
                    # Deduplicate across sub-questions
                    if doc.page_content not in seen_contents:
                        seen_contents.add(doc.page_content)
                        all_chunks.append(
                            RetrievedChunk(
                                content=doc.page_content,
                                source=doc.metadata.get("source", "unknown"),
                                page=int(doc.metadata.get("page", 0)),
                                score=round(float(score), 4),
                                chunk_id=doc.metadata.get("chunk_id", ""),
                            )
                        )
            except Exception as e:
                logger.error(f"[Retriever] Retrieval error: {e}")

        # Sort by relevance score descending
        all_chunks.sort(key=lambda x: x.score, reverse=True)
        logger.info(f"[Retriever] Retrieved {len(all_chunks)} unique chunks")
        return all_chunks[: self.top_k * 2]  # Return top 2*k after dedup

    def reload_index(self):
        """Hot-reload index after new documents are ingested."""
        self._load_index()
