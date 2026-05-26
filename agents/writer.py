"""
Writer Agent
------------
Synthesizes validated chunks into a final answer with:
- Inline page citations
- Confidence score
- Source list
- Grounded strictly in retrieved context (no hallucination)
"""

from dataclasses import dataclass
from typing import List
from langchain_ollama import OllamaLLM
from langchain.prompts import PromptTemplate
from agents.retriever import RetrievedChunk
from agents.validator import ValidationResult
from loguru import logger
import os
import time


@dataclass
class FinalAnswer:
    answer: str
    sources: List[dict]         # [{source, page, relevance_score}]
    confidence_score: float
    hallucination_risk: str
    latency_ms: int


WRITER_PROMPT = PromptTemplate(
    input_variables=["question", "context", "risk"],
    template="""You are a precise research assistant. Answer the question using ONLY the provided context.
Always cite sources as [Source: <filename>, Page <n>].
If the context doesn't contain enough information, say so clearly.

Question: {question}

Context:
{context}

Hallucination risk level: {risk}

Instructions:
- Answer in clear, professional prose
- Cite every factual claim with [Source: <filename>, Page <n>]
- Do NOT invent information not in the context
- If risk is "high", start with: "Note: Limited context available. Answer may be incomplete."
- End with a confidence statement

Answer:"""
)


class WriterAgent:
    def __init__(self):
        self.llm = OllamaLLM(
            model=os.getenv("OLLAMA_MODEL", "llama3.2"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=0.2,
        )
        self.chain = WRITER_PROMPT | self.llm

    def _build_context(self, chunks: List[RetrievedChunk]) -> str:
        parts = []
        for i, chunk in enumerate(chunks, 1):
            parts.append(
                f"[{i}] Source: {chunk.source} | Page {chunk.page} | Score: {chunk.score}\n{chunk.content}"
            )
        return "\n\n---\n\n".join(parts)

    def _compute_confidence(self, validation: ValidationResult) -> float:
        if not validation.validated_chunks:
            return 0.0
        avg_rel = sum(v.relevance_score for v in validation.validated_chunks) / len(validation.validated_chunks)
        coverage_bonus = validation.coverage_score * 0.2
        risk_penalty = {"low": 0.0, "medium": 0.05, "high": 0.15}.get(validation.hallucination_risk, 0.0)
        return round(min(avg_rel + coverage_bonus - risk_penalty, 1.0), 3)

    def write(self, question: str, validation: ValidationResult) -> FinalAnswer:
        start = time.time()
        logger.info(f"[Writer] Generating answer from {len(validation.passed_chunks)} chunks")

        chunks_to_use = validation.passed_chunks or [v.chunk for v in validation.validated_chunks[:3]]
        context = self._build_context(chunks_to_use)
        confidence = self._compute_confidence(validation)

        try:
            answer = self.chain.invoke({
                "question": question,
                "context": context,
                "risk": validation.hallucination_risk,
            })
        except Exception as e:
            logger.error(f"[Writer] Generation failed: {e}")
            answer = "Unable to generate answer. Please check Ollama is running."

        latency = int((time.time() - start) * 1000)
        sources = [
            {
                "source": c.source,
                "page": c.page,
                "relevance_score": c.score,
            }
            for c in chunks_to_use
        ]

        logger.info(f"[Writer] Done — confidence: {confidence}, latency: {latency}ms")
        return FinalAnswer(
            answer=answer,
            sources=sources,
            confidence_score=confidence,
            hallucination_risk=validation.hallucination_risk,
            latency_ms=latency,
        )
