"""
Validator Agent
---------------
Scores each retrieved chunk for relevance to the original question.
Filters out chunks below the confidence threshold.
Flags hallucination risk if retrieved context is insufficient.
"""

from dataclasses import dataclass
from typing import List, Tuple
from langchain_ollama import OllamaLLM
from langchain.prompts import PromptTemplate
from agents.planner import RetrievalPlan
from agents.retriever import RetrievedChunk
from loguru import logger
import os
import json
import re


@dataclass
class ValidatedChunk:
    chunk: RetrievedChunk
    relevance_score: float      # 0.0 - 1.0 LLM-judged relevance
    passes_threshold: bool
    reason: str


@dataclass
class ValidationResult:
    validated_chunks: List[ValidatedChunk]
    passed_chunks: List[RetrievedChunk]
    hallucination_risk: str     # "low" | "medium" | "high"
    coverage_score: float


VALIDATOR_PROMPT = PromptTemplate(
    input_variables=["question", "chunk", "source", "page"],
    template="""Rate how relevant this text chunk is to answering the question.

Question: {question}

Chunk (from {source}, page {page}):
{chunk}

Return ONLY valid JSON (no markdown):
{{
  "relevance_score": <0.0 to 1.0>,
  "reason": "<one sentence>"
}}
"""
)


class ValidatorAgent:
    def __init__(self):
        self.llm = OllamaLLM(
            model=os.getenv("OLLAMA_MODEL", "llama3.2"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=0.0,
        )
        self.chain = VALIDATOR_PROMPT | self.llm

    def validate(self, plan: RetrievalPlan, chunks: List[RetrievedChunk]) -> ValidationResult:
        logger.info(f"[Validator] Validating {len(chunks)} chunks")
        validated: List[ValidatedChunk] = []

        for chunk in chunks:
            try:
                raw = self.chain.invoke({
                    "question": plan.original_question,
                    "chunk": chunk.content[:800],   # Truncate for speed
                    "source": chunk.source,
                    "page": chunk.page,
                })
                clean = re.sub(r"```json|```", "", raw).strip()
                parsed = json.loads(clean)
                rel_score = float(parsed.get("relevance_score", chunk.score))
                reason = parsed.get("reason", "")
            except Exception:
                # Fall back to vector similarity score
                rel_score = chunk.score
                reason = "Fallback: using vector similarity score"

            passes = rel_score >= plan.confidence_threshold
            validated.append(ValidatedChunk(
                chunk=chunk,
                relevance_score=rel_score,
                passes_threshold=passes,
                reason=reason,
            ))

        passed = [v.chunk for v in validated if v.passes_threshold]
        coverage = len(passed) / max(len(chunks), 1)

        if coverage >= 0.6:
            risk = "low"
        elif coverage >= 0.3:
            risk = "medium"
        else:
            risk = "high"

        logger.info(f"[Validator] Passed: {len(passed)}/{len(chunks)} | Risk: {risk}")
        return ValidationResult(
            validated_chunks=validated,
            passed_chunks=passed,
            hallucination_risk=risk,
            coverage_score=round(coverage, 3),
        )
