"""
Planner Agent
-------------
Decomposes a user question into a structured retrieval plan:
- Identifies sub-questions
- Determines search strategy (semantic / keyword / hybrid)
- Sets confidence threshold for validation
"""

from dataclasses import dataclass
from typing import List
from langchain_ollama import OllamaLLM
from langchain.prompts import PromptTemplate
from loguru import logger
import os
import json
import re


@dataclass
class RetrievalPlan:
    original_question: str
    sub_questions: List[str]
    search_strategy: str       # "semantic" | "keyword" | "hybrid"
    confidence_threshold: float
    reasoning: str


PLANNER_PROMPT = PromptTemplate(
    input_variables=["question"],
    template="""You are a research planning agent. Analyze the question and create a retrieval plan.

Question: {question}

Return ONLY a valid JSON object with this exact structure (no markdown, no extra text):
{{
  "sub_questions": ["<sub-question 1>", "<sub-question 2>"],
  "search_strategy": "hybrid",
  "confidence_threshold": 0.7,
  "reasoning": "<one sentence on why you chose this strategy>"
}}

Rules:
- sub_questions: break the question into 1-3 focused retrieval queries
- search_strategy: use "semantic" for conceptual questions, "keyword" for factual lookups, "hybrid" for complex
- confidence_threshold: 0.6 for general questions, 0.8 for factual/critical questions
"""
)


class PlannerAgent:
    def __init__(self):
        self.llm = OllamaLLM(
            model=os.getenv("OLLAMA_MODEL", "llama3.2"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=0.1,
        )
        self.chain = PLANNER_PROMPT | self.llm

    def plan(self, question: str) -> RetrievalPlan:
        logger.info(f"[Planner] Planning retrieval for: {question}")
        try:
            raw = self.chain.invoke({"question": question})
            # Strip any markdown fences if model adds them
            clean = re.sub(r"```json|```", "", raw).strip()
            parsed = json.loads(clean)
            plan = RetrievalPlan(
                original_question=question,
                sub_questions=parsed.get("sub_questions", [question]),
                search_strategy=parsed.get("search_strategy", "hybrid"),
                confidence_threshold=float(parsed.get("confidence_threshold", 0.7)),
                reasoning=parsed.get("reasoning", ""),
            )
            logger.info(f"[Planner] Plan created — strategy: {plan.search_strategy}, sub-questions: {len(plan.sub_questions)}")
            return plan
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"[Planner] Parse failed ({e}), using fallback plan")
            return RetrievalPlan(
                original_question=question,
                sub_questions=[question],
                search_strategy="hybrid",
                confidence_threshold=0.7,
                reasoning="Fallback: direct retrieval",
            )
