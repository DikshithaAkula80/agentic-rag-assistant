"""
Unit tests — no Ollama required, uses mocks for LLM calls.
"""

import pytest
from unittest.mock import MagicMock, patch
from dataclasses import dataclass
from typing import List


# ── Planner tests ──────────────────────────────────────────────────────────────
class TestPlannerAgent:
    def test_plan_fallback_on_bad_json(self):
        """Planner should return fallback plan when LLM returns bad JSON."""
        with patch("agents.planner.OllamaLLM") as mock_llm_class:
            mock_llm = MagicMock()
            mock_llm_class.return_value = mock_llm
            mock_chain = MagicMock()
            mock_chain.invoke.return_value = "not valid json at all"

            from agents.planner import PlannerAgent, RetrievalPlan
            agent = PlannerAgent.__new__(PlannerAgent)
            agent.llm = mock_llm
            agent.chain = mock_chain

            plan = agent.plan("What is the main topic?")
            assert plan.original_question == "What is the main topic?"
            assert len(plan.sub_questions) >= 1
            assert plan.search_strategy in ["semantic", "keyword", "hybrid"]

    def test_plan_parses_valid_json(self):
        """Planner should parse valid JSON response correctly."""
        valid_response = '''{
            "sub_questions": ["What is the main topic?", "What are key findings?"],
            "search_strategy": "semantic",
            "confidence_threshold": 0.75,
            "reasoning": "Conceptual question requires semantic search"
        }'''
        with patch("agents.planner.OllamaLLM"):
            from agents.planner import PlannerAgent, RetrievalPlan
            agent = PlannerAgent.__new__(PlannerAgent)
            agent.chain = MagicMock()
            agent.chain.invoke.return_value = valid_response

            plan = agent.plan("What is the main topic?")
            assert len(plan.sub_questions) == 2
            assert plan.search_strategy == "semantic"
            assert plan.confidence_threshold == 0.75


# ── Retriever tests ────────────────────────────────────────────────────────────
class TestRetrieverAgent:
    def test_retrieve_returns_empty_without_index(self, tmp_path):
        """Retriever should return empty list when no index exists."""
        with patch("agents.retriever.HuggingFaceEmbeddings"):
            from agents.retriever import RetrieverAgent
            from agents.planner import RetrievalPlan
            agent = RetrieverAgent.__new__(RetrieverAgent)
            agent.vectorstore = None
            agent.top_k = 5
            agent.index_path = str(tmp_path / "nonexistent")

            plan = RetrievalPlan(
                original_question="test",
                sub_questions=["test"],
                search_strategy="semantic",
                confidence_threshold=0.7,
                reasoning="test",
            )
            result = agent.retrieve(plan)
            assert result == []

    def test_deduplication(self):
        """Retriever should deduplicate identical chunks across sub-questions."""
        from agents.retriever import RetrieverAgent, RetrievedChunk
        from agents.planner import RetrievalPlan
        from langchain.schema import Document

        agent = RetrieverAgent.__new__(RetrieverAgent)
        agent.top_k = 5
        agent.vectorstore = MagicMock()

        duplicate_doc = Document(
            page_content="Same content",
            metadata={"source": "test.pdf", "page": 1, "chunk_id": "c1"}
        )
        agent.vectorstore.similarity_search_with_relevance_scores.return_value = [
            (duplicate_doc, 0.9)
        ]

        plan = RetrievalPlan(
            original_question="test",
            sub_questions=["question 1", "question 2"],  # Two sub-questions
            search_strategy="hybrid",
            confidence_threshold=0.7,
            reasoning="test",
        )
        chunks = agent.retrieve(plan)
        # Same content should appear only once
        contents = [c.content for c in chunks]
        assert len(contents) == len(set(contents))


# ── Validator tests ────────────────────────────────────────────────────────────
class TestValidatorAgent:
    def test_hallucination_risk_high_when_no_chunks_pass(self):
        """Risk should be high when no chunks pass the threshold."""
        with patch("agents.validator.OllamaLLM"):
            from agents.validator import ValidatorAgent
            from agents.retriever import RetrievedChunk
            from agents.planner import RetrievalPlan

            agent = ValidatorAgent.__new__(ValidatorAgent)
            agent.chain = MagicMock()
            agent.chain.invoke.return_value = '{"relevance_score": 0.1, "reason": "Not relevant"}'

            plan = RetrievalPlan("q", ["q"], "semantic", 0.7, "")
            chunks = [
                RetrievedChunk("content", "file.pdf", 1, 0.2, "c1"),
                RetrievedChunk("content2", "file.pdf", 2, 0.2, "c2"),
            ]
            result = agent.validate(plan, chunks)
            assert result.hallucination_risk == "high"
            assert len(result.passed_chunks) == 0

    def test_hallucination_risk_low_when_most_pass(self):
        """Risk should be low when most chunks pass threshold."""
        with patch("agents.validator.OllamaLLM"):
            from agents.validator import ValidatorAgent
            from agents.retriever import RetrievedChunk
            from agents.planner import RetrievalPlan

            agent = ValidatorAgent.__new__(ValidatorAgent)
            agent.chain = MagicMock()
            agent.chain.invoke.return_value = '{"relevance_score": 0.9, "reason": "Highly relevant"}'

            plan = RetrievalPlan("q", ["q"], "semantic", 0.7, "")
            chunks = [
                RetrievedChunk("content", "file.pdf", 1, 0.9, "c1"),
                RetrievedChunk("content2", "file.pdf", 2, 0.9, "c2"),
                RetrievedChunk("content3", "file.pdf", 3, 0.9, "c3"),
            ]
            result = agent.validate(plan, chunks)
            assert result.hallucination_risk == "low"


# ── Writer tests ───────────────────────────────────────────────────────────────
class TestWriterAgent:
    def test_confidence_score_penalised_for_high_risk(self):
        """Confidence score should be lower when hallucination risk is high."""
        with patch("agents.writer.OllamaLLM"):
            from agents.writer import WriterAgent
            from agents.validator import ValidationResult, ValidatedChunk
            from agents.retriever import RetrievedChunk

            agent = WriterAgent.__new__(WriterAgent)
            agent.chain = MagicMock()
            agent.chain.invoke.return_value = "Generated answer"

            chunk = RetrievedChunk("content", "file.pdf", 1, 0.8, "c1")
            validated_chunk = ValidatedChunk(chunk, 0.8, True, "relevant")

            high_risk_validation = ValidationResult(
                validated_chunks=[validated_chunk],
                passed_chunks=[chunk],
                hallucination_risk="high",
                coverage_score=0.3,
            )
            low_risk_validation = ValidationResult(
                validated_chunks=[validated_chunk],
                passed_chunks=[chunk],
                hallucination_risk="low",
                coverage_score=0.9,
            )

            high_risk_answer = agent.write("question", high_risk_validation)
            low_risk_answer = agent.write("question", low_risk_validation)

            assert high_risk_answer.confidence_score < low_risk_answer.confidence_score

    def test_sources_populated_correctly(self):
        """Writer should populate sources from passed chunks."""
        with patch("agents.writer.OllamaLLM"):
            from agents.writer import WriterAgent
            from agents.validator import ValidationResult, ValidatedChunk
            from agents.retriever import RetrievedChunk

            agent = WriterAgent.__new__(WriterAgent)
            agent.chain = MagicMock()
            agent.chain.invoke.return_value = "Answer"

            chunk = RetrievedChunk("content", "report.pdf", 5, 0.85, "c1")
            validated = ValidationResult(
                validated_chunks=[ValidatedChunk(chunk, 0.85, True, "relevant")],
                passed_chunks=[chunk],
                hallucination_risk="low",
                coverage_score=1.0,
            )
            answer = agent.write("question", validated)
            assert len(answer.sources) == 1
            assert answer.sources[0]["source"] == "report.pdf"
            assert answer.sources[0]["page"] == 5
