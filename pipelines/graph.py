"""
LangGraph Orchestration Pipeline
---------------------------------
Wires the 4 agents into a stateful graph:
  Plan → Retrieve → Validate → Write
with conditional edges for retry logic and hallucination guardrails.
"""

from typing import TypedDict, List, Optional, Any
from langgraph.graph import StateGraph, END
from agents.planner import PlannerAgent, RetrievalPlan
from agents.retriever import RetrieverAgent, RetrievedChunk
from agents.validator import ValidatorAgent, ValidationResult
from agents.writer import WriterAgent, FinalAnswer
from loguru import logger
import mlflow
import os
import time


# ── State schema ──────────────────────────────────────────────────────────────
class RAGState(TypedDict):
    question: str
    plan: Optional[RetrievalPlan]
    chunks: List[RetrievedChunk]
    validation: Optional[ValidationResult]
    answer: Optional[FinalAnswer]
    retry_count: int
    error: Optional[str]


# ── Agent node functions ───────────────────────────────────────────────────────
def plan_node(state: RAGState, planner: PlannerAgent) -> RAGState:
    try:
        plan = planner.plan(state["question"])
        return {**state, "plan": plan}
    except Exception as e:
        return {**state, "error": f"Planning failed: {e}"}


def retrieve_node(state: RAGState, retriever: RetrieverAgent) -> RAGState:
    if state.get("error"):
        return state
    try:
        chunks = retriever.retrieve(state["plan"])
        return {**state, "chunks": chunks}
    except Exception as e:
        return {**state, "error": f"Retrieval failed: {e}"}


def validate_node(state: RAGState, validator: ValidatorAgent) -> RAGState:
    if state.get("error"):
        return state
    try:
        validation = validator.validate(state["plan"], state["chunks"])
        return {**state, "validation": validation}
    except Exception as e:
        return {**state, "error": f"Validation failed: {e}"}


def write_node(state: RAGState, writer: WriterAgent) -> RAGState:
    if state.get("error"):
        return state
    try:
        answer = writer.write(state["question"], state["validation"])
        return {**state, "answer": answer}
    except Exception as e:
        return {**state, "error": f"Writing failed: {e}"}


def should_retry(state: RAGState) -> str:
    """Retry if hallucination risk is high and we haven't retried yet."""
    if state.get("error"):
        return "end"
    risk = state["validation"].hallucination_risk if state.get("validation") else "low"
    retry_count = state.get("retry_count", 0)
    if risk == "high" and retry_count < 1:
        logger.warning("[Graph] High hallucination risk — retrying with broader retrieval")
        return "retry"
    return "write"


# ── Graph builder ─────────────────────────────────────────────────────────────
class AgenticRAGPipeline:
    def __init__(self):
        self.planner = PlannerAgent()
        self.retriever = RetrieverAgent()
        self.validator = ValidatorAgent()
        self.writer = WriterAgent()
        self.graph = self._build_graph()

    def _build_graph(self) -> Any:
        builder = StateGraph(RAGState)

        builder.add_node("plan", lambda s: plan_node(s, self.planner))
        builder.add_node("retrieve", lambda s: retrieve_node(s, self.retriever))
        builder.add_node("validate", lambda s: validate_node(s, self.validator))
        builder.add_node("write", lambda s: write_node(s, self.writer))

        builder.set_entry_point("plan")
        builder.add_edge("plan", "retrieve")
        builder.add_edge("retrieve", "validate")
        builder.add_conditional_edges(
            "validate",
            should_retry,
            {
                "write": "write",
                "retry": "retrieve",
                "end": END,
            },
        )
        builder.add_edge("write", END)

        return builder.compile()

    def run(self, question: str, track_mlflow: bool = True) -> FinalAnswer:
        start = time.time()
        logger.info(f"[Pipeline] Running query: {question}")

        initial_state: RAGState = {
            "question": question,
            "plan": None,
            "chunks": [],
            "validation": None,
            "answer": None,
            "retry_count": 0,
            "error": None,
        }

        if track_mlflow:
            mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "mlruns"))
            mlflow.set_experiment("agentic-rag-assistant")
            with mlflow.start_run():
                result = self.graph.invoke(initial_state)
                self._log_metrics(result, time.time() - start)
        else:
            result = self.graph.invoke(initial_state)

        if result.get("error"):
            logger.error(f"[Pipeline] Error: {result['error']}")

        return result.get("answer")

    def _log_metrics(self, result: RAGState, elapsed: float):
        try:
            answer = result.get("answer")
            validation = result.get("validation")
            if answer:
                mlflow.log_metric("confidence_score", answer.confidence_score)
                mlflow.log_metric("latency_ms", answer.latency_ms)
                mlflow.log_metric("total_latency_s", round(elapsed, 2))
                mlflow.log_param("hallucination_risk", answer.hallucination_risk)
                mlflow.log_param("model", os.getenv("OLLAMA_MODEL", "llama3.2"))
            if validation:
                mlflow.log_metric("chunks_passed", len(validation.passed_chunks))
                mlflow.log_metric("coverage_score", validation.coverage_score)
        except Exception as e:
            logger.warning(f"[MLflow] Logging failed: {e}")
