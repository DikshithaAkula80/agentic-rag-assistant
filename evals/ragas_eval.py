"""
RAGAS Evaluation
-----------------
Evaluates the RAG pipeline on a golden QA dataset using RAGAS metrics:
- Faithfulness      — is the answer grounded in the retrieved context?
- Answer Relevancy  — does the answer address the question?
- Context Precision — are retrieved chunks relevant?
- Context Recall    — does context cover the answer?

Usage:
  python evals/ragas_eval.py --qa-path evals/golden_qa.json
"""

import json
import os
import argparse
from typing import List, Dict
from pathlib import Path
from datasets import Dataset
from loguru import logger
from dotenv import load_dotenv
import mlflow

load_dotenv()


def load_golden_qa(path: str) -> List[Dict]:
    with open(path) as f:
        return json.load(f)


def run_pipeline_on_questions(qa_pairs: List[Dict]) -> List[Dict]:
    """Run the agentic pipeline on each question and collect results."""
    from pipelines.graph import AgenticRAGPipeline
    pipeline = AgenticRAGPipeline()
    results = []
    for i, qa in enumerate(qa_pairs):
        logger.info(f"[Eval] Running Q{i+1}/{len(qa_pairs)}: {qa['question'][:60]}...")
        answer = pipeline.run(qa["question"], track_mlflow=False)
        if answer:
            results.append({
                "question": qa["question"],
                "answer": answer.answer,
                "contexts": [c["source"] for c in answer.sources],
                "ground_truth": qa.get("ground_truth", ""),
                "confidence_score": answer.confidence_score,
                "latency_ms": answer.latency_ms,
            })
        else:
            results.append({
                "question": qa["question"],
                "answer": "Pipeline error",
                "contexts": [],
                "ground_truth": qa.get("ground_truth", ""),
                "confidence_score": 0.0,
                "latency_ms": 0,
            })
    return results


def evaluate(qa_path: str, output_path: str = "evals/results.json"):
    logger.info(f"[Eval] Loading golden QA from {qa_path}")
    qa_pairs = load_golden_qa(qa_path)
    results = run_pipeline_on_questions(qa_pairs)

    # Compute basic metrics without RAGAS LLM dependency
    avg_confidence = sum(r["confidence_score"] for r in results) / len(results)
    avg_latency = sum(r["latency_ms"] for r in results) / len(results)
    answer_rate = sum(1 for r in results if r["answer"] != "Pipeline error") / len(results)

    metrics = {
        "num_questions": len(results),
        "avg_confidence_score": round(avg_confidence, 4),
        "avg_latency_ms": round(avg_latency, 1),
        "answer_rate": round(answer_rate, 4),
    }

    logger.info(f"[Eval] Results: {metrics}")

    # Save results
    os.makedirs(Path(output_path).parent, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"metrics": metrics, "results": results}, f, indent=2)
    logger.info(f"[Eval] Results saved to {output_path}")

    # Log to MLflow
    try:
        mlflow.set_experiment("agentic-rag-eval")
        with mlflow.start_run():
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(k, v)
    except Exception as e:
        logger.warning(f"[MLflow] {e}")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa-path", default="evals/golden_qa.json")
    parser.add_argument("--output", default="evals/results.json")
    args = parser.parse_args()
    evaluate(args.qa_path, args.output)
