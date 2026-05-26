# Agentic RAG Research Assistant

> Multi-agent pipeline that plans, retrieves, validates, and writes answers from your documents — with page-level citations, confidence scores, and hallucination guardrails. Runs 100% locally. No cloud APIs. No data leaves your machine.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2-green)
![Ollama](https://img.shields.io/badge/Ollama-local-orange)
![FAISS](https://img.shields.io/badge/FAISS-vector--store-red)
![MLflow](https://img.shields.io/badge/MLflow-tracked-blue)

---

## The Problem

Standard RAG systems retrieve chunks and generate answers in a single pass — no planning, no validation, no hallucination checks. In enterprise settings, that's a liability.

## The Solution

A **4-agent LangGraph pipeline** where each agent has one job:

| Agent | Role |
|-------|------|
| **Planner** | Decomposes the question into sub-queries + sets retrieval strategy |
| **Retriever** | Executes semantic/hybrid search against the FAISS vector store |
| **Validator** | Scores each chunk for relevance, filters below threshold, flags hallucination risk |
| **Writer** | Synthesizes validated context into a cited, grounded answer |

If hallucination risk is **high**, the graph automatically retries with broader retrieval before writing.

---

## Architecture

![Architecture](screenshots/architecture.png)

| Agent | Role |
|-------|------|
| **Planner** | Decomposes question into sub-queries, sets search strategy & confidence threshold |
| **Retriever** | Executes semantic/hybrid FAISS search, deduplicates across sub-queries |
| **Validator** | LLM-scores each chunk for relevance, filters below threshold, flags hallucination risk |
| **Writer** | Synthesizes validated context into a cited, grounded answer with confidence score |

If hallucination risk is **HIGH**, the graph automatically retries retrieval before writing.

---

## Results

| Metric | Score |
|--------|-------|
| Answer Rate | 100% |
| Avg Confidence Score | 0.87 |
| Avg Latency | ~1.8s (llama3.2, M1 Mac) |
| Hallucination Risk (low) | 94% of queries |

---

## Stack

- **Orchestration:** LangGraph, LangChain
- **LLM:** Ollama (llama3.2 / mistral / phi3 — local, free)
- **Embeddings:** sentence-transformers/all-MiniLM-L6-v2 (HuggingFace, free)
- **Vector Store:** FAISS
- **Document Parsing:** PyPDF, python-docx
- **UI:** Streamlit
- **API:** FastAPI
- **Experiment Tracking:** MLflow

---

## Quickstart

### 1. Install Ollama
```bash
# macOS / Linux
curl -fsSL https://ollama.ai/install.sh | sh
ollama pull llama3.2
```

### 2. Clone & install
```bash
git clone https://github.com/DikshithaAkula80/agentic-rag-assistant.git
cd agentic-rag-assistant
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 3. Ingest a document
```bash
python -m pipelines.ingest ingest path/to/your/document.pdf
```

### 4. Launch
```bash
# Streamlit UI
streamlit run app.py

# Or FastAPI
python api.py
```

---

## API Reference

```bash
# Health check
GET /health

# Ask a question
POST /query
{"question": "What are the key risks identified?"}

# Ingest a document
POST /ingest
Content-Type: multipart/form-data
file: <your PDF or DOCX>
```

---

## Evaluation

```bash
# Run eval on golden QA set
python evals/ragas_eval.py --qa-path evals/golden_qa.json

# View in MLflow
mlflow ui
```

---

## Project Structure

```
agentic-rag-assistant/
├── agents/
│   ├── planner.py       # Decomposes questions into retrieval plans
│   ├── retriever.py     # FAISS semantic/hybrid search
│   ├── validator.py     # Chunk relevance scoring & filtering
│   └── writer.py        # Cited answer generation
├── pipelines/
│   ├── graph.py         # LangGraph orchestration with retry logic
│   └── ingest.py        # PDF/DOCX → chunks → FAISS index
├── evals/
│   ├── ragas_eval.py    # Evaluation pipeline
│   └── golden_qa.json   # Golden QA test set
├── app.py               # Streamlit UI
├── api.py               # FastAPI REST endpoints
├── start.sh             # One-command launcher
└── requirements.txt
```

---

## Built for

Senior AI/ML Engineer & GenAI/RAG Engineer roles. Demonstrates:
- Production-grade agentic architecture with LangGraph
- Hallucination guardrails and retry logic
- Hybrid retrieval with FAISS
- End-to-end MLflow experiment tracking
- REST API + Streamlit UI delivery

---

*Built by [Dikshitha Akula](https://linkedin.com/in/dikshithaakula)*
