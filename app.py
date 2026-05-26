"""
Streamlit UI — Agentic RAG Research Assistant
"""

import streamlit as st
import tempfile
import os
import sys
import time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="Agentic RAG Research Assistant",
    page_icon="🤖",
    layout="wide",
)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Configuration")
    model = st.selectbox("Ollama Model", ["llama3.2", "llama3.1", "mistral", "phi3"], index=0)
    top_k = st.slider("Top-K Retrieval", 3, 10, 5)
    confidence_threshold = st.slider("Confidence Threshold", 0.3, 0.9, 0.7, 0.05)
    os.environ["OLLAMA_MODEL"] = model
    os.environ["TOP_K_RETRIEVAL"] = str(top_k)

    st.divider()
    st.markdown("**Stack**")
    st.markdown("🔗 LangGraph · LangChain  \n🔍 FAISS · sentence-transformers  \n🦙 Ollama (local)  \n📊 MLflow tracking")

# ── Main UI ────────────────────────────────────────────────────────────────────
st.title("🤖 Agentic RAG Research Assistant")
st.caption("Multi-agent pipeline: Plan → Retrieve → Validate → Write · Runs 100% locally")

tab1, tab2, tab3 = st.tabs(["💬 Ask", "📄 Upload Documents", "📊 Metrics"])

# ── Tab 1: Ask ─────────────────────────────────────────────────────────────────
with tab1:
    question = st.text_area(
        "Ask a question about your documents",
        placeholder="e.g. What are the key risks identified in the report?",
        height=80,
    )
    col1, col2 = st.columns([1, 4])
    with col1:
        run_btn = st.button("🔍 Ask", type="primary", use_container_width=True)

    if run_btn and question.strip():
        index_path = os.getenv("FAISS_INDEX_PATH", "data/faiss_index")
        if not os.path.exists(index_path):
            st.warning("⚠️ No documents indexed yet. Upload documents in the **Upload** tab first.")
        else:
            with st.spinner("🧠 Agents thinking..."):
                try:
                    from pipelines.graph import AgenticRAGPipeline
                    pipeline = AgenticRAGPipeline()
                    answer = pipeline.run(question)

                    if answer:
                        # Confidence badge
                        score = answer.confidence_score
                        color = "green" if score >= 0.7 else "orange" if score >= 0.4 else "red"
                        risk_color = {"low": "green", "medium": "orange", "high": "red"}.get(answer.hallucination_risk, "grey")

                        col_a, col_b, col_c = st.columns(3)
                        col_a.metric("Confidence Score", f"{score:.2f}")
                        col_b.metric("Latency", f"{answer.latency_ms}ms")
                        col_c.metric("Hallucination Risk", answer.hallucination_risk.upper())

                        st.divider()
                        st.markdown("### 📝 Answer")
                        st.markdown(answer.answer)

                        if answer.sources:
                            st.divider()
                            st.markdown("### 📚 Sources")
                            for src in answer.sources:
                                st.markdown(f"- **{src['source']}** · Page {src['page']} · Score: `{src['relevance_score']}`")
                    else:
                        st.error("Pipeline returned no answer. Check that Ollama is running.")
                except Exception as e:
                    st.error(f"Error: {e}")
                    st.info("Make sure Ollama is running: `ollama serve` and `ollama pull llama3.2`")

# ── Tab 2: Upload ──────────────────────────────────────────────────────────────
with tab2:
    st.markdown("### Upload PDF or Word Documents")
    uploaded_files = st.file_uploader(
        "Drop files here",
        type=["pdf", "docx"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("🔄 Index Documents", type="primary"):
        from pipelines.ingest import load_documents, chunk_documents, build_vectorstore
        index_path = os.getenv("FAISS_INDEX_PATH", "data/faiss_index")
        all_chunks = []
        progress = st.progress(0)
        for i, f in enumerate(uploaded_files):
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(f.name).suffix) as tmp:
                tmp.write(f.getbuffer())
                tmp_path = tmp.name
            try:
                docs = load_documents(tmp_path)
                # Preserve original filename in metadata
                for d in docs:
                    d.metadata["source"] = f.name
                chunks = chunk_documents(docs)
                all_chunks.extend(chunks)
                st.success(f"✅ {f.name} — {len(chunks)} chunks")
            except Exception as e:
                st.error(f"❌ {f.name}: {e}")
            finally:
                os.unlink(tmp_path)
            progress.progress((i + 1) / len(uploaded_files))

        if all_chunks:
            with st.spinner("Building FAISS index..."):
                build_vectorstore(all_chunks, index_path)
            st.success(f"🎉 Indexed {len(all_chunks)} chunks. Switch to **Ask** tab to query.")

# ── Tab 3: Metrics ─────────────────────────────────────────────────────────────
with tab3:
    st.markdown("### Pipeline Metrics")
    results_path = "evals/results.json"
    if os.path.exists(results_path):
        import json
        with open(results_path) as f:
            data = json.load(f)
        metrics = data.get("metrics", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Questions Evaluated", metrics.get("num_questions", "-"))
        c2.metric("Avg Confidence", f"{metrics.get('avg_confidence_score', 0):.2f}")
        c3.metric("Avg Latency", f"{metrics.get('avg_latency_ms', 0):.0f}ms")
        c4.metric("Answer Rate", f"{metrics.get('answer_rate', 0):.0%}")
        st.divider()
        st.markdown("**Individual Results**")
        for r in data.get("results", []):
            with st.expander(f"Q: {r['question'][:80]}..."):
                st.markdown(f"**Answer:** {r['answer'][:300]}...")
                st.markdown(f"**Confidence:** `{r['confidence_score']}` | **Latency:** `{r['latency_ms']}ms`")
    else:
        st.info("No evaluation results yet. Run `python evals/ragas_eval.py` to generate metrics.")
        st.code("python evals/ragas_eval.py --qa-path evals/golden_qa.json", language="bash")
