#!/bin/bash
# Start the Agentic RAG Assistant
# Usage: ./start.sh [api|ui|both]

set -e

MODE=${1:-both}

echo "🤖 Agentic RAG Research Assistant"
echo "=================================="

# Check Ollama is running
if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "⚠️  Ollama is not running. Starting it..."
    ollama serve &
    sleep 3
fi

# Pull model if not available
MODEL=${OLLAMA_MODEL:-llama3.2}
echo "📦 Checking model: $MODEL"
ollama pull $MODEL 2>/dev/null || echo "Model already available"

case $MODE in
  api)
    echo "🚀 Starting FastAPI on port 8000..."
    python api.py
    ;;
  ui)
    echo "🚀 Starting Streamlit on port 8501..."
    streamlit run app.py --server.port 8501
    ;;
  both)
    echo "🚀 Starting FastAPI on port 8000..."
    python api.py &
    echo "🚀 Starting Streamlit on port 8501..."
    streamlit run app.py --server.port 8501
    ;;
  *)
    echo "Usage: ./start.sh [api|ui|both]"
    exit 1
    ;;
esac
