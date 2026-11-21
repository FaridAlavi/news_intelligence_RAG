FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf_cache

WORKDIR /app

# Install lightweight CPU-only PyTorch first for sentence-transformers (skips 2.5+ GB CUDA wheels)
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.0,<2.7.0"

# Install Python dependencies in a cached layer
COPY requirements.txt ./
RUN pip install -r requirements.txt

# Pre-download embedding and Cross-Encoder models into the image for fast, offline startup
RUN mkdir -p "${HF_HOME}" && \
    python -c "from sentence_transformers import CrossEncoder, SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('BAAI/bge-reranker-base')"

# Lock Hugging Face libraries to offline cache mode at container runtime
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# Install the rag_news package from src/ and run under an unprivileged user
RUN useradd --create-home --shell /bin/bash appuser
COPY pyproject.toml ./
COPY src/ ./src/
RUN pip install --no-deps . && \
    chown -R appuser:appuser /app "${HF_HOME}"

USER appuser

EXPOSE 8000

CMD ["uvicorn", "rag_news.api:app", "--host", "0.0.0.0", "--port", "8000"]

