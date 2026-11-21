"""Phase 4 FastAPI service exposing `GET /` Web UI, `GET /health`, and `POST /query`."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
import httpx
import ollama
import psycopg

from rag_news.db import get_db_status, init_db
from rag_news.llm import get_ollama_base_url, get_ollama_model
from rag_news.rag import RAGPipeline, get_rag_pipeline
from rag_news.schemas import HealthResponse, QueryRequest, QueryResponse

_INDEX_HTML_PATH = Path(__file__).resolve().parent / "static" / "index.html"


def _check_ollama_reachable(base_url: str, timeout: float = 2.0) -> tuple[bool, str | None]:
    """Perform a fast HTTP check against Ollama `/api/tags` without loading model weights."""
    try:
        resp = httpx.get(f"{base_url}/api/tags", timeout=timeout)
        resp.raise_for_status()
        return True, None
    except Exception as exc:
        return False, f"Ollama unreachable at {base_url}: {exc}"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Ensure PostgreSQL schema exists and warm local embedding/reranker models on server startup."""
    init_db()
    app.state.pipeline = get_rag_pipeline()
    yield


app = FastAPI(
    title="News Intelligence RAG API",
    description=(
        "Time- and category-aware Retrieval-Augmented Generation service over BBC News "
        "powered by PostgreSQL + pgvector, Cross-Encoder reranking, and local Ollama LLMs."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def get_pipeline(request: Request) -> RAGPipeline:
    """FastAPI dependency returning the warm RAGPipeline instance (overridable in tests)."""
    existing = getattr(request.app.state, "pipeline", None)
    if isinstance(existing, RAGPipeline):
        return existing
    return get_rag_pipeline()


@app.get(
    "/",
    response_class=HTMLResponse,
    include_in_schema=False,
)
def web_ui() -> HTMLResponse:
    """Serve the single-page News Intelligence RAG browser interface."""
    return HTMLResponse(content=_INDEX_HTML_PATH.read_text(encoding="utf-8"))


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Check PostgreSQL + pgvector and Ollama readiness",
)
def health_check() -> HealthResponse:
    """Return live database row counts, pgvector version, and Ollama server connectivity."""
    ollama_url = get_ollama_base_url()
    ollama_model = get_ollama_model()
    issues: list[str] = []

    db_connected = False
    pgvector_ver: str | None = None
    article_count = 0
    chunk_count = 0

    try:
        db_info = get_db_status()
        db_connected = True
        pgvector_ver = db_info.get("pgvector_version")
        article_count = int(db_info.get("article_count", 0))
        chunk_count = int(db_info.get("chunk_count", 0))
    except Exception as exc:
        issues.append(f"PostgreSQL error: {exc}")

    ollama_ok, ollama_err = _check_ollama_reachable(ollama_url)
    if not ollama_ok and ollama_err:
        issues.append(ollama_err)

    is_healthy = db_connected and ollama_ok
    return HealthResponse(
        status="ok" if is_healthy else "degraded",
        database_connected=db_connected,
        ollama_reachable=ollama_ok,
        ollama_model=ollama_model,
        ollama_base_url=ollama_url,
        pgvector_version=pgvector_ver,
        article_count=article_count,
        chunk_count=chunk_count,
        detail="; ".join(issues) if issues else None,
    )


@app.post(
    "/query",
    response_model=QueryResponse,
    tags=["RAG"],
    summary="Answer a natural-language news question with verifiable source citations",
)
def query_news(
    payload: QueryRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> QueryResponse:
    """Run structured filter extraction, filtered pgvector retrieval, reranking, and cited generation."""
    try:
        return pipeline.answer(
            payload.question,
            reference_date=payload.reference_date,
        )
    except (ConnectionError, httpx.HTTPError, ollama.ResponseError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"LLM backend error ({get_ollama_base_url()}): {exc}",
        ) from exc
    except psycopg.Error as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Database backend error: {exc}",
        ) from exc

