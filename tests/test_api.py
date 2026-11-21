"""Unit and live integration tests for Phase 4 Step 1 FastAPI endpoints (`GET /health`, `POST /query`)."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_news.api import app, get_pipeline  # noqa: E402


class _FailingPipeline:
    """Stub pipeline simulating an unreachable Ollama daemon."""

    def answer(self, question: str, *, reference_date: date | None = None) -> object:
        raise ConnectionError("Simulated Ollama connection refusal")


def test_web_ui_root_serves_html_page() -> None:
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert "News Intelligence RAG" in resp.text
        assert 'fetch("/query"' in resp.text


def test_health_endpoint_reports_db_counts_and_ollama_status() -> None:
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["database_connected"] is True
        assert body["ollama_reachable"] is True
        assert body["pgvector_version"] is not None
        assert body["article_count"] >= 4277
        assert body["chunk_count"] >= 10870


def test_query_endpoint_rejects_blank_or_missing_question_with_422() -> None:
    with TestClient(app) as client:
        resp_blank = client.post("/query", json={"question": "   "})
        assert resp_blank.status_code == 422

        resp_missing = client.post("/query", json={})
        assert resp_missing.status_code == 422


def test_query_endpoint_returns_503_when_llm_unavailable() -> None:
    app.dependency_overrides[get_pipeline] = lambda: _FailingPipeline()  # type: ignore[return-value]
    try:
        with TestClient(app) as client:
            resp = client.post("/query", json={"question": "What happened in June 2024?"})
            assert resp.status_code == 503
            assert "LLM backend error" in resp.json()["detail"]
    finally:
        app.dependency_overrides.clear()


def test_live_query_endpoint_end_to_end() -> None:
    with TestClient(app) as client:
        resp = client.post(
            "/query",
            json={
                "question": "What did central banks announce about interest rates in June 2024?",
                "reference_date": "2024-08-01",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["abstained"] is False
        assert "3.75%" in data["answer"]
        assert "[1]" in data["answer"]
        assert data["applied_filters"]["start_date"] == "2024-06-01"
        assert data["applied_filters"]["end_date"] == "2024-06-30"
        assert data["applied_filters"]["category"] == "business"
        assert len(data["citations"]) >= 1
        assert data["citations"][0]["id"] == 1
        assert data["citations"][0]["url"].startswith("https://www.bbc.")
        assert data["latency_ms"] > 0.0

