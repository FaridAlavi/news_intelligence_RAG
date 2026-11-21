"""Unit and live end-to-end integration tests for Phase 3 Step 4 RAGPipeline."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_news.generator import AnswerGenerator  # noqa: E402
from rag_news.query_parser import QueryParser  # noqa: E402
from rag_news.rag import RAGPipeline, answer_question  # noqa: E402


class _FakeSequenceClient:
    """Fake Ollama client returning queued JSON responses for deterministic unit testing."""

    def __init__(self, responses: list[dict[str, object]]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def chat(self, **kwargs: object) -> dict[str, object]:
        payload = self._responses[self.calls]
        self.calls += 1
        return {"message": {"role": "assistant", "content": json.dumps(payload)}}


def test_rag_pipeline_baseline_mode_skips_filter_parser_and_reranker() -> None:
    # In baseline mode (use_filter_extraction=False, use_reranker=False), only 1 LLM call (generation) occurs
    fake_gen_client = _FakeSequenceClient(
        [
            {
                "abstained": False,
                "answer": "The European Central Bank cut rates to 3.75% [1].",
            }
        ]
    )
    unused_parser_client = _FakeSequenceClient([])

    pipeline = RAGPipeline(
        query_parser=QueryParser(client=unused_parser_client),
        generator=AnswerGenerator(client=fake_gen_client),
    )

    trace = pipeline.query_with_trace(
        "European Central Bank interest rate cut June 2024",
        use_filter_extraction=False,
        use_reranker=False,
        final_top_k=3,
    )

    assert unused_parser_client.calls == 0
    assert fake_gen_client.calls == 1
    assert trace.response.applied_filters.start_date is None
    assert trace.response.applied_filters.end_date is None
    assert trace.response.applied_filters.category is None
    assert len(trace.retrieval.chunks) == 3
    assert all(c.rerank_score is None for c in trace.retrieval.chunks)
    assert trace.response.abstained is False
    assert len(trace.response.citations) == 1
    assert (trace.response.latency_ms or 0.0) > 0.0


def test_live_end_to_end_answer_question_temporal_and_out_of_range() -> None:
    # 1. End-to-end temporal question answered with verified citations
    resp_ok = answer_question(
        "Who won the UK general election in July 2024?",
        reference_date=date(2024, 8, 1),
    )
    assert resp_ok.abstained is False
    assert resp_ok.applied_filters.start_date == date(2024, 7, 1)
    assert resp_ok.applied_filters.end_date == date(2024, 7, 31)
    assert resp_ok.applied_filters.category == "politics"
    assert "Starmer" in resp_ok.answer or "Labour" in resp_ok.answer
    assert "[1]" in resp_ok.answer
    assert len(resp_ok.citations) >= 1
    assert all(date(2024, 7, 1) <= c.published_at <= date(2024, 7, 31) for c in resp_ok.citations)

    # 2. End-to-end question outside archive time span abstains cleanly
    resp_abstain = answer_question(
        "Who won the Australian Open men's final in January 2022?",
        reference_date=date(2024, 8, 1),
    )
    assert resp_abstain.abstained is True
    assert resp_abstain.abstention_reason == "no_matching_chunks"
    assert resp_abstain.citations == []

