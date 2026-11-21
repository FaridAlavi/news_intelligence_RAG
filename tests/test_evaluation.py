"""Unit tests for Phase 5 Step 2 evaluation metrics, LLM judge handling, and Markdown reporting."""

from __future__ import annotations

from datetime import date
import json

import httpx2
import openai
import pytest

from rag_news.evaluation import (
    AnswerJudge,
    EvaluationReport,
    QuestionEvalResult,
    compute_fact_recall,
    compute_retrieval_metrics,
    format_markdown_report,
    summarize_results,
)
from rag_news.llm import get_judge_model
from rag_news.schemas import AppliedFilters, BenchmarkQuestion, RetrievedChunk


def _make_chunk(url: str, *, chunk_id: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        article_id=chunk_id,
        url=url,
        title="Sample Headline",
        published_at=date(2024, 6, 6),
        category="business",
        chunk_index=0,
        chunk_body="The European Central Bank cut its main interest rate from 4% to 3.75%.",
        text="Title | Published: 2024-06-06 | Category: business\n\nThe European Central Bank cut its main interest rate from 4% to 3.75%.",
        cosine_similarity=0.81,
        rerank_score=5.2,
    )


class _FakeJudgeClient:
    def __init__(self, faithfulness: float = 1.0, answer_relevance: float = 0.5) -> None:
        self.faithfulness = faithfulness
        self.answer_relevance = answer_relevance
        self.calls = 0

    def chat(self, **kwargs: object) -> dict[str, object]:
        self.calls += 1
        messages = kwargs.get("messages", [])
        sys_text = messages[0]["content"] if isinstance(messages, list) and messages else ""
        score = self.faithfulness if "groundedness" in str(sys_text) else self.answer_relevance
        return {
            "message": {
                "content": json.dumps(
                    {
                        "reasoning": "Verified against rubric.",
                        "score": score,
                    }
                )
            }
        }


def test_compute_retrieval_metrics_hit_and_mrr() -> None:
    chunks = [
        _make_chunk("https://bbc.co.uk/a", chunk_id=1),
        _make_chunk("https://bbc.co.uk/b", chunk_id=2),
        _make_chunk("https://bbc.co.uk/target", chunk_id=3),
    ]
    hit, rr = compute_retrieval_metrics(chunks, ["https://bbc.co.uk/target"])
    assert hit is True
    assert rr == 0.3333

    miss_hit, miss_rr = compute_retrieval_metrics(chunks, ["https://bbc.co.uk/missing"])
    assert miss_hit is False
    assert miss_rr == 0.0


def test_compute_fact_recall_normalizes_punctuation_and_number_words() -> None:
    # '6-2, 6-1' matches '6-2 6-1'; '4 seats' matches 'four'; 'Phase 3' matches 'phase-three'
    assert (
        compute_fact_recall(
            "Iga Swiatek won 6-2, 6-1 at Roland Garros.",
            ["Iga Swiatek", "6-2 6-1"],
        )
        == 1.0
    )
    assert (
        compute_fact_recall(
            "The Green Party won 4 seats including Bristol Central.",
            ["four", "Bristol Central"],
        )
        == 1.0
    )
    assert (
        compute_fact_recall(
            "Moderna's combined flu and Covid shot passed Phase 3 checks.",
            ["flu and Covid", "phase-three"],
        )
        == 1.0
    )
    assert compute_fact_recall("Insufficient evidence.", ["5.25%"], abstained=True) == 0.0


def test_answer_judge_handles_abstentions_and_unanswerable_hallucinations() -> None:
    fake_client = _FakeJudgeClient(faithfulness=1.0, answer_relevance=1.0)
    judge = AnswerJudge(client=fake_client, model="qwen3.5:4b")

    unanswerable_q = BenchmarkQuestion(
        id="un_test",
        group="unanswerable",
        question="Who won Super Bowl LIX in February 2025?",
        expected_abstain=True,
        reference_answer="Out of archive range.",
        expected_urls=[],
    )
    # 1. Correct abstention -> (1.0, 1.0) without invoking the LLM
    ok_scores = judge.score(unanswerable_q, answer="Insufficient evidence...", abstained=True, chunks=[])
    assert ok_scores.faithfulness == 1.0
    assert ok_scores.answer_relevance == 1.0
    assert fake_client.calls == 0

    # 2. Failed to abstain on unanswerable question -> relevance forced to 0.0
    bad_scores = judge.score(
        unanswerable_q,
        answer="Some unrelated football answer [1].",
        abstained=False,
        chunks=[_make_chunk("https://bbc.co.uk/unrelated")],
    )
    assert bad_scores.faithfulness == 1.0
    assert bad_scores.answer_relevance == 0.0
    assert fake_client.calls == 1

    # 3. False abstention on answerable question -> faithfulness=1.0, relevance=0.0
    answerable_q = BenchmarkQuestion(
        id="tc_test",
        group="time_category_bounded",
        question="What did the ECB decide in June 2024?",
        expected_abstain=False,
        reference_answer="Cut rate to 3.75%.",
        expected_urls=["https://bbc.co.uk/ecb"],
    )
    false_abs = judge.score(answerable_q, answer="Insufficient evidence...", abstained=True, chunks=[])
    assert false_abs.faithfulness == 1.0
    assert false_abs.answer_relevance == 0.0
    assert fake_client.calls == 1


def test_summarize_results_and_markdown_rendering() -> None:
    base_items = [
        QuestionEvalResult(
            question_id="tc_01",
            group="time_category_bounded",
            question="ECB June 2024 decision?",
            expected_abstain=False,
            mode="baseline_vector",
            abstained=False,
            abstention_correct=True,
            applied_filters=AppliedFilters(),
            retrieved_urls=["https://bbc.co.uk/wrong"],
            cited_urls=["https://bbc.co.uk/wrong"],
            hit_at_5=False,
            reciprocal_rank_at_5=0.0,
            citation_hit=False,
            fact_recall=0.0,
            faithfulness=1.0,
            answer_relevance=0.0,
            judge_reasoning="Wrong month retrieved.",
            answer="Rates stayed at 5.25% [1].",
            latency_ms=4200.0,
        ),
        QuestionEvalResult(
            question_id="un_01",
            group="unanswerable",
            question="Who won in Nov 2024?",
            expected_abstain=True,
            mode="baseline_vector",
            abstained=False,
            abstention_correct=False,
            applied_filters=AppliedFilters(),
            retrieved_urls=["https://bbc.co.uk/july"],
            cited_urls=["https://bbc.co.uk/july"],
            faithfulness=1.0,
            answer_relevance=0.0,
            judge_reasoning="Failed to abstain.",
            answer="Campaign update [1].",
            latency_ms=4500.0,
        ),
    ]
    full_items = [
        QuestionEvalResult(
            question_id="tc_01",
            group="time_category_bounded",
            question="ECB June 2024 decision?",
            expected_abstain=False,
            mode="filtered_reranked",
            abstained=False,
            abstention_correct=True,
            applied_filters=AppliedFilters(
                start_date=date(2024, 6, 1),
                end_date=date(2024, 6, 30),
                category="business",
            ),
            retrieved_urls=["https://bbc.co.uk/ecb"],
            cited_urls=["https://bbc.co.uk/ecb"],
            hit_at_5=True,
            reciprocal_rank_at_5=1.0,
            citation_hit=True,
            fact_recall=1.0,
            faithfulness=1.0,
            answer_relevance=1.0,
            judge_reasoning="Exact match.",
            answer="ECB cut rate to 3.75% [1].",
            latency_ms=7100.0,
        ),
        QuestionEvalResult(
            question_id="un_01",
            group="unanswerable",
            question="Who won in Nov 2024?",
            expected_abstain=True,
            mode="filtered_reranked",
            abstained=True,
            abstention_reason="no_matching_chunks",
            abstention_correct=True,
            applied_filters=AppliedFilters(
                start_date=date(2024, 11, 1),
                end_date=date(2024, 11, 30),
                category="world",
            ),
            retrieved_urls=[],
            cited_urls=[],
            faithfulness=1.0,
            answer_relevance=1.0,
            judge_reasoning="Correctly abstained.",
            answer="Insufficient evidence in the indexed news articles to answer this question.",
            latency_ms=1900.0,
        ),
    ]

    b_sum = summarize_results(base_items, "baseline_vector")
    f_sum = summarize_results(full_items, "filtered_reranked")
    assert b_sum.hit_rate_at_5 == 0.0
    assert f_sum.hit_rate_at_5 == 1.0
    assert f_sum.unanswerable_abstention_rate == 1.0

    report = EvaluationReport(
        benchmark_name="Unit Test Benchmark",
        corpus_window="2024-05-01 to 2024-07-31",
        ollama_model="qwen3.5:4b",
        generated_at_utc="2026-11-14T22:00:00Z",
        question_count=2,
        summaries={"baseline_vector": b_sum, "filtered_reranked": f_sum},
        results={"baseline_vector": base_items, "filtered_reranked": full_items},
    )
    md = format_markdown_report(report)
    assert "Overall A/B Comparison" in md
    assert "Breakdown by Question Slice" in md
    assert "100.0%" in md
    assert "Notable Side-by-Side Wins" not in md

    cloud_report = report.model_copy(
        update={"judge_provider": "openai", "judge_model": "gpt-6.1-terra"}
    )
    cloud_md = format_markdown_report(cloud_report)
    assert "**LLM Judge:** `gpt-6.1-terra` (via OpenAI API)" in cloud_md
    assert "**Local LLM (Parser & Generator):** `qwen3.5:4b`" in cloud_md


def test_openai_answer_judge_scores_with_gpt_6_1_terra_and_renders_report() -> None:
    captured_requests: list[dict[str, object]] = []

    def mock_handler(request: httpx2.Request) -> httpx2.Response:
        payload = json.loads(request.content.decode("utf-8"))
        captured_requests.append(payload)
        instructions = str(payload.get("instructions") or "")
        score = 1.0 if "groundedness" in instructions else 0.5
        return httpx2.Response(
            200,
            json={
                "id": f"resp_{len(captured_requests)}",
                "object": "response",
                "created_at": 1700000000,
                "status": "completed",
                "model": str(payload.get("model")),
                "output": [
                    {
                        "id": f"msg_{len(captured_requests)}",
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps(
                                    {
                                        "reasoning": "Scored by OpenAI cloud judge.",
                                        "score": score,
                                    }
                                ),
                                "annotations": [],
                            }
                        ],
                    }
                ],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            },
        )

    openai_client = openai.OpenAI(
        api_key="sk-test-key",
        http_client=httpx2.Client(transport=httpx2.MockTransport(mock_handler)),
    )
    # Friendly model string 'GPT-6.1 Terra' normalizes automatically to 'gpt-6.1-terra'
    judge = AnswerJudge(client=openai_client, model="GPT-6.1 Terra", provider="openai")
    assert judge.provider == "openai"
    assert judge.model == "gpt-6.1-terra"
    assert get_judge_model("GPT-6.1 Terra", provider="openai") == "gpt-6.1-terra"

    question = BenchmarkQuestion(
        id="tc_01",
        group="time_category_bounded",
        question="What did the ECB decide on interest rates in June 2024?",
        expected_abstain=False,
        reference_answer="Cut its main rate from 4% to 3.75%.",
        expected_urls=["https://bbc.co.uk/ecb"],
    )
    verdict = judge.score(
        question,
        answer="The ECB cut its main interest rate to 3.75% [1].",
        abstained=False,
        chunks=[_make_chunk("https://bbc.co.uk/ecb")],
    )
    assert verdict.faithfulness == 1.0
    assert verdict.answer_relevance == 0.5
    assert "Scored by OpenAI cloud judge." in verdict.reasoning
    assert len(captured_requests) == 2
    assert all(req["model"] == "gpt-6.1-terra" for req in captured_requests)


def test_openai_judge_raises_clear_error_when_api_key_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        AnswerJudge(provider="openai", model="gpt-6.1-terra")



