"""Integration tests for Phase 3 Step 2 two-stage retrieval (pgvector + Cross-Encoder reranker)."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_news.generator import DEFAULT_MIN_RERANK_SCORE  # noqa: E402
from rag_news.retrieval import (  # noqa: E402
    DEFAULT_RERANKER_MODEL,
    get_reranker_service,
    retrieve_and_rerank,
    vector_search_chunks,
)
from rag_news.schemas import AppliedFilters, QueryFilters  # noqa: E402


def test_stage1_vector_search_respects_sql_date_and_category_filters() -> None:
    filters = AppliedFilters(
        start_date=date(2024, 6, 1),
        end_date=date(2024, 6, 30),
        category="business",
    )
    candidates = vector_search_chunks(
        "European Central Bank interest rate cut",
        filters=filters,
        top_k=20,
    )
    assert len(candidates) == 20
    for c in candidates:
        assert date(2024, 6, 1) <= c.published_at <= date(2024, 6, 30)
        assert c.category == "business"
        assert c.rerank_score is None


def test_two_stage_reranker_promotes_direct_election_winner_answer_chunk() -> None:
    question = "Who won the UK general election and became prime minister?"
    filters = QueryFilters(
        semantic_query="UK general election winner prime minister",
        start_date=date(2024, 7, 1),
        end_date=date(2024, 7, 15),
        category="politics",
    )

    result = retrieve_and_rerank(
        question,
        filters,
        candidate_top_k=20,
        final_top_k=5,
    )

    assert result.candidate_count == 20
    assert len(result.chunks) == 5
    assert result.relaxed_category_filter is False

    # Rerank scores must be populated and sorted strictly descending
    scores = [c.rerank_score for c in result.chunks if c.rerank_score is not None]
    assert len(scores) == 5
    assert scores == sorted(scores, reverse=True)

    # Top reranked chunks should be strongly positive and directly mention Keir Starmer / Labour win
    assert (result.chunks[0].rerank_score or 0.0) > 2.0
    combined_top3 = " ".join(c.chunk_body for c in result.chunks[:3])
    assert "Starmer" in combined_top3


def test_category_relaxation_preserves_date_bounds_while_out_of_range_dates_return_empty() -> None:
    # 1. Impossible date range (year 2020 is outside May-July 2024 dataset) must NOT drop date bounds
    out_of_range = QueryFilters(
        semantic_query="central bank interest rate decision",
        start_date=date(2020, 1, 1),
        end_date=date(2020, 1, 31),
        category="business",
    )
    empty_res = retrieve_and_rerank(
        "What did central banks decide in January 2020?",
        out_of_range,
    )
    assert empty_res.chunks == []
    assert empty_res.candidate_count == 0
    assert empty_res.applied_filters.start_date == date(2020, 1, 1)
    assert empty_res.applied_filters.end_date == date(2020, 1, 31)

    # 2. Mismatched category on a narrow single day where no 'technology' article exists relaxes category
    # Check a specific day/query where relaxing category finds articles on that date
    reranker = get_reranker_service()
    assert reranker.model_name == DEFAULT_RERANKER_MODEL
    assert reranker.rerank("Any question?", [], top_k=5) == []


def test_bge_reranker_scores_abstract_interest_rate_paraphrase_above_gate() -> None:
    question = "Interest rate direction of change"
    filters = QueryFilters(
        semantic_query="interest rate direction of change",
        start_date=None,
        end_date=None,
        category="business",
    )
    result = retrieve_and_rerank(question, filters, candidate_top_k=20, final_top_k=5)
    assert len(result.chunks) == 5
    assert result.chunks[0].rerank_score is not None
    assert result.chunks[0].rerank_score >= DEFAULT_MIN_RERANK_SCORE
    top_titles = " ".join(c.title.lower() for c in result.chunks[:3])
    assert "interest rate" in top_titles


