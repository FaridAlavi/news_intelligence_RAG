"""Unit and live Ollama integration tests for Phase 3 Step 1 structured query filter extraction."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_news.query_parser import QueryParser, parse_query_filters  # noqa: E402
from rag_news.schemas import QueryFilters  # noqa: E402


class _FakeOllamaClient:
    """Deterministic fake client to unit-test schema validation & edge-case guards."""

    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload
        self.last_kwargs: dict[str, object] = {}

    def chat(self, **kwargs: object) -> dict[str, object]:
        self.last_kwargs = kwargs
        return {"message": {"role": "assistant", "content": json.dumps(self.payload)}}


def test_query_filters_swaps_inverted_dates_and_converts_to_applied_filters() -> None:
    qf = QueryFilters(
        semantic_query="interest rate cut",
        start_date=date(2024, 6, 30),
        end_date=date(2024, 6, 1),
        category="business",
    )
    assert qf.start_date == date(2024, 6, 1)
    assert qf.end_date == date(2024, 6, 30)

    applied = qf.to_applied_filters()
    assert applied.start_date == date(2024, 6, 1)
    assert applied.end_date == date(2024, 6, 30)
    assert applied.category == "business"


def test_query_parser_passes_schema_and_falls_back_on_blank_semantic_query() -> None:
    fake = _FakeOllamaClient(
        {
            "semantic_query": "   ",
            "start_date": "2024-05-01",
            "end_date": "2024-05-31",
            "category": "technology",
        }
    )
    parser = QueryParser(client=fake, model="granite4.1:8b")
    result = parser.parse("  AI chip news in May 2024  ", reference_date=date(2024, 8, 1))

    assert result.semantic_query == "AI chip news in May 2024"
    assert result.start_date == date(2024, 5, 1)
    assert result.end_date == date(2024, 5, 31)
    assert result.category == "technology"
    assert fake.last_kwargs["format"] == QueryFilters.model_json_schema()
    assert fake.last_kwargs["think"] is False

    with pytest.raises(ValueError, match="must not be empty"):
        parser.parse("   ")


def test_live_granite_extracts_june_2024_business_filters() -> None:
    filters = parse_query_filters(
        "What did central banks announce about interest rates in June 2024?",
        reference_date=date(2024, 8, 1),
    )
    assert filters.start_date == date(2024, 6, 1)
    assert filters.end_date == date(2024, 6, 30)
    assert filters.category == "business"
    assert "rate" in filters.semantic_query.lower() or "bank" in filters.semantic_query.lower()


def test_live_granite_extracts_july_2024_politics_filters() -> None:
    filters = parse_query_filters(
        "Who won the UK general election in July 2024?",
        reference_date=date(2024, 8, 1),
    )
    assert filters.start_date == date(2024, 7, 1)
    assert filters.end_date == date(2024, 7, 31)
    assert filters.category == "politics"


def test_live_granite_leaves_dates_null_when_no_time_window_is_given() -> None:
    filters = parse_query_filters(
        "How did England perform at Euro 2024?",
        reference_date=date(2024, 8, 1),
    )
    assert filters.start_date is None
    assert filters.end_date is None
    assert filters.category == "sports"


def test_explicit_month_year_fallback_fills_null_dates_without_affecting_year_only_events() -> None:
    fake = _FakeOllamaClient(
        {
            "semantic_query": "Jasmine Paolini Grand Slam women's singles final",
            "start_date": None,
            "end_date": None,
            "category": "sports",
        }
    )
    parser = QueryParser(client=fake, model="qwen3.5:4b")
    june_res = parser.parse(
        "Who defeated Jasmine Paolini in a Grand Slam women's singles final in June 2024, and what was the score?",
        reference_date=date(2024, 8, 1),
    )
    assert june_res.start_date == date(2024, 6, 1)
    assert june_res.end_date == date(2024, 6, 30)

    # Year-only tournament name ('Euro 2024') without a month stays null
    euro_res = parser.parse("How did England perform at Euro 2024?", reference_date=date(2024, 8, 1))
    assert euro_res.start_date is None
    assert euro_res.end_date is None


def test_query_filters_clamps_non_leap_year_and_invalid_month_end_days() -> None:
    fake = _FakeOllamaClient(
        {
            "semantic_query": "Super Bowl LIX NFL winner",
            "start_date": "2025-02-01",
            "end_date": "2025-02-29",
            "category": "sports",
        }
    )
    parser = QueryParser(client=fake, model="qwen3.5:4b")
    res = parser.parse("Which NFL team won Super Bowl LIX in February 2025?")
    assert res.start_date == date(2025, 2, 1)
    assert res.end_date == date(2025, 2, 28)
    assert res.category == "sports"

    qf_june = QueryFilters.model_validate(
        {
            "semantic_query": "test",
            "start_date": "2024-06-31",
            "end_date": "invalid-date",
        }
    )
    assert qf_june.start_date == date(2024, 6, 30)
    assert qf_june.end_date is None


