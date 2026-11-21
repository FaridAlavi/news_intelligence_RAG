"""Unit tests for Phase 1 Step 4 overlapping context-prefixed chunking."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_news.chunking import (  # noqa: E402
    chunk_article,
    format_chunk_header,
    regex_token_counter,
)
from rag_news.schemas import CleanArticle  # noqa: E402


def _make_article(body: str) -> CleanArticle:
    return CleanArticle(
        url="https://www.bbc.co.uk/news/articles/test123",
        title="Central bank cuts benchmark interest rate",
        published_at=date(2024, 6, 6),
        category="business",
        raw_section="Business",
        description="Summary text.",
        body=body,
        word_count=len(body.split()),
    )


def test_short_article_produces_single_header_prefixed_chunk() -> None:
    article = _make_article("First paragraph about inflation.\n\nSecond paragraph about rates.")
    chunks = chunk_article(
        article,
        max_chunk_tokens=150,
        overlap_tokens=25,
        count_tokens=regex_token_counter,
    )
    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].text.startswith(format_chunk_header(article) + "\n\n")
    assert "\n\n" in chunks[0].chunk_body
    assert chunks[0].token_count <= 150


def test_multi_chunk_article_respects_budget_and_carries_sentence_overlap() -> None:
    import re

    paragraphs = [
        f"Sentence {i}A reports economic indicators in region {i}. "
        f"Sentence {i}B explains how policymakers reacted in month {i}."
        for i in range(1, 10)
    ]
    article = _make_article("\n\n".join(paragraphs))

    chunks = chunk_article(
        article,
        max_chunk_tokens=95,
        overlap_tokens=25,
        count_tokens=regex_token_counter,
    )

    assert len(chunks) >= 3
    expected_header = format_chunk_header(article)

    for idx, ch in enumerate(chunks):
        assert ch.chunk_index == idx
        assert ch.token_count <= 95
        assert ch.text.startswith(expected_header + "\n\n")

    # Verify consecutive chunks overlap on at least one complete trailing sentence
    for prev_ch, next_ch in zip(chunks, chunks[1:]):
        prev_tail_sentence = re.split(r"(?<=[.!?])\s+", prev_ch.chunk_body.strip())[-1]
        assert prev_tail_sentence in next_ch.chunk_body


def test_oversized_run_on_sentence_falls_back_to_word_splitting_within_budget() -> None:
    run_on = " ".join(f"word{i}" for i in range(120))
    article = _make_article(run_on)

    chunks = chunk_article(
        article,
        max_chunk_tokens=80,
        overlap_tokens=15,
        count_tokens=regex_token_counter,
    )
    assert len(chunks) >= 2
    assert all(c.token_count <= 80 for c in chunks)


def test_invalid_overlap_raises_value_error() -> None:
    article = _make_article("Valid short article text.")
    with pytest.raises(ValueError):
        chunk_article(
            article,
            max_chunk_tokens=100,
            overlap_tokens=100,
            count_tokens=regex_token_counter,
        )


