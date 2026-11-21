"""Unit tests for Phase 1 Step 3 article cleaning, deduplication, and category mapping."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_news.cleaning import (  # noqa: E402
    clean_and_deduplicate_articles,
    clean_body,
    clean_title,
    is_excluded_url,
    normalize_category,
    normalize_url,
)


def test_normalize_url_canonicalizes_scheme_domain_and_slash() -> None:
    assert (
        normalize_url("http://bbc.co.uk/news/articles/cd11lnpeyv0o/?at_medium=RSS#top")
        == "https://www.bbc.co.uk/news/articles/cd11lnpeyv0o"
    )


def test_is_excluded_url_filters_media_and_hub_pages() -> None:
    assert is_excluded_url("https://www.bbc.co.uk/news/videos/c12345")
    assert is_excluded_url("https://www.bbc.co.uk/sounds/play/m001xyz")
    assert not is_excluded_url("https://www.bbc.co.uk/news/articles/cd11lnpeyv0o")


def test_clean_title_strips_bbc_branding() -> None:
    assert (
        clean_title("ECB cuts interest rates for first time in five years - BBC News")
        == "ECB cuts interest rates for first time in five years"
    )
    assert clean_title("Alcaraz wins Wimbledon final - BBC Sport") == "Alcaraz wins Wimbledon final"


def test_clean_body_removes_boilerplate_and_preserves_paragraphs() -> None:
    raw = (
        "This video can not be played To play this video you need to enable JavaScript in your browser.\n\n"
        "First real paragraph with multiple sentences.\n\n"
        "Available to UK users only.\n"
        "Second real paragraph after an inline video caption.\n\n"
        "Sign up for our morning newsletter and get BBC News in your inbox."
    )
    cleaned = clean_body(raw)
    assert cleaned == (
        "First real paragraph with multiple sentences.\n\n"
        "Second real paragraph after an inline video caption."
    )


def test_normalize_category_disambiguates_city_vs_sport_and_missing_sections() -> None:
    # Liverpool regional news -> uk
    assert (
        normalize_category(
            "Liverpool",
            "https://www.bbc.co.uk/news/uk-england-merseyside-69016539",
            "New ferry terminal opens - BBC News",
        )
        == "uk"
    )
    # Liverpool FC -> sports
    assert (
        normalize_category(
            "Liverpool",
            "https://www.bbc.co.uk/sport/football/articles/cn00k4gkpz3o",
            "Slot named new head coach - BBC Sport",
        )
        == "sports"
    )
    # Missing section with /sport/ URL -> sports
    assert (
        normalize_category(
            "",
            "https://www.bbc.co.uk/sport/tennis/articles/c999xyz",
            "French Open quarter-finals",
        )
        == "sports"
    )
    assert (
        normalize_category("US & Canada", "https://www.bbc.co.uk/news/articles/c111")
        == "world"
    )
    assert (
        normalize_category("UK Politics", "https://www.bbc.co.uk/news/articles/c222")
        == "politics"
    )


def test_clean_and_deduplicate_merges_urls_and_drops_stubs() -> None:
    body_short = " ".join(["word"] * 20)
    body_v1 = " ".join(["alpha"] * 70)
    body_v2 = " ".join(["alpha"] * 95)

    raw_rows = [
        # Stub article (< 60 words) -> dropped
        {
            "link": "http://www.bbc.co.uk/news/articles/stub1",
            "title": "Short clip - BBC News",
            "published_date": "2024-06-02",
            "section": "UK",
            "content": body_short,
        },
        # Initial scrape with missing section
        {
            "link": "http://www.bbc.co.uk/news/articles/dup1",
            "title": "Rate decision announced - BBC News",
            "published_date": "2024-06-06",
            "section": "",
            "content": body_v1,
        },
        # Re-scrape next day with HTTPS, longer updated text, and explicit section
        {
            "link": "https://www.bbc.co.uk/news/articles/dup1/",
            "title": "Rate decision announced - BBC News",
            "published_date": "2024-06-07",
            "section": "Business",
            "content": body_v2,
        },
    ]

    articles, stats = clean_and_deduplicate_articles(raw_rows, min_words=60)
    assert len(articles) == 1
    assert stats["dropped_short_body"] == 1
    assert stats["duplicates_merged"] == 1
    assert articles[0].published_at == date(2024, 6, 6)
    assert articles[0].category == "business"
    assert articles[0].word_count == 95

