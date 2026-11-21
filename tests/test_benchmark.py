"""Phase 5 Step 1 tests validating `data/eval/benchmark_questions.json` against Pydantic and PostgreSQL."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from rag_news.db import get_connection
from rag_news.schemas import BenchmarkDataset

BENCHMARK_PATH = Path(__file__).resolve().parents[1] / "data" / "eval" / "benchmark_questions.json"


def load_benchmark() -> BenchmarkDataset:
    raw = BENCHMARK_PATH.read_text(encoding="utf-8")
    return BenchmarkDataset.model_validate_json(raw)


def test_benchmark_schema_and_slice_distribution() -> None:
    dataset = load_benchmark()
    assert len(dataset.questions) == 50

    counts = Counter(q.group for q in dataset.questions)
    assert counts["time_category_bounded"] == 26
    assert counts["general_factual"] == 15
    assert counts["unanswerable"] == 9


def test_benchmark_expected_urls_exist_in_postgres_and_match_filters() -> None:
    dataset = load_benchmark()
    answerable = [q for q in dataset.questions if not q.expected_abstain]
    all_urls = sorted({url for q in answerable for url in q.expected_urls})

    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT url, published_at, category
            FROM articles
            WHERE url = ANY(%s);
            """,
            [all_urls],
        )
        by_url = {row["url"]: row for row in cur.fetchall()}

    missing = [u for u in all_urls if u not in by_url]
    assert not missing, f"Benchmark references URLs absent from PostgreSQL: {missing}"

    for item in answerable:
        f = item.expected_filters
        # Verify the primary (first) ground-truth URL strictly satisfies any expected date/category filter
        primary = by_url[item.expected_urls[0]]
        if f.start_date is not None:
            assert primary["published_at"] >= f.start_date, f"{item.id}: {primary['published_at']} < {f.start_date}"
        if f.end_date is not None:
            assert primary["published_at"] <= f.end_date, f"{item.id}: {primary['published_at']} > {f.end_date}"
        if f.category is not None:
            assert primary["category"] == f.category, f"{item.id}: {primary['category']} != {f.category}"

