"""Integration tests for idempotent article + chunk embedding ingestion."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_news.db import get_connection, init_db  # noqa: E402
from rag_news.ingestion import ingest_clean_articles  # noqa: E402
from rag_news.schemas import CleanArticle  # noqa: E402

TEST_URL = "https://www.bbc.com/news/articles/pytest-phase2-step4-idempotent-test"


def _cleanup_test_article() -> None:
    with get_connection(register_pgvector=False) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM articles WHERE url = %s;", (TEST_URL,))
        conn.commit()


def test_ingest_clean_articles_is_idempotent_and_cleans_stale_tail_chunks() -> None:
    init_db()
    _cleanup_test_article()

    long_body = "\n\n".join(
        f"Paragraph {i} reports that central bank officials reviewed inflation forecasts in Frankfurt. "
        f"Economists noted wage growth moderated across eurozone member states during quarter {i}."
        for i in range(1, 7)
    )
    article_v1 = CleanArticle(
        url=TEST_URL,
        title="Synthetic Central Bank Policy Test",
        published_at=date(2024, 6, 10),
        category="business",
        body=long_body,
        word_count=len(long_body.split()),
    )

    try:
        # 1. Initial insert with small max_chunk_tokens to force multiple chunks
        stats_1 = ingest_clean_articles([article_v1], max_chunk_tokens=95, overlap_tokens=20)
        assert stats_1.articles_upserted == 1
        assert stats_1.chunks_total >= 2
        assert stats_1.chunks_embedded_and_upserted == stats_1.chunks_total
        assert stats_1.chunks_skipped_unchanged == 0

        # 2. Re-running identical ingestion skips re-embedding and creates zero duplicate rows
        stats_2 = ingest_clean_articles([article_v1], max_chunk_tokens=95, overlap_tokens=20)
        assert stats_2.articles_upserted == 1
        assert stats_2.chunks_embedded_and_upserted == 0
        assert stats_2.chunks_skipped_unchanged == stats_1.chunks_total
        assert stats_2.stale_chunks_deleted == 0

        # 3. Updating the same URL with a shorter 1-chunk body updates chunk 0 and deletes stale tail chunks
        short_body = "Central bank policymakers held benchmark deposit rates steady at their meeting."
        article_v2 = CleanArticle(
            url=TEST_URL,
            title="Synthetic Central Bank Policy Test Updated",
            published_at=date(2024, 6, 10),
            category="business",
            body=short_body,
            word_count=len(short_body.split()),
        )
        stats_3 = ingest_clean_articles([article_v2], max_chunk_tokens=95, overlap_tokens=20)
        assert stats_3.chunks_total == 1
        assert stats_3.chunks_embedded_and_upserted == 1
        assert stats_3.stale_chunks_deleted == stats_1.chunks_total - 1

        with get_connection(register_pgvector=False) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT COUNT(*) AS n
                    FROM chunks c
                    JOIN articles a ON a.id = c.article_id
                    WHERE a.url = %s;
                    """,
                    (TEST_URL,),
                )
                assert int((cur.fetchone() or {})["n"]) == 1
    finally:
        _cleanup_test_article()

