"""Integration tests for PostgreSQL + pgvector schema, constraints, and HNSW cosine queries."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import psycopg
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_news.db import EMBEDDING_DIM, get_connection, get_db_status, init_db  # noqa: E402


def test_init_db_is_idempotent_and_creates_expected_indexes() -> None:
    # Calling init_db() multiple times must succeed cleanly without errors
    init_db()
    init_db()

    status = get_db_status()
    assert status["pgvector_version"] is not None
    assert "articles" in status["tables"]
    assert "chunks" in status["tables"]

    index_names = {idx["indexname"] for idx in status["indexes"]}
    assert "idx_articles_published_at" in index_names
    assert "idx_articles_category_published_at" in index_names
    assert "idx_chunks_article_id" in index_names
    assert "idx_chunks_embedding_hnsw" in index_names


def test_vector_insert_cosine_query_and_cascade_delete_rollback() -> None:
    init_db()

    vec_target = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    vec_target[0] = 1.0

    vec_orthogonal = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    vec_orthogonal[1] = 1.0

    # Run inside an explicit rolled-back transaction so real database tables remain untouched
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO articles (url, title, published_at, category, body, word_count)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING id;
                """,
                (
                    "https://www.bbc.com/news/articles/test-step2-db-check",
                    "Test Rate Cut Headline",
                    date(2024, 6, 6),
                    "business",
                    "Sample cleaned body text for database schema verification.",
                    8,
                ),
            )
            article_id = cur.fetchone()["id"]

            cur.execute(
                """
                INSERT INTO chunks (article_id, chunk_index, chunk_body, text, token_count, embedding)
                VALUES
                    (%s, 0, %s, %s, 18, %s),
                    (%s, 1, %s, %s, 19, %s);
                """,
                (
                    article_id,
                    "Closest chunk body",
                    "Title: Test | Published: 2024-06-06 | Category: business\n\nClosest chunk body",
                    vec_target,
                    article_id,
                    "Orthogonal chunk body",
                    "Title: Test | Published: 2024-06-06 | Category: business\n\nOrthogonal chunk body",
                    vec_orthogonal,
                ),
            )

            # Verify cosine distance ordering (`<=>`) restricted to this test article
            cur.execute(
                """
                SELECT chunk_index, (embedding <=> %s) AS cosine_distance
                FROM chunks
                WHERE article_id = %s
                ORDER BY embedding <=> %s
                LIMIT 2;
                """,
                (vec_target, article_id, vec_target),
            )
            rows = cur.fetchall()
            assert len(rows) == 2
            assert rows[0]["chunk_index"] == 0
            assert rows[0]["cosine_distance"] == pytest.approx(0.0, abs=1e-6)
            assert rows[1]["chunk_index"] == 1
            assert rows[1]["cosine_distance"] == pytest.approx(1.0, abs=1e-6)

            # Verify ON DELETE CASCADE removes child chunks automatically
            cur.execute("DELETE FROM articles WHERE id = %s;", (article_id,))
            cur.execute("SELECT COUNT(*) AS n FROM chunks WHERE article_id = %s;", (article_id,))
            assert cur.fetchone()["n"] == 0
    finally:
        conn.rollback()
        conn.close()


def test_unique_url_constraint_enforced() -> None:
    init_db()
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO articles (url, title, published_at, category, body, word_count)
                VALUES (%s, %s, %s, %s, %s, %s);
                """,
                (
                    "https://www.bbc.com/news/articles/test-duplicate-url",
                    "First Insert",
                    date(2024, 6, 1),
                    "uk",
                    "Body text.",
                    2,
                ),
            )
            with pytest.raises(psycopg.errors.UniqueViolation):
                cur.execute(
                    """
                    INSERT INTO articles (url, title, published_at, category, body, word_count)
                    VALUES (%s, %s, %s, %s, %s, %s);
                    """,
                    (
                        "https://www.bbc.com/news/articles/test-duplicate-url",
                        "Duplicate Insert",
                        date(2024, 6, 2),
                        "uk",
                        "Body text.",
                        2,
                    ),
                )
    finally:
        conn.rollback()
        conn.close()

