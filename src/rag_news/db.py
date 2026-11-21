"""PostgreSQL + pgvector connection management and idempotent schema initialization."""

from __future__ import annotations

import os
from typing import Any, LiteralString
from urllib.parse import quote_plus

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

load_dotenv()

EMBEDDING_DIM = 384

SCHEMA_SQL: LiteralString = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS articles (
    id BIGSERIAL PRIMARY KEY,
    url TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    published_at DATE NOT NULL,
    category TEXT NOT NULL,
    raw_section TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL,
    word_count INTEGER NOT NULL CHECK (word_count > 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_articles_published_at
    ON articles (published_at);

CREATE INDEX IF NOT EXISTS idx_articles_category_published_at
    ON articles (category, published_at);

CREATE TABLE IF NOT EXISTS chunks (
    id BIGSERIAL PRIMARY KEY,
    article_id BIGINT NOT NULL REFERENCES articles(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    chunk_body TEXT NOT NULL,
    text TEXT NOT NULL,
    token_count INTEGER NOT NULL CHECK (token_count > 0),
    embedding vector(384) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_chunks_article_chunk_index UNIQUE (article_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_article_id
    ON chunks (article_id);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
"""


def get_database_url(database_url: str | None = None) -> str:
    """Resolve the PostgreSQL connection URL from explicit arg, DATABASE_URL, or POSTGRES_* env vars."""
    if database_url:
        return database_url

    env_url = os.getenv("DATABASE_URL")
    if env_url:
        return env_url

    user = quote_plus(os.getenv("POSTGRES_USER", "rag_user"))
    password = quote_plus(os.getenv("POSTGRES_PASSWORD", "rag_password"))
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    dbname = quote_plus(os.getenv("POSTGRES_DB", "rag_news"))
    return f"postgresql://{user}:{password}@{host}:{port}/{dbname}"


def get_connection(
    database_url: str | None = None,
    *,
    register_pgvector: bool = True,
) -> psycopg.Connection[dict[str, Any]]:
    """Open a psycopg v3 connection returning dict rows, optionally registering pgvector adapters."""
    dsn = get_database_url(database_url)
    conn = psycopg.connect(dsn, row_factory=dict_row)
    if register_pgvector:
        register_vector(conn)
        # Enable pgvector >= 0.8 iterative HNSW scans so selective WHERE filters never under-fetch
        with conn.cursor() as cur:
            cur.execute("SET hnsw.iterative_scan = 'relaxed_order';")
        conn.commit()
    return conn


def init_db(database_url: str | None = None) -> None:
    """Idempotently enable pgvector and create the `articles` and `chunks` tables and indexes."""
    # Connect without register_vector first so brand-new databases succeed before `CREATE EXTENSION vector`
    with get_connection(database_url, register_pgvector=False) as conn:
        with conn.cursor() as cur:
            cur.execute(SCHEMA_SQL)
        conn.commit()


def get_db_status(database_url: str | None = None) -> dict[str, Any]:
    """Inspect active PostgreSQL/pgvector versions, created tables/indexes, and current row counts."""
    with get_connection(database_url, register_pgvector=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    current_database() AS database_name,
                    version() AS postgres_version,
                    (SELECT extversion FROM pg_extension WHERE extname = 'vector') AS pgvector_version;
                """
            )
            meta = cur.fetchone() or {}

            cur.execute(
                """
                SELECT tablename
                FROM pg_tables
                WHERE schemaname = 'public'
                ORDER BY tablename;
                """
            )
            tables = [row["tablename"] for row in cur.fetchall()]

            cur.execute(
                """
                SELECT tablename, indexname, indexdef
                FROM pg_indexes
                WHERE schemaname = 'public'
                ORDER BY tablename, indexname;
                """
            )
            indexes = cur.fetchall()

            article_count = 0
            chunk_count = 0
            if "articles" in tables:
                cur.execute("SELECT COUNT(*) AS n FROM articles;")
                article_count = int((cur.fetchone() or {})["n"])
            if "chunks" in tables:
                cur.execute("SELECT COUNT(*) AS n FROM chunks;")
                chunk_count = int((cur.fetchone() or {})["n"])

    return {
        "database_name": meta.get("database_name"),
        "postgres_version": meta.get("postgres_version"),
        "pgvector_version": meta.get("pgvector_version"),
        "embedding_dim": EMBEDDING_DIM,
        "tables": tables,
        "indexes": indexes,
        "article_count": article_count,
        "chunk_count": chunk_count,
    }

