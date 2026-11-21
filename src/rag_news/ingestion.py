"""Idempotent PostgreSQL + pgvector ingestion for cleaned articles and overlapping chunks."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from rag_news.chunking import (
    DEFAULT_MAX_CHUNK_TOKENS,
    DEFAULT_OVERLAP_TOKENS,
    chunk_articles,
)
from rag_news.db import get_connection, init_db
from rag_news.embeddings import (
    DEFAULT_BATCH_SIZE,
    EmbeddingService,
    get_embedding_service,
)
from rag_news.schemas import ArticleChunk, CleanArticle

DB_WRITE_BATCH_SIZE = 500

_UPSERT_ARTICLE_SQL = """
INSERT INTO articles (
    url, title, published_at, category, raw_section, description, body, word_count
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (url) DO UPDATE SET
    title        = EXCLUDED.title,
    published_at = EXCLUDED.published_at,
    category     = EXCLUDED.category,
    raw_section  = EXCLUDED.raw_section,
    description  = EXCLUDED.description,
    body         = EXCLUDED.body,
    word_count   = EXCLUDED.word_count,
    updated_at   = NOW()
RETURNING id, url;
"""

_DELETE_STALE_TAIL_CHUNKS_SQL = """
DELETE FROM chunks
WHERE article_id = %s AND chunk_index >= %s;
"""

_UPSERT_CHUNK_SQL = """
INSERT INTO chunks (
    article_id, chunk_index, chunk_body, text, token_count, embedding
)
VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT (article_id, chunk_index) DO UPDATE SET
    chunk_body  = EXCLUDED.chunk_body,
    text        = EXCLUDED.text,
    token_count = EXCLUDED.token_count,
    embedding   = EXCLUDED.embedding;
"""


@dataclass(frozen=True)
class IngestionStats:
    """Summary metrics returned from an idempotent ingestion run."""

    articles_upserted: int
    chunks_total: int
    chunks_embedded_and_upserted: int
    chunks_skipped_unchanged: int
    stale_chunks_deleted: int
    elapsed_seconds: float


def upsert_articles_and_chunks(
    articles: Sequence[CleanArticle],
    chunks: Sequence[ArticleChunk],
    *,
    embedder: EmbeddingService | None = None,
    database_url: str | None = None,
    embed_batch_size: int = DEFAULT_BATCH_SIZE,
    db_batch_size: int = DB_WRITE_BATCH_SIZE,
    skip_unchanged: bool = True,
    show_progress_bar: bool = False,
) -> IngestionStats:
    """Idempotently upsert CleanArticles and ArticleChunks (with embeddings) into PostgreSQL."""
    t0 = time.perf_counter()
    init_db(database_url)

    if not articles:
        return IngestionStats(
            articles_upserted=0,
            chunks_total=0,
            chunks_embedded_and_upserted=0,
            chunks_skipped_unchanged=0,
            stale_chunks_deleted=0,
            elapsed_seconds=round(time.perf_counter() - t0, 3),
        )

    article_urls = {a.url for a in articles}
    orphan_urls = {c.article_url for c in chunks if c.article_url not in article_urls}
    if orphan_urls:
        sample = sorted(orphan_urls)[:3]
        raise ValueError(f"Found chunks whose article_url is missing from `articles`: {sample}")

    with get_connection(database_url, register_pgvector=True) as conn:
        with conn.cursor() as cur:
            # 1. Upsert parent articles and collect their database primary keys
            url_to_id: dict[str, int] = {}
            for start in range(0, len(articles), db_batch_size):
                batch_articles = articles[start : start + db_batch_size]
                article_params = [
                    (
                        a.url,
                        a.title,
                        a.published_at,
                        a.category,
                        a.raw_section,
                        a.description,
                        a.body,
                        a.word_count,
                    )
                    for a in batch_articles
                ]
                cur.executemany(_UPSERT_ARTICLE_SQL, article_params, returning=True)
                while True:
                    row = cur.fetchone()
                    if row is not None:
                        url_to_id[str(row["url"])] = int(row["id"])
                    if not cur.nextset():
                        break

            # 2. Remove stale tail chunks if an updated article shrank into fewer chunks
            chunk_counts_by_url = Counter(c.article_url for c in chunks)
            stale_deleted = 0
            tail_cleanup_params = [
                (article_id, chunk_counts_by_url.get(url, 0))
                for url, article_id in url_to_id.items()
            ]
            for article_id, new_chunk_count in tail_cleanup_params:
                cur.execute(_DELETE_STALE_TAIL_CHUNKS_SQL, (article_id, new_chunk_count))
                stale_deleted += max(0, cur.rowcount)

            # 3. Optionally skip re-embedding chunks whose exact text is already stored
            existing_text_by_key: dict[tuple[int, int], str] = {}
            if skip_unchanged and chunks:
                affected_ids = list(url_to_id.values())
                cur.execute(
                    """
                    SELECT article_id, chunk_index, text
                    FROM chunks
                    WHERE article_id = ANY(%s);
                    """,
                    (affected_ids,),
                )
                for row in cur.fetchall():
                    key = (int(row["article_id"]), int(row["chunk_index"]))
                    existing_text_by_key[key] = str(row["text"])

            chunks_to_embed: list[ArticleChunk] = []
            skipped_unchanged = 0
            for c in chunks:
                key = (url_to_id[c.article_url], c.chunk_index)
                if skip_unchanged and existing_text_by_key.get(key) == c.text:
                    skipped_unchanged += 1
                else:
                    chunks_to_embed.append(c)

            # 4. Compute dense 384-dim embeddings on GPU/CPU and upsert into `chunks`
            if chunks_to_embed:
                embedding_service = embedder or get_embedding_service()
                embeddings = embedding_service.embed_passages(
                    [c.text for c in chunks_to_embed],
                    batch_size=embed_batch_size,
                    show_progress_bar=show_progress_bar,
                )

                for start in range(0, len(chunks_to_embed), db_batch_size):
                    batch_chunks = chunks_to_embed[start : start + db_batch_size]
                    batch_vecs = embeddings[start : start + db_batch_size]
                    chunk_params = [
                        (
                            url_to_id[c.article_url],
                            c.chunk_index,
                            c.chunk_body,
                            c.text,
                            c.token_count,
                            vec,
                        )
                        for c, vec in zip(batch_chunks, batch_vecs, strict=True)
                    ]
                    cur.executemany(_UPSERT_CHUNK_SQL, chunk_params)

        conn.commit()

    return IngestionStats(
        articles_upserted=len(articles),
        chunks_total=len(chunks),
        chunks_embedded_and_upserted=len(chunks_to_embed),
        chunks_skipped_unchanged=skipped_unchanged,
        stale_chunks_deleted=stale_deleted,
        elapsed_seconds=round(time.perf_counter() - t0, 3),
    )


def ingest_clean_articles(
    articles: Sequence[CleanArticle],
    *,
    embedder: EmbeddingService | None = None,
    database_url: str | None = None,
    max_chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    embed_batch_size: int = DEFAULT_BATCH_SIZE,
    skip_unchanged: bool = True,
) -> IngestionStats:
    """Chunk CleanArticles and upsert both articles and embeddings into PostgreSQL."""
    chunks = chunk_articles(
        articles,
        max_chunk_tokens=max_chunk_tokens,
        overlap_tokens=overlap_tokens,
    )
    return upsert_articles_and_chunks(
        articles,
        chunks,
        embedder=embedder,
        database_url=database_url,
        embed_batch_size=embed_batch_size,
        skip_unchanged=skip_unchanged,
    )

