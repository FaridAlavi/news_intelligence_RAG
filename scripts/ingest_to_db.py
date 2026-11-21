"""Phase 2 Step 4: Bulk embed & upsert processed Parquet files into PostgreSQL + pgvector and run smoke queries."""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_news.db import get_connection, get_db_status  # noqa: E402
from rag_news.embeddings import DEFAULT_BATCH_SIZE, get_embedding_service  # noqa: E402
from rag_news.ingestion import upsert_articles_and_chunks  # noqa: E402
from rag_news.schemas import ArticleChunk, CleanArticle  # noqa: E402

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTICLES_PARQUET = PROCESSED_DIR / "articles.parquet"
CHUNKS_PARQUET = PROCESSED_DIR / "chunks.parquet"


def run_smoke_search(
    query: str,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    category: str | None = None,
    top_k: int = 3,
) -> None:
    """Execute a metadata-filtered pgvector HNSW cosine search and print top matches."""
    embedder = get_embedding_service()
    q_vec = embedder.embed_query(query)

    where_clauses: list[str] = []
    filter_params: list[object] = []

    if start_date is not None:
        where_clauses.append("a.published_at >= %s")
        filter_params.append(start_date)
    if end_date is not None:
        where_clauses.append("a.published_at <= %s")
        filter_params.append(end_date)
    if category is not None:
        where_clauses.append("a.category = %s")
        filter_params.append(category)

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    sql = f"""
    SELECT
        a.title,
        a.published_at,
        a.category,
        a.url,
        c.chunk_index,
        1.0 - (c.embedding <=> %s) AS cosine_similarity,
        LEFT(c.chunk_body, 180) AS snippet
    FROM chunks c
    JOIN articles a ON a.id = c.article_id
    {where_sql}
    ORDER BY c.embedding <=> %s
    LIMIT %s;
    """

    with get_connection(register_pgvector=True) as conn:
        with conn.cursor() as cur:
            # Enable pgvector >= 0.8 iterative HNSW scans so selective WHERE filters never under-fetch
            cur.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order';")
            cur.execute(sql, [q_vec, *filter_params, q_vec, top_k])
            rows = cur.fetchall()

    filter_desc = (
        f"dates=[{start_date or '*'} .. {end_date or '*'}], category={category or '*'}"
    )
    print(f"  Query  : {query!r}")
    print(f"  Filter : {filter_desc}")
    for rank, row in enumerate(rows, start=1):
        snippet = str(row["snippet"]).replace("\n", " ")
        print(
            f"    #{rank} (sim={row['cosine_similarity']:.3f}) "
            f"[{row['published_at']} | {row['category']}] {row['title']} (chunk {row['chunk_index']})"
        )
        print(f"       URL    : {row['url']}")
        print(f"       Snippet: {snippet}...")
    print()


def print_storage_sizes() -> None:
    """Display on-disk Postgres table and index sizes after ingestion."""
    with get_connection(register_pgvector=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    pg_size_pretty(pg_relation_size('articles')) AS articles_table,
                    pg_size_pretty(pg_relation_size('chunks')) AS chunks_table,
                    pg_size_pretty(pg_relation_size('idx_chunks_embedding_hnsw')) AS hnsw_index,
                    pg_size_pretty(pg_database_size(current_database())) AS total_db;
                """
            )
            sizes = cur.fetchone() or {}

    print("=== PostgreSQL Storage Footprint ===")
    print(f"  articles table          : {sizes.get('articles_table')}")
    print(f"  chunks table            : {sizes.get('chunks_table')}")
    print(f"  HNSW vector index       : {sizes.get('hnsw_index')}")
    print(f"  Total database size     : {sizes.get('total_db')}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bulk ingest processed news Parquet files into pgvector.")
    parser.add_argument(
        "--force-reembed",
        action="store_true",
        help="Re-compute embeddings and overwrite all chunks even if text is unchanged.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Embedding batch size (default: {DEFAULT_BATCH_SIZE}).",
    )
    args = parser.parse_args()

    if not ARTICLES_PARQUET.exists() or not CHUNKS_PARQUET.exists():
        raise FileNotFoundError(
            "Missing processed Parquet files in `data/processed/`. Run Phase 1 scripts first."
        )

    articles = [CleanArticle.model_validate(r) for r in pq.read_table(ARTICLES_PARQUET).to_pylist()]
    chunks = [ArticleChunk.model_validate(r) for r in pq.read_table(CHUNKS_PARQUET).to_pylist()]

    embedder = get_embedding_service()
    print(
        f"Loaded {len(articles):,} articles and {len(chunks):,} chunks. "
        f"Embedding device: {embedder.device} (model={embedder.model_name})"
    )

    stats = upsert_articles_and_chunks(
        articles,
        chunks,
        embedder=embedder,
        embed_batch_size=args.batch_size,
        skip_unchanged=not args.force_reembed,
        show_progress_bar=True,
    )

    db_status = get_db_status()
    print("\n=== Phase 2 Step 4: Ingestion Summary ===")
    print(f"  Articles upserted            : {stats.articles_upserted:,}")
    print(f"  Chunks embedded & upserted   : {stats.chunks_embedded_and_upserted:,}")
    print(f"  Chunks skipped (unchanged)   : {stats.chunks_skipped_unchanged:,}")
    print(f"  Stale tail chunks deleted    : {stats.stale_chunks_deleted:,}")
    print(f"  Elapsed time                 : {stats.elapsed_seconds:.2f}s")
    print(f"  Total DB articles            : {db_status['article_count']:,}")
    print(f"  Total DB chunks              : {db_status['chunk_count']:,}\n")

    print_storage_sizes()

    print("=== Live pgvector + Metadata Filter Smoke Tests ===")
    run_smoke_search(
        "What did central banks decide on interest rates?",
        start_date=date(2024, 6, 1),
        end_date=date(2024, 6, 30),
        category="business",
    )
    run_smoke_search(
        "Who won the UK general election and became prime minister?",
        start_date=date(2024, 7, 1),
        end_date=date(2024, 7, 15),
        category="politics",
    )


if __name__ == "__main__":
    main()

