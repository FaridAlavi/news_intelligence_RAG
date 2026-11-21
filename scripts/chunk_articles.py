"""Steps 4 & 5: Chunk cleaned articles with overlap + headers, save chunks.parquet, and verify invariants."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_news.chunking import (  # noqa: E402
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MAX_CHUNK_TOKENS,
    DEFAULT_OVERLAP_TOKENS,
    chunk_articles,
    get_bge_token_counter,
)
from rag_news.schemas import CleanArticle  # noqa: E402

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTICLES_PARQUET = PROCESSED_DIR / "articles.parquet"
CHUNKS_PARQUET = PROCESSED_DIR / "chunks.parquet"
EMBEDDER_HARD_TOKEN_LIMIT = 512


def main() -> None:
    if not ARTICLES_PARQUET.exists():
        raise FileNotFoundError(
            f"Missing {ARTICLES_PARQUET}. Run `scripts/clean_articles.py` first."
        )

    article_rows = pq.read_table(ARTICLES_PARQUET).to_pylist()
    articles = [CleanArticle.model_validate(r) for r in article_rows]

    print(f"Loaded {len(articles):,} cleaned articles from {ARTICLES_PARQUET.relative_to(PROJECT_ROOT)}")
    print(
        f"Chunking with tokenizer='{DEFAULT_EMBEDDING_MODEL}', "
        f"max_chunk_tokens={DEFAULT_MAX_CHUNK_TOKENS}, overlap_tokens={DEFAULT_OVERLAP_TOKENS}..."
    )

    token_counter = get_bge_token_counter(DEFAULT_EMBEDDING_MODEL)
    chunks = chunk_articles(
        articles,
        max_chunk_tokens=DEFAULT_MAX_CHUNK_TOKENS,
        overlap_tokens=DEFAULT_OVERLAP_TOKENS,
        count_tokens=token_counter,
    )

    schema = pa.schema(
        [
            ("article_url", pa.string()),
            ("chunk_index", pa.int32()),
            ("title", pa.string()),
            ("published_at", pa.date32()),
            ("category", pa.string()),
            ("chunk_body", pa.string()),
            ("text", pa.string()),
            ("token_count", pa.int32()),
        ]
    )
    out_table = pa.Table.from_pylist([c.model_dump() for c in chunks], schema=schema)
    pq.write_table(out_table, CHUNKS_PARQUET, compression="snappy")

    # Step 5 verification checks
    token_counts = np.array([c.token_count for c in chunks], dtype=np.int32)
    unique_keys = {(c.article_url, c.chunk_index) for c in chunks}
    covered_urls = {c.article_url for c in chunks}
    over_budget = int(np.sum(token_counts > DEFAULT_MAX_CHUNK_TOKENS))
    over_hard_limit = int(np.sum(token_counts > EMBEDDER_HARD_TOKEN_LIMIT))

    assert len(unique_keys) == len(chunks), "Duplicate (article_url, chunk_index) detected!"
    assert len(covered_urls) == len(articles), "Some articles produced zero chunks!"
    assert over_budget == 0, f"{over_budget} chunks exceeded max_chunk_tokens={DEFAULT_MAX_CHUNK_TOKENS}!"
    assert over_hard_limit == 0, f"{over_hard_limit} chunks exceeded 512-token model limit!"

    chunks_per_article = Counter(c.article_url for c in chunks)
    dist_counts = Counter(chunks_per_article.values())

    print(f"\nSaved {len(chunks):,} chunks to {CHUNKS_PARQUET.relative_to(PROJECT_ROOT)}\n")
    print("=== Step 5 Verification & Statistics ===")
    print(f"  Parent articles covered  : {len(covered_urls):,} / {len(articles):,}")
    print(f"  Total chunks generated   : {len(chunks):,} (avg {len(chunks) / len(articles):.2f} chunks/article)")
    print(f"  Unique (url, idx) keys   : {len(unique_keys):,} (0 duplicates)")
    print(f"  Chunks > {DEFAULT_MAX_CHUNK_TOKENS} tokens      : {over_budget}")
    print(f"  Chunks > {EMBEDDER_HARD_TOKEN_LIMIT} tokens      : {over_hard_limit}\n")

    print("=== Chunks-per-Article Distribution ===")
    for k in sorted(dist_counts)[:8]:
        pct = (dist_counts[k] / len(articles)) * 100
        print(f"  {k:>2} chunk(s): {dist_counts[k]:>5,} articles ({pct:5.1f}%)")
    if max(dist_counts) > 8:
        tail = sum(v for k, v in dist_counts.items() if k > 8)
        print(f"  9+ chunks  : {tail:>5,} articles ({(tail / len(articles)) * 100:5.1f}%)")
    print()

    print("=== Chunk Token Length Percentiles (BGE WordPiece Tokens) ===")
    for p in (0, 10, 25, 50, 75, 90, 95, 100):
        print(f"  p{p:<3}: {int(np.percentile(token_counts, p)):>4} tokens")
    print()

    # Show a concrete 2-chunk example demonstrating header + sentence overlap
    by_url: dict[str, list] = {}
    for c in chunks:
        by_url.setdefault(c.article_url, []).append(c)

    sample_pair = next(cs for cs in by_url.values() if len(cs) >= 2)
    c0, c1 = sample_pair[0], sample_pair[1]
    print("=== Sample Overlapping Multi-Chunk Article ===")
    print(f"  URL: {c0.article_url}")
    print(f"  --- Chunk 0 ({c0.token_count} tokens) [First line + Last 220 chars] ---")
    header_line = c0.text.splitlines()[0]
    print(f"    Header: {header_line}")
    print(f"    ...{c0.chunk_body[-220:]!r}")
    print(f"  --- Chunk 1 ({c1.token_count} tokens) [First line + First 260 chars] ---")
    print(f"    Header: {c1.text.splitlines()[0]}")
    print(f"    {c1.chunk_body[:260]!r}...")


if __name__ == "__main__":
    main()

