"""Step 3: Clean, deduplicate, and normalize raw BBC News Parquet files into data/processed/articles.parquet."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_news.cleaning import clean_and_deduplicate_articles  # noqa: E402

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_PARQUET = PROCESSED_DIR / "articles.parquet"


def main() -> None:
    parquet_files = sorted(RAW_DIR.glob("*/*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No raw Parquet files found under {RAW_DIR}")

    raw_table = pa.concat_tables([pq.read_table(pf) for pf in parquet_files])
    articles, stats = clean_and_deduplicate_articles(raw_table.to_pylist(), min_words=60)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    schema = pa.schema(
        [
            ("url", pa.string()),
            ("title", pa.string()),
            ("published_at", pa.date32()),
            ("category", pa.string()),
            ("raw_section", pa.string()),
            ("description", pa.string()),
            ("body", pa.string()),
            ("word_count", pa.int32()),
        ]
    )
    records = [a.model_dump() for a in articles]
    out_table = pa.Table.from_pylist(records, schema=schema)
    pq.write_table(out_table, OUTPUT_PARQUET, compression="snappy")

    print("=== Step 3: Cleaning & Deduplication Summary ===")
    for key, val in stats.items():
        print(f"  {key:<24}: {val:>6,}")
    print(f"\nSaved {len(articles):,} cleaned articles to {OUTPUT_PARQUET.relative_to(PROJECT_ROOT)}\n")

    print("=== Normalized Category Distribution ===")
    cat_counts = Counter(a.category for a in articles)
    for cat, count in cat_counts.most_common():
        pct = (count / len(articles)) * 100
        print(f"  {cat:<16}: {count:>5,} ({pct:5.1f}%)")

    print("\n=== Sample Cleaned Articles ===")
    for sample in articles[:2]:
        preview = sample.body[:220].replace("\n", " ") + "..."
        print(f"  - [{sample.published_at} | {sample.category}] {sample.title}")
        print(f"    URL : {sample.url}")
        print(f"    Body: {preview}\n")


if __name__ == "__main__":
    main()

