"""Inspect raw BBC News Parquet files in data/raw/ before cleaning and chunking."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def normalize_url(url: str) -> str:
    """Normalize scheme and trailing slash to detect duplicate URLs."""
    url = url.strip()
    if not url:
        return ""
    parsed = urlparse(url)
    scheme = "https" if parsed.scheme in ("http", "https") else parsed.scheme
    path = parsed.path.rstrip("/")
    return f"{scheme}://{parsed.netloc.lower()}{path}"


def main() -> None:
    parquet_files = sorted(RAW_DIR.glob("*/*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No Parquet files found under {RAW_DIR}")

    print("=== 1. Parquet Files & Row Counts ===")
    tables: list[pa.Table] = []
    for pf in parquet_files:
        table = pq.read_table(pf)
        tables.append(table)
        print(f"  {pf.relative_to(RAW_DIR.parent)}: {table.num_rows:,} rows")

    full_table = pa.concat_tables(tables)
    total_rows = full_table.num_rows
    print(f"  TOTAL: {total_rows:,} rows")
    print(f"  Columns: {full_table.column_names}\n")

    rows = full_table.to_pylist()

    print("=== 2. Missing / Blank Field Counts ===")
    for col in full_table.column_names:
        null_or_blank = sum(
            1 for r in rows if r[col] is None or (isinstance(r[col], str) and not r[col].strip())
        )
        pct = (null_or_blank / total_rows) * 100
        print(f"  {col:<16}: {null_or_blank:>5,} ({pct:5.2f}%)")
    print()

    print("=== 3. Date Range & Format Check (`published_date`) ===")
    dates = [r["published_date"].strip() for r in rows if r.get("published_date")]
    valid_iso = [d for d in dates if len(d) == 10 and d[4] == "-" and d[7] == "-"]
    print(f"  Valid YYYY-MM-DD dates: {len(valid_iso):,} / {total_rows:,}")
    if valid_iso:
        print(f"  Min date: {min(valid_iso)} | Max date: {max(valid_iso)}")
        month_counts = Counter(d[:7] for d in valid_iso)
        print(f"  By month: {dict(sorted(month_counts.items()))}\n")

    print("=== 4. URL Uniqueness & Structure (`link`) ===")
    raw_urls: list[str] = [str(r["link"]).strip() for r in rows if r.get("link")]
    norm_urls = [normalize_url(u) for u in raw_urls]
    url_prefixes = Counter(
        "/".join(urlparse(u).path.strip("/").split("/")[:2]) for u in raw_urls
    )
    print(f"  Non-empty URLs       : {len(raw_urls):,}")
    print(f"  Unique raw URLs      : {len(set(raw_urls)):,} ({len(raw_urls) - len(set(raw_urls)):,} exact dupes)")
    print(f"  Unique normalized URLs: {len(set(norm_urls)):,} ({len(raw_urls) - len(set(norm_urls)):,} normalized dupes)")
    print("  Top 10 URL path prefixes:")
    for prefix, count in url_prefixes.most_common(10):
        print(f"    /{prefix:<28}: {count:>5,}")
    print()

    print("=== 5. Content Length Distribution (Word Count) ===")
    word_counts = np.array(
        [len((r.get("content") or "").split()) for r in rows], dtype=np.int32
    )
    percentiles = [0, 5, 10, 25, 50, 75, 90, 95, 99, 100]
    pct_vals = np.percentile(word_counts, percentiles)
    for p, val in zip(percentiles, pct_vals):
        print(f"  p{p:<3}: {int(val):>6,} words (~{int(val * 1.33):>6,} tokens)")
    print(f"  Articles with < 30 words : {int(np.sum(word_counts < 30)):,}")
    print(f"  Articles with < 50 words : {int(np.sum(word_counts < 50)):,}")
    print(f"  Articles with < 100 words: {int(np.sum(word_counts < 100)):,}\n")

    print("=== 6. Title Suffix Patterns ===")
    suffixes = Counter()
    for r in rows:
        title = (r.get("title") or "").strip()
        if " - " in title:
            suffixes[" - " + title.rsplit(" - ", 1)[1]] += 1
        else:
            suffixes["<no ' - ' suffix>"] += 1
    for sfx, count in suffixes.most_common(10):
        print(f"  {sfx:<30}: {count:>5,}")
    print()

    print("=== 7. Raw `section` Distribution ===")
    sections = Counter((r.get("section") or "<MISSING>").strip() or "<EMPTY>" for r in rows)
    print(f"  Total unique `section` values: {len(sections):,}")
    print("  Top 35 sections:")
    for sec, count in sections.most_common(35):
        print(f"    {sec:<30}: {count:>5,} ({(count / total_rows) * 100:4.1f}%)")


if __name__ == "__main__":
    main()


