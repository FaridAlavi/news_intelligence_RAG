"""Phase 2 Step 2: Initialize PostgreSQL + pgvector tables and indexes and verify schema state."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_news.db import get_db_status, init_db  # noqa: E402


def main() -> None:
    print("Initializing PostgreSQL + pgvector schema...")
    init_db()
    status = get_db_status()

    print("\n=== Database Schema Status ===")
    print(f"  Database         : {status['database_name']}")
    print(f"  pgvector version : {status['pgvector_version']}")
    print(f"  Embedding dim    : {status['embedding_dim']}")
    print(f"  Tables           : {', '.join(status['tables'])}")
    print(f"  Articles count   : {status['article_count']:,}")
    print(f"  Chunks count     : {status['chunk_count']:,}\n")

    print("=== Active Indexes ===")
    for idx in status["indexes"]:
        print(f"  [{idx['tablename']}] {idx['indexname']}")
        print(f"      {idx['indexdef']}")


if __name__ == "__main__":
    main()

