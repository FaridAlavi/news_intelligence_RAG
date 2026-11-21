"""Launch the News Intelligence RAG FastAPI server (Web UI at `/`, Swagger at `/docs`)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(PROJECT_ROOT / "src")

# Ensure both the parent process and Windows spawned `--reload` child processes resolve `src/rag_news`
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

existing_pythonpath = os.environ.get("PYTHONPATH", "")
pythonpath_entries = [p for p in existing_pythonpath.split(os.pathsep) if p]
if SRC_DIR not in pythonpath_entries:
    os.environ["PYTHONPATH"] = os.pathsep.join([SRC_DIR, *pythonpath_entries])


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the News Intelligence RAG FastAPI server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload on code changes.")
    args = parser.parse_args()

    uvicorn.run(
        "rag_news.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        reload_dirs=[SRC_DIR] if args.reload else None,
    )


if __name__ == "__main__":
    main()

