"""Phase 3 Step 4 CLI: Ask single or interactive questions against the News Intelligence RAG archive."""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_news.rag import get_rag_pipeline  # noqa: E402
from rag_news.schemas import RAGTrace  # noqa: E402


def _print_trace(trace: RAGTrace, *, as_json: bool = False, show_chunks: bool = False) -> None:
    if as_json:
        print(trace.response.model_dump_json(indent=2))
        return

    resp = trace.response
    af = resp.applied_filters
    filter_parts = [
        f"start_date={af.start_date or '*'}",
        f"end_date={af.end_date or '*'}",
        f"category={af.category or '*'}",
    ]
    if trace.retrieval.relaxed_category_filter:
        filter_parts.append("(category relaxed after 0 hits)")

    print(f"\nSemantic Query  : {trace.extracted_filters.semantic_query}")
    print(f"Applied Filters : {', '.join(filter_parts)}")
    print(f"Abstained       : {resp.abstained}" + (f" ({resp.abstention_reason})" if resp.abstention_reason else ""))
    print(f"Latency         : {resp.latency_ms:.1f} ms\n")
    print("Answer:")
    print(f"  {resp.answer}\n")

    if resp.citations:
        print("Citations:")
        for c in resp.citations:
            print(f"  [{c.id}] {c.title} ({c.published_at} | {c.category})")
            print(f"      {c.url}")
        print()

    if show_chunks and trace.retrieval.chunks:
        print(f"Retrieved Top-{len(trace.retrieval.chunks)} Chunks (from {trace.retrieval.candidate_count} candidates):")
        for idx, ch in enumerate(trace.retrieval.chunks, start=1):
            rerank_str = f"rerank={ch.rerank_score:+.2f}, " if ch.rerank_score is not None else ""
            snippet = " ".join(ch.chunk_body.split())[:150]
            print(f"  #{idx} ({rerank_str}sim={ch.cosine_similarity:.3f}) [{ch.published_at} | {ch.category}] {ch.title}")
            print(f"      {snippet}...")
        print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Query the News Intelligence RAG system (pass a question or omit for interactive REPL)."
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Natural-language news question to answer. Omit to launch interactive mode.",
    )
    parser.add_argument(
        "--reference-date",
        type=date.fromisoformat,
        default=None,
        help="Optional anchor date (YYYY-MM-DD) for relative time expressions.",
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Disable LLM filter extraction and Cross-Encoder reranking (plain top-5 vector search).",
    )
    parser.add_argument(
        "--show-chunks",
        action="store_true",
        help="Display the top-5 retrieved chunks and their similarity/rerank scores.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print raw QueryResponse JSON matching the REST API contract.",
    )
    args = parser.parse_args()

    pipeline = get_rag_pipeline()
    use_advanced = not args.baseline

    if args.question:
        trace = pipeline.query_with_trace(
            args.question,
            reference_date=args.reference_date,
            use_filter_extraction=use_advanced,
            use_reranker=use_advanced,
        )
        _print_trace(trace, as_json=args.json, show_chunks=args.show_chunks)
        return

    print("News Intelligence RAG — Interactive CLI (Archive: BBC News May–July 2024)")
    print("Type a question and press Enter, or type 'exit' to quit.\n")
    while True:
        try:
            user_input = input("Ask News > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            break

        trace = pipeline.query_with_trace(
            user_input,
            reference_date=args.reference_date,
            use_filter_extraction=use_advanced,
            use_reranker=use_advanced,
        )
        _print_trace(trace, as_json=args.json, show_chunks=args.show_chunks)


if __name__ == "__main__":
    main()

