"""CLI script to run Phase 5 A/B RAG evaluation and save JSON + Markdown reports."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_news.evaluation import (  # noqa: E402
    AnswerJudge,
    QuestionEvalResult,
    format_markdown_report,
    run_ab_evaluation,
)
from rag_news.llm import get_ollama_model  # noqa: E402
from rag_news.schemas import BenchmarkDataset, BenchmarkQuestion  # noqa: E402

DEFAULT_BENCHMARK_PATH = PROJECT_ROOT / "data" / "eval" / "benchmark_questions.json"
DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "data" / "eval" / "eval_results.json"
DEFAULT_OUTPUT_MD = PROJECT_ROOT / "data" / "eval" / "eval_summary.md"


def _print_progress(
    idx: int,
    total: int,
    item: BenchmarkQuestion,
    base_res: QuestionEvalResult,
    full_res: QuestionEvalResult,
) -> None:
    if item.expected_abstain:
        base_tag = f"abstain={base_res.abstained}"
        full_tag = f"abstain={full_res.abstained} ({full_res.abstention_reason or 'answered'})"
    else:
        base_tag = (
            f"RR={base_res.reciprocal_rank_at_5:.2f} cite={base_res.citation_hit} "
            f"rel={base_res.answer_relevance:.1f}"
        )
        full_tag = (
            f"RR={full_res.reciprocal_rank_at_5:.2f} cite={full_res.citation_hit} "
            f"rel={full_res.answer_relevance:.1f}"
        )
    print(
        f"[{idx:02d}/{total:02d}] {item.id} ({item.group})\n"
        f"  Q        : {item.question}\n"
        f"  Baseline : {base_tag} | {base_res.latency_ms:.0f} ms\n"
        f"  Full RAG : {full_tag} | {full_res.latency_ms:.0f} ms",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Baseline Vector Search vs. Filtered + Reranked RAG on the BBC News benchmark."
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=DEFAULT_BENCHMARK_PATH,
        help="Path to benchmark_questions.json",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
        help="Path to write full evaluation JSON report",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=DEFAULT_OUTPUT_MD,
        help="Path to write Markdown summary report",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional question limit for smoke testing",
    )
    parser.add_argument(
        "--judge-provider",
        choices=("openai", "ollama"),
        default=None,
        help="LLM judge backend ('openai' or 'ollama'; defaults to JUDGE_PROVIDER in .env)",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=None,
        help="Judge model name (defaults to OPENAI_JUDGE_MODEL / 'gpt-6.1-terra' for OpenAI, or OLLAMA_MODEL for Ollama)",
    )
    args = parser.parse_args()

    try:
        judge = AnswerJudge(provider=args.judge_provider, model=args.judge_model)
    except ValueError as exc:
        raise SystemExit(f"Configuration error: {exc}") from exc

    dataset = BenchmarkDataset.model_validate_json(args.benchmark.read_text(encoding="utf-8"))
    print(
        f"Running A/B RAG Evaluation on '{dataset.name}' "
        f"({args.limit or len(dataset.questions)} questions)...\n"
        f"  RAG Model   : {get_ollama_model()} (Ollama)\n"
        f"  Judge Model : {judge.model} ({judge.provider})",
        flush=True,
    )

    report = run_ab_evaluation(
        dataset,
        judge=judge,
        limit=args.limit,
        on_progress=_print_progress,
    )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    md = format_markdown_report(report)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(md, encoding="utf-8")

    print("\n" + "=" * 88)
    print(md)
    print("=" * 88)
    print(f"Saved JSON report     -> {args.output_json}")
    print(f"Saved Markdown report -> {args.output_md}")


if __name__ == "__main__":
    main()

