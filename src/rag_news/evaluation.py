"""Phase 5 Step 2: A/B evaluation comparing Baseline Vector Search vs. Filtered + Reranked RAG."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
import re
from statistics import mean, median
from typing import Any, Literal

from pydantic import BaseModel, Field

from rag_news.llm import (
    JudgeProvider,
    get_judge_model,
    get_judge_provider,
    get_ollama_client,
    get_openai_client,
)
from rag_news.query_parser import ChatClientProtocol, _extract_message_content
from rag_news.rag import RAGPipeline
from rag_news.schemas import (
    AppliedFilters,
    BenchmarkDataset,
    BenchmarkGroup,
    BenchmarkQuestion,
    RetrievedChunk,
)

EvalMode = Literal["baseline_vector", "filtered_reranked"]

_NUMBER_WORD_MAP: dict[str, str] = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}

_FAITHFULNESS_SYSTEM_PROMPT = """\
You are an impartial, strict RAG groundedness judge.
Compare CANDIDATE ANSWER strictly against RETRIEVED PASSAGES.

1. "reasoning": Write 1 brief sentence checking whether every factual claim in CANDIDATE ANSWER is supported by RETRIEVED PASSAGES.
2. "score" (0.0, 0.5, or 1.0):
   - 1.0: Every factual claim in CANDIDATE ANSWER is directly supported by RETRIEVED PASSAGES.
   - 0.5: Mostly supported, with minor extrapolation not explicitly stated in RETRIEVED PASSAGES.
   - 0.0: Contains fabricated facts or contradicts RETRIEVED PASSAGES (e.g., wrong opponent, wrong score, wrong number).\
"""

_RELEVANCE_SYSTEM_PROMPT = """\
You are an impartial, strict question-answering judge.
Compare CANDIDATE ANSWER against USER QUESTION using REFERENCE ANSWER for ground-truth facts.

RULES:
- Judge ONLY what USER QUESTION actually asks for. Do NOT penalize CANDIDATE ANSWER for omitting extra background details in REFERENCE ANSWER that USER QUESTION did not ask about.
- Ignore inline citation brackets like [1] or [1][2].
- DO penalize wrong facts, wrong numbers/scores, wrong opponents, or wrong months that contradict REFERENCE ANSWER.

1. "reasoning": Write 1 brief sentence checking whether CANDIDATE ANSWER accurately answers all parts of USER QUESTION.
2. "score" (0.0, 0.5, or 1.0):
   - 1.0: Directly, completely, and accurately answers everything asked in USER QUESTION, consistent with REFERENCE ANSWER.
   - 0.5: Answers part of USER QUESTION accurately, but omits a requested sub-question or states one sub-detail inaccurately (e.g., right winner, wrong match score).
   - 0.0: Fails to answer USER QUESTION, states the wrong main answer, or answers for the wrong time period/event.\
"""


class _SingleMetricVerdict(BaseModel):
    """Focused single-metric judge schema (reasoning first for causal accuracy on 4B-8B models)."""

    reasoning: str = Field(..., description="1-sentence justification written before numeric score")
    score: float = Field(..., ge=0.0, le=1.0, description="Rubric score in {0.0, 0.5, 1.0}")


class _OpenAISingleMetricVerdict(BaseModel):
    """Strict JSON-schema compatible verdict model for OpenAI Structured Outputs."""

    reasoning: str = Field(..., description="1-sentence justification written before numeric score")
    score: float = Field(..., description="Rubric score in {0.0, 0.5, 1.0}")


class JudgeScores(BaseModel):
    """Combined LLM-as-a-Judge scores for Faithfulness and Answer Relevance."""

    reasoning: str = Field(
        ...,
        description="Concise justification combining faithfulness and relevance verdicts",
    )
    faithfulness: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Groundedness score in [0.0, 1.0] measured strictly against retrieved passages",
    )
    answer_relevance: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Question-answering relevance/accuracy score in [0.0, 1.0]",
    )


class QuestionEvalResult(BaseModel):
    """Per-question trace and metric scores for a single RAG configuration."""

    question_id: str
    group: BenchmarkGroup
    question: str
    expected_abstain: bool
    mode: EvalMode
    abstained: bool
    abstention_reason: str | None = None
    abstention_correct: bool
    applied_filters: AppliedFilters
    relaxed_category_filter: bool = False
    retrieved_urls: list[str]
    cited_urls: list[str]
    hit_at_5: bool | None = None
    reciprocal_rank_at_5: float | None = None
    citation_hit: bool | None = None
    fact_recall: float | None = None
    faithfulness: float = Field(..., ge=0.0, le=1.0)
    answer_relevance: float = Field(..., ge=0.0, le=1.0)
    judge_reasoning: str
    answer: str
    latency_ms: float = Field(..., ge=0.0)


class SliceSummary(BaseModel):
    """Aggregate metrics for a single benchmark slice (e.g., `time_category_bounded`)."""

    group: BenchmarkGroup
    count: int
    hit_rate_at_5: float | None = None
    mrr_at_5: float | None = None
    citation_hit_rate: float | None = None
    fact_recall: float | None = None
    abstention_accuracy: float
    faithfulness: float
    answer_relevance: float
    mean_latency_ms: float


class ModeSummary(BaseModel):
    """Aggregate metrics across the full benchmark for one pipeline mode."""

    mode: EvalMode
    total_questions: int
    answerable_questions: int
    unanswerable_questions: int
    hit_rate_at_5: float
    mrr_at_5: float
    citation_hit_rate: float
    fact_recall: float
    abstention_accuracy: float
    unanswerable_abstention_rate: float
    false_abstention_rate: float
    faithfulness: float
    answered_faithfulness: float
    answer_relevance: float
    mean_latency_ms: float
    median_latency_ms: float
    by_group: dict[BenchmarkGroup, SliceSummary]


class EvaluationReport(BaseModel):
    """Complete side-by-side benchmark artifact saved to JSON and rendered to Markdown."""

    benchmark_name: str
    corpus_window: str
    ollama_model: str
    judge_provider: JudgeProvider = "ollama"
    judge_model: str | None = None
    generated_at_utc: str
    question_count: int
    summaries: dict[EvalMode, ModeSummary]
    results: dict[EvalMode, list[QuestionEvalResult]]


def _normalize_for_fact_match(text: str) -> str:
    """Lowercase, strip punctuation/hyphens into spaces, and canonicalize number words 1..10."""
    lowered = text.lower()
    # Keep percent signs attached to numbers while turning punctuation/hyphens/commas into spaces
    cleaned = re.sub(r"[^a-z0-9%]+", " ", lowered)
    tokens = [_NUMBER_WORD_MAP.get(tok, tok) for tok in cleaned.split()]
    return f" {' '.join(tokens)} "


def compute_fact_recall(
    answer: str,
    expected_facts: Sequence[str],
    *,
    abstained: bool = False,
) -> float:
    """Compute fraction of `expected_facts` appearing in `answer` after surface normalization."""
    if not expected_facts:
        return 1.0
    if abstained or not answer.strip():
        return 0.0

    norm_answer = _normalize_for_fact_match(answer)
    matched = 0
    for fact in expected_facts:
        norm_fact = _normalize_for_fact_match(fact).strip()
        if not norm_fact:
            matched += 1
            continue
        # Match either token-bounded phrase or direct substring (e.g. '4bn' inside '€4bn')
        if f" {norm_fact} " in norm_answer or norm_fact in norm_answer:
            matched += 1
    return round(matched / len(expected_facts), 4)


def compute_retrieval_metrics(
    chunks: Sequence[RetrievedChunk],
    expected_urls: Sequence[str],
) -> tuple[bool, float]:
    """Return `(hit_at_k, reciprocal_rank_at_k)` over ranked retrieved chunks."""
    target_set = set(expected_urls)
    if not target_set or not chunks:
        return False, 0.0

    for rank, chunk in enumerate(chunks, start=1):
        if chunk.url in target_set:
            return True, round(1.0 / rank, 4)
    return False, 0.0


class AnswerJudge:
    """LLM-as-a-Judge scoring Faithfulness and Answer Relevance via OpenAI or local Ollama."""

    def __init__(
        self,
        *,
        client: ChatClientProtocol | Any | None = None,
        model: str | None = None,
        provider: JudgeProvider | None = None,
        api_key: str | None = None,
    ) -> None:
        if provider is not None:
            self.provider: JudgeProvider = get_judge_provider(provider)
        elif client is not None:
            self.provider = "openai" if hasattr(client, "responses") else "ollama"
        else:
            self.provider = get_judge_provider(None)

        self.model = get_judge_model(model, provider=self.provider)
        if self.provider == "openai":
            self.client: Any = client or get_openai_client(api_key=api_key)
        else:
            self.client = client or get_ollama_client()

        schema = _SingleMetricVerdict.model_json_schema()
        schema["required"] = ["reasoning", "score"]
        self._single_schema = schema

    def _judge_metric_openai(self, system_prompt: str, user_prompt: str) -> _SingleMetricVerdict:
        response = self.client.responses.parse(
            model=self.model,
            instructions=system_prompt,
            input=user_prompt,
            text_format=_OpenAISingleMetricVerdict,
        )
        parsed = getattr(response, "output_parsed", None)
        if parsed is not None:
            return _SingleMetricVerdict(
                reasoning=parsed.reasoning,
                score=min(1.0, max(0.0, float(parsed.score))),
            )
        output_text = getattr(response, "output_text", "") or ""
        if output_text:
            raw = _OpenAISingleMetricVerdict.model_validate_json(output_text)
            return _SingleMetricVerdict(
                reasoning=raw.reasoning,
                score=min(1.0, max(0.0, float(raw.score))),
            )
        raise RuntimeError("OpenAI judge response did not contain a structured verdict.")

    def _judge_metric_ollama(self, system_prompt: str, user_prompt: str) -> _SingleMetricVerdict:
        response = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            format=self._single_schema,
            stream=False,
            think=False,
            options={"temperature": 0.0},
        )
        return _SingleMetricVerdict.model_validate_json(_extract_message_content(response))

    def _judge_metric(self, system_prompt: str, user_prompt: str) -> _SingleMetricVerdict:
        if self.provider == "openai":
            return self._judge_metric_openai(system_prompt, user_prompt)
        return self._judge_metric_ollama(system_prompt, user_prompt)

    def score(
        self,
        item: BenchmarkQuestion,
        *,
        answer: str,
        abstained: bool,
        chunks: Sequence[RetrievedChunk],
    ) -> JudgeScores:
        """Score a candidate RAG output, handling abstention cases deterministically."""
        if abstained:
            if item.expected_abstain:
                return JudgeScores(
                    reasoning="Correctly abstained on an unanswerable/out-of-scope question.",
                    faithfulness=1.0,
                    answer_relevance=1.0,
                )
            return JudgeScores(
                reasoning="Falsely abstained despite ground-truth evidence existing in the archive.",
                faithfulness=1.0,
                answer_relevance=0.0,
            )

        passages_block = "\n\n".join(
            f"[Passage {idx} | {c.published_at} | {c.category} | {c.title}]\n{c.chunk_body}"
            for idx, c in enumerate(chunks, start=1)
        ) or "(No passages retrieved)"

        faith_verdict = self._judge_metric(
            _FAITHFULNESS_SYSTEM_PROMPT,
            f"RETRIEVED PASSAGES:\n{passages_block}\n\nCANDIDATE ANSWER:\n{answer}",
        )

        # If the question was genuinely unanswerable (out-of-window / false premise) yet the
        # system failed to abstain, answering from unrelated passages has 0.0 relevance.
        if item.expected_abstain:
            return JudgeScores(
                reasoning=(
                    f"Failed to abstain on unanswerable prompt. "
                    f"Faithfulness: {faith_verdict.reasoning.strip()}"
                ),
                faithfulness=round(float(faith_verdict.score), 4),
                answer_relevance=0.0,
            )

        rel_verdict = self._judge_metric(
            _RELEVANCE_SYSTEM_PROMPT,
            (
                f"USER QUESTION:\n{item.question}\n\n"
                f"REFERENCE ANSWER:\n{item.reference_answer}\n\n"
                f"CANDIDATE ANSWER:\n{answer}"
            ),
        )

        return JudgeScores(
            reasoning=(
                f"Faithfulness: {faith_verdict.reasoning.strip()} | "
                f"Relevance: {rel_verdict.reasoning.strip()}"
            ),
            faithfulness=round(float(faith_verdict.score), 4),
            answer_relevance=round(float(rel_verdict.score), 4),
        )


def evaluate_single_question(
    pipeline: RAGPipeline,
    judge: AnswerJudge,
    item: BenchmarkQuestion,
    mode: EvalMode,
    *,
    reference_date: date | None = None,
) -> QuestionEvalResult:
    """Run one benchmark question in either `baseline_vector` or `filtered_reranked` mode and score it."""
    use_filters = mode == "filtered_reranked"
    use_reranker = mode == "filtered_reranked"

    trace = pipeline.query_with_trace(
        item.question,
        reference_date=reference_date,
        use_filter_extraction=use_filters,
        use_reranker=use_reranker,
    )
    resp = trace.response
    chunks = trace.retrieval.chunks

    retrieved_urls = [c.url for c in chunks]
    cited_urls = [c.url for c in resp.citations]
    abstention_correct = resp.abstained == item.expected_abstain

    if item.expected_abstain:
        hit_at_5: bool | None = None
        rr_at_5: float | None = None
        citation_hit: bool | None = None
        fact_recall: float | None = None
    else:
        hit_at_5, rr_at_5 = compute_retrieval_metrics(chunks, item.expected_urls)
        target_urls = set(item.expected_urls)
        citation_hit = (not resp.abstained) and bool(set(cited_urls) & target_urls)
        fact_recall = compute_fact_recall(
            resp.answer,
            item.expected_facts,
            abstained=resp.abstained,
        )

    verdict = judge.score(
        item,
        answer=resp.answer,
        abstained=resp.abstained,
        chunks=chunks,
    )

    return QuestionEvalResult(
        question_id=item.id,
        group=item.group,
        question=item.question,
        expected_abstain=item.expected_abstain,
        mode=mode,
        abstained=resp.abstained,
        abstention_reason=resp.abstention_reason,
        abstention_correct=abstention_correct,
        applied_filters=resp.applied_filters,
        relaxed_category_filter=trace.retrieval.relaxed_category_filter,
        retrieved_urls=retrieved_urls,
        cited_urls=cited_urls,
        hit_at_5=hit_at_5,
        reciprocal_rank_at_5=rr_at_5,
        citation_hit=citation_hit,
        fact_recall=fact_recall,
        faithfulness=verdict.faithfulness,
        answer_relevance=verdict.answer_relevance,
        judge_reasoning=verdict.reasoning,
        answer=resp.answer,
        latency_ms=resp.latency_ms or 0.0,
    )


def _summarize_slice(group: BenchmarkGroup, items: Sequence[QuestionEvalResult]) -> SliceSummary:
    answerable = [r for r in items if not r.expected_abstain]
    return SliceSummary(
        group=group,
        count=len(items),
        hit_rate_at_5=(
            round(mean(1.0 if r.hit_at_5 else 0.0 for r in answerable), 4)
            if answerable
            else None
        ),
        mrr_at_5=(
            round(mean(r.reciprocal_rank_at_5 or 0.0 for r in answerable), 4)
            if answerable
            else None
        ),
        citation_hit_rate=(
            round(mean(1.0 if r.citation_hit else 0.0 for r in answerable), 4)
            if answerable
            else None
        ),
        fact_recall=(
            round(mean(r.fact_recall or 0.0 for r in answerable), 4)
            if answerable
            else None
        ),
        abstention_accuracy=round(mean(1.0 if r.abstention_correct else 0.0 for r in items), 4),
        faithfulness=round(mean(r.faithfulness for r in items), 4),
        answer_relevance=round(mean(r.answer_relevance for r in items), 4),
        mean_latency_ms=round(mean(r.latency_ms for r in items), 1),
    )


def summarize_results(results: Sequence[QuestionEvalResult], mode: EvalMode) -> ModeSummary:
    """Aggregate per-question evaluation results into overall and per-slice summary statistics."""
    if not results:
        raise ValueError("Cannot summarize empty evaluation results.")

    answerable = [r for r in results if not r.expected_abstain]
    unanswerable = [r for r in results if r.expected_abstain]
    answered = [r for r in results if not r.abstained]

    by_group: dict[BenchmarkGroup, SliceSummary] = {}
    for grp in ("time_category_bounded", "general_factual", "unanswerable"):
        grp_items = [r for r in results if r.group == grp]
        if grp_items:
            by_group[grp] = _summarize_slice(grp, grp_items)

    return ModeSummary(
        mode=mode,
        total_questions=len(results),
        answerable_questions=len(answerable),
        unanswerable_questions=len(unanswerable),
        hit_rate_at_5=(
            round(mean(1.0 if r.hit_at_5 else 0.0 for r in answerable), 4)
            if answerable
            else 0.0
        ),
        mrr_at_5=(
            round(mean(r.reciprocal_rank_at_5 or 0.0 for r in answerable), 4)
            if answerable
            else 0.0
        ),
        citation_hit_rate=(
            round(mean(1.0 if r.citation_hit else 0.0 for r in answerable), 4)
            if answerable
            else 0.0
        ),
        fact_recall=(
            round(mean(r.fact_recall or 0.0 for r in answerable), 4)
            if answerable
            else 0.0
        ),
        abstention_accuracy=round(mean(1.0 if r.abstention_correct else 0.0 for r in results), 4),
        unanswerable_abstention_rate=(
            round(mean(1.0 if r.abstained else 0.0 for r in unanswerable), 4)
            if unanswerable
            else 0.0
        ),
        false_abstention_rate=(
            round(mean(1.0 if r.abstained else 0.0 for r in answerable), 4)
            if answerable
            else 0.0
        ),
        faithfulness=round(mean(r.faithfulness for r in results), 4),
        answered_faithfulness=(
            round(mean(r.faithfulness for r in answered), 4)
            if answered
            else 1.0
        ),
        answer_relevance=round(mean(r.answer_relevance for r in results), 4),
        mean_latency_ms=round(mean(r.latency_ms for r in results), 1),
        median_latency_ms=round(median(r.latency_ms for r in results), 1),
        by_group=by_group,
    )


def run_ab_evaluation(
    dataset: BenchmarkDataset,
    *,
    pipeline: RAGPipeline | None = None,
    judge: AnswerJudge | None = None,
    judge_provider: JudgeProvider | None = None,
    judge_model: str | None = None,
    reference_date: date | None = None,
    limit: int | None = None,
    on_progress: Callable[[int, int, BenchmarkQuestion, QuestionEvalResult, QuestionEvalResult], None] | None = None,
) -> EvaluationReport:
    """Execute Baseline Vector Search vs. Filtered + Reranked RAG side-by-side over `dataset`."""
    answer_judge = judge or AnswerJudge(provider=judge_provider, model=judge_model)
    rag = pipeline or RAGPipeline()
    questions = dataset.questions[:limit] if limit is not None else list(dataset.questions)

    baseline_results: list[QuestionEvalResult] = []
    full_results: list[QuestionEvalResult] = []

    total = len(questions)
    for idx, item in enumerate(questions, start=1):
        base_res = evaluate_single_question(
            rag,
            answer_judge,
            item,
            "baseline_vector",
            reference_date=reference_date,
        )
        full_res = evaluate_single_question(
            rag,
            answer_judge,
            item,
            "filtered_reranked",
            reference_date=reference_date,
        )
        baseline_results.append(base_res)
        full_results.append(full_res)
        if on_progress is not None:
            on_progress(idx, total, item, base_res, full_res)

    summaries: dict[EvalMode, ModeSummary] = {
        "baseline_vector": summarize_results(baseline_results, "baseline_vector"),
        "filtered_reranked": summarize_results(full_results, "filtered_reranked"),
    }
    return EvaluationReport(
        benchmark_name=dataset.name,
        corpus_window=dataset.corpus_window,
        ollama_model=rag.generator.model,
        judge_provider=answer_judge.provider,
        judge_model=answer_judge.model,
        generated_at_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        question_count=total,
        summaries=summaries,
        results={
            "baseline_vector": baseline_results,
            "filtered_reranked": full_results,
        },
    )


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.1f}%"


def _fmt_delta_pct(base: float, full: float, *, lower_is_better: bool = False) -> str:
    diff = (full - base) * 100.0
    sign = "+" if diff > 0 else ""
    if abs(diff) < 0.05:
        return "0.0 pp"
    arrow = ""
    if lower_is_better:
        arrow = " (better)" if diff < 0 else ""
    return f"{sign}{diff:.1f} pp{arrow}"


def format_markdown_report(report: EvaluationReport) -> str:
    """Render an engineer-friendly Markdown evaluation summary from an `EvaluationReport`."""
    b = report.summaries["baseline_vector"]
    f = report.summaries["filtered_reranked"]

    effective_judge_model = report.judge_model or report.ollama_model
    if report.judge_provider == "ollama" and effective_judge_model == report.ollama_model:
        model_lines = [
            f"- **Local LLM (Parser, Generator & Judge):** `{report.ollama_model}` (via Ollama, `temperature=0.0`)",
        ]
    else:
        judge_via = "OpenAI API" if report.judge_provider == "openai" else "Ollama, `temperature=0.0`"
        model_lines = [
            f"- **Local LLM (Parser & Generator):** `{report.ollama_model}` (via Ollama, `temperature=0.0`)",
            f"- **LLM Judge:** `{effective_judge_model}` (via {judge_via})",
        ]

    lines: list[str] = [
        f"# Evaluation Summary - {report.benchmark_name}",
        "",
        f"- **Corpus Coverage:** `{report.corpus_window}` (`4,277` BBC News articles / `10,870` chunks)",
        *model_lines,
        f"- **Questions Evaluated:** `{report.question_count}` (`{b.answerable_questions}` answerable, `{b.unanswerable_questions}` unanswerable)",
        f"- **Generated (UTC):** `{report.generated_at_utc}`",
        "",
        "## 1. Overall A/B Comparison",
        "",
        "| Metric | Baseline Vector Search (Top-5) | Filtered + Reranked RAG | Delta |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Retrieval Hit Rate@5** *(answerable)* | {_fmt_pct(b.hit_rate_at_5)} | **{_fmt_pct(f.hit_rate_at_5)}** | {_fmt_delta_pct(b.hit_rate_at_5, f.hit_rate_at_5)} |",
        f"| **Retrieval MRR@5** *(answerable)* | {b.mrr_at_5:.3f} | **{f.mrr_at_5:.3f}** | {f.mrr_at_5 - b.mrr_at_5:+.3f} |",
        f"| **Citation Accuracy** *(answerable)* | {_fmt_pct(b.citation_hit_rate)} | **{_fmt_pct(f.citation_hit_rate)}** | {_fmt_delta_pct(b.citation_hit_rate, f.citation_hit_rate)} |",
        f"| **Key Fact Recall** *(answerable)* | {_fmt_pct(b.fact_recall)} | **{_fmt_pct(f.fact_recall)}** | {_fmt_delta_pct(b.fact_recall, f.fact_recall)} |",
        f"| **Abstention Accuracy** *(all {report.question_count})* | {_fmt_pct(b.abstention_accuracy)} | **{_fmt_pct(f.abstention_accuracy)}** | {_fmt_delta_pct(b.abstention_accuracy, f.abstention_accuracy)} |",
        f"| **Unanswerable Abstention Rate** *(out-of-scope)* | {_fmt_pct(b.unanswerable_abstention_rate)} | **{_fmt_pct(f.unanswerable_abstention_rate)}** | {_fmt_delta_pct(b.unanswerable_abstention_rate, f.unanswerable_abstention_rate)} |",
        f"| **False Abstention Rate** *(lower is better)* | {_fmt_pct(b.false_abstention_rate)} | **{_fmt_pct(f.false_abstention_rate)}** | {_fmt_delta_pct(b.false_abstention_rate, f.false_abstention_rate, lower_is_better=True)} |",
        f"| **Faithfulness (LLM Judge)** *(all {report.question_count})* | {_fmt_pct(b.faithfulness)} | **{_fmt_pct(f.faithfulness)}** | {_fmt_delta_pct(b.faithfulness, f.faithfulness)} |",
        f"| **Answer Relevance (LLM Judge)** *(all {report.question_count})* | {_fmt_pct(b.answer_relevance)} | **{_fmt_pct(f.answer_relevance)}** | {_fmt_delta_pct(b.answer_relevance, f.answer_relevance)} |",
        f"| **Median Latency** | {b.median_latency_ms:.0f} ms | {f.median_latency_ms:.0f} ms | {f.median_latency_ms - b.median_latency_ms:+.0f} ms |",
        "",
        "## 2. Breakdown by Question Slice",
        "",
        "| Slice | Questions | Mode | Hit Rate@5 | MRR@5 | Citation Acc. | Abstention Acc. | Faithfulness | Answer Relevance |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    slice_labels: dict[BenchmarkGroup, str] = {
        "time_category_bounded": "Time & Category Bounded",
        "general_factual": "General Factual",
        "unanswerable": "Unanswerable / Out-of-Scope",
    }
    for grp in ("time_category_bounded", "general_factual", "unanswerable"):
        if grp not in b.by_group or grp not in f.by_group:
            continue
        sb = b.by_group[grp]
        sf = f.by_group[grp]
        label = slice_labels[grp]
        mrr_b = f"{sb.mrr_at_5:.3f}" if sb.mrr_at_5 is not None else "N/A"
        mrr_f = f"**{sf.mrr_at_5:.3f}**" if sf.mrr_at_5 is not None else "N/A"
        lines.append(
            f"| **{label}** | {sb.count} | Baseline Vector | {_fmt_pct(sb.hit_rate_at_5)} | {mrr_b} | "
            f"{_fmt_pct(sb.citation_hit_rate)} | {_fmt_pct(sb.abstention_accuracy)} | "
            f"{_fmt_pct(sb.faithfulness)} | {_fmt_pct(sb.answer_relevance)} |"
        )
        lines.append(
            f"| **{label}** | {sf.count} | **Filtered + Reranked** | **{_fmt_pct(sf.hit_rate_at_5)}** | {mrr_f} | "
            f"**{_fmt_pct(sf.citation_hit_rate)}** | **{_fmt_pct(sf.abstention_accuracy)}** | "
            f"**{_fmt_pct(sf.faithfulness)}** | **{_fmt_pct(sf.answer_relevance)}** |"
        )


    lines.append("")
    return "\n".join(lines)






