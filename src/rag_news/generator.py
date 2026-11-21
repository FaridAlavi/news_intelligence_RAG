"""Phase 3 Step 3: Confidence-gated abstention and grounded cited answer generation via Ollama."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, Field

from rag_news.llm import get_ollama_client, get_ollama_model
from rag_news.query_parser import ChatClientProtocol, _extract_message_content
from rag_news.schemas import Category, Citation, GenerationResult, RetrievedChunk

DEFAULT_MIN_RERANK_SCORE = -2.5
ABSTENTION_MESSAGE = "Insufficient evidence in the indexed news articles to answer this question."

_CITATION_BRACKET_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_CONTENT_WORD_RE = re.compile(r"[a-z0-9]{3,}")

_GENERATION_SYSTEM_PROMPT = f"""\
You are a rigorous, factual News Intelligence assistant.
Use ONLY facts explicitly stated inside the `<source id="N">...</source>` blocks provided.

STEPS:
1. Check whether the `<source>` blocks contain enough factual evidence to answer the user's question. If NOT, set `"abstained": true`, `"evidence": []`, and `"answer": "{ABSTENTION_MESSAGE}"`.
2. If YES, set `"abstained": false`. First populate `"evidence"` by selecting ONLY the specific `<source id="N">` block(s) that directly prove your answer—recording each block's exact integer `id` and a short verbatim `quote` copied from inside that `<source>` block.
3. Write `"answer"` (1-4 concise sentences) strictly from `"evidence"`, placing inline bracketed citations like `[1]` or `[1][2]` matching the exact `source_id` numbers in `"evidence"`. NEVER use outside knowledge or cite a `<source>` whose facts are not in `"evidence"`.\
"""


class _EvidenceItem(BaseModel):
    """Single supporting quote linked to the `<source id='N'>` block it came from."""

    source_id: int = Field(
        ...,
        description="Exact 1-based integer id from `<source id='N'>`",
    )
    quote: str = Field(
        ...,
        description="Short verbatim quote from inside `<source id='N'>` proving the claim",
    )


class _LLMDraftAnswer(BaseModel):
    """Structured JSON schema enforced on Ollama (evidence extracted BEFORE answer for causal accuracy)."""

    abstained: bool = Field(
        ...,
        description="True if the provided sources lack sufficient evidence to answer the question",
    )
    evidence: list[_EvidenceItem] = Field(
        default_factory=list,
        description="Supporting `(source_id, quote)` items extracted prior to writing `answer`",
    )
    answer: str = Field(
        ...,
        description="Concise grounded answer with inline [1], [2] citations, or abstention message",
    )


@dataclass(frozen=True)
class _GroupedSource:
    """Unique retrieved article aggregating one or more ranked chunks under a single source number."""

    source_num: int
    title: str
    published_at: object
    category: Category
    url: str
    passages: tuple[str, ...]


def get_min_rerank_score(override: float | None = None) -> float:
    """Resolve the Cross-Encoder abstention threshold from explicit arg or MIN_RERANK_SCORE env var."""
    if override is not None:
        return override
    raw = os.getenv("MIN_RERANK_SCORE")
    if raw is not None:
        try:
            return float(raw)
        except ValueError:
            pass
    return DEFAULT_MIN_RERANK_SCORE


def _group_chunks_into_sources(chunks: Sequence[RetrievedChunk]) -> list[_GroupedSource]:
    """Group retrieved chunks by canonical URL (preserving best-rank order) to avoid duplicate URL citations."""
    grouped_chunks: dict[str, list[RetrievedChunk]] = {}
    for chunk in chunks:
        grouped_chunks.setdefault(chunk.url, []).append(chunk)

    sources: list[_GroupedSource] = []
    for idx, (url, article_chunks) in enumerate(grouped_chunks.items(), start=1):
        # Order multiple chunks from the same article chronologically by chunk_index for readability
        ordered_passages = tuple(
            c.chunk_body for c in sorted(article_chunks, key=lambda x: x.chunk_index)
        )
        lead = article_chunks[0]
        sources.append(
            _GroupedSource(
                source_num=idx,
                title=lead.title,
                published_at=lead.published_at,
                category=lead.category,
                url=url,
                passages=ordered_passages,
            )
        )
    return sources


def _format_sources_prompt(question: str, sources: Sequence[_GroupedSource]) -> str:
    """Format deduplicated article sources as explicit `<source id="N">...</source>` blocks."""
    blocks: list[str] = []
    for src in sources:
        joined_passages = "\n---\n".join(src.passages)
        blocks.append(
            f'<source id="{src.source_num}" title="{src.title}" '
            f'published="{src.published_at}" category="{src.category}">\n'
            f"{joined_passages}\n"
            f"</source>"
        )
    sources_section = "\n\n".join(blocks)
    return f"SOURCES:\n\n{sources_section}\n\nUSER QUESTION:\n{question.strip()}"


def _verify_evidence_sources(
    evidence: Sequence[_EvidenceItem],
    sources: Sequence[_GroupedSource],
) -> tuple[list[int], dict[int, int]]:
    """Verify each evidence quote against the retrieved `<source>` texts and fix any misnumbered ID."""
    if not evidence or not sources:
        return [], {}

    source_full_lower: list[str] = []
    source_word_sets: list[set[str]] = []
    for src in sources:
        combined = f"{src.title}\n" + "\n".join(src.passages)
        lowered = combined.lower()
        source_full_lower.append(lowered)
        source_word_sets.append(set(_CONTENT_WORD_RE.findall(lowered)))

    verified_ids: list[int] = []
    id_corrections: dict[int, int] = {}

    for item in evidence:
        claimed_id = item.source_id
        quote_lower = item.quote.strip().lower()
        quote_words = set(_CONTENT_WORD_RE.findall(quote_lower))

        def _overlap_score(idx_zero: int) -> float:
            if quote_lower and quote_lower in source_full_lower[idx_zero]:
                return 1.0
            if not quote_words:
                return 0.0
            return len(quote_words & source_word_sets[idx_zero]) / len(quote_words)

        resolved_id: int | None = None
        if 1 <= claimed_id <= len(sources) and _overlap_score(claimed_id - 1) >= 0.45:
            resolved_id = claimed_id
        elif quote_words:
            best_idx = max(range(len(sources)), key=_overlap_score)
            if _overlap_score(best_idx) >= 0.55:
                resolved_id = best_idx + 1
                if claimed_id != resolved_id:
                    id_corrections[claimed_id] = resolved_id
        elif 1 <= claimed_id <= len(sources):
            resolved_id = claimed_id

        if resolved_id is not None and resolved_id not in verified_ids:
            verified_ids.append(resolved_id)

    return verified_ids, id_corrections


def _normalize_citations(
    raw_answer: str,
    sources: Sequence[_GroupedSource],
    cited_source_ids: Sequence[int] = (),
    id_corrections: dict[int, int] | None = None,
) -> tuple[str, list[Citation]]:
    """Validate `[n]` markers against provided sources, renumber sequentially `1..K`, and build Citation objects."""
    max_source = len(sources)
    corrections = id_corrections or {}
    old_to_new: dict[int, int] = {}

    def _replace_match(match: re.Match[str]) -> str:
        raw_nums = [int(part.strip()) for part in match.group(1).split(",") if part.strip().isdigit()]
        valid_new_nums: list[int] = []
        for raw_n in raw_nums:
            n = corrections.get(raw_n, raw_n)
            if 1 <= n <= max_source:
                if n not in old_to_new:
                    old_to_new[n] = len(old_to_new) + 1
                new_n = old_to_new[n]
                if new_n not in valid_new_nums:
                    valid_new_nums.append(new_n)
        if not valid_new_nums:
            return ""
        return "".join(f"[{num}]" for num in valid_new_nums)

    cleaned_answer = _CITATION_BRACKET_RE.sub(_replace_match, raw_answer).strip()
    # Clean up any accidental double spaces before punctuation left by stripped invalid markers
    cleaned_answer = re.sub(r"[ \t]+([.,;!?])", r"\1", cleaned_answer)
    cleaned_answer = re.sub(r"[ \t]{2,}", " ", cleaned_answer)

    # Fallback: if the LLM omitted inline brackets in `answer`, use its verified `evidence` source IDs
    if not old_to_new and sources and cleaned_answer:
        fallback_ids = [n for n in cited_source_ids if 1 <= n <= max_source]
        if not fallback_ids:
            fallback_ids = [1]
        for n in fallback_ids:
            if n not in old_to_new:
                old_to_new[n] = len(old_to_new) + 1
        marker_suffix = "".join(f"[{new_idx}]" for new_idx in old_to_new.values())
        if cleaned_answer[-1] in ".!?":
            cleaned_answer = f"{cleaned_answer[:-1]} {marker_suffix}{cleaned_answer[-1]}"
        else:
            cleaned_answer = f"{cleaned_answer} {marker_suffix}"

    citations: list[Citation] = []
    for old_idx, new_idx in sorted(old_to_new.items(), key=lambda kv: kv[1]):
        src = sources[old_idx - 1]
        citations.append(
            Citation(
                id=new_idx,
                title=src.title,
                published_at=src.published_at,  # type: ignore[arg-type]
                category=src.category,
                url=src.url,
            )
        )

    return cleaned_answer, citations


class AnswerGenerator:
    """Applies the Cross-Encoder confidence gate and generates cited answers via Ollama."""

    def __init__(
        self,
        *,
        client: ChatClientProtocol | None = None,
        model: str | None = None,
        min_rerank_score: float | None = None,
    ) -> None:
        self.client: ChatClientProtocol = client or get_ollama_client()
        self.model = get_ollama_model(model)
        self.min_rerank_score = get_min_rerank_score(min_rerank_score)
        schema = _LLMDraftAnswer.model_json_schema()
        schema["required"] = ["abstained", "evidence", "answer"]
        self._json_schema = schema

    def generate(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        *,
        min_rerank_score: float | None = None,
    ) -> GenerationResult:
        """Synthesize a grounded cited answer from `chunks`, or deterministically abstain."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question must not be empty.")

        # Gate 1: Zero chunks matched SQL filters / vector search
        if not chunks:
            return GenerationResult(
                answer=ABSTENTION_MESSAGE,
                abstained=True,
                citations=[],
                abstention_reason="no_matching_chunks",
            )

        # Gate 2: Cross-Encoder confidence gate (when rerank scores are present)
        threshold = (
            self.min_rerank_score
            if min_rerank_score is None
            else min_rerank_score
        )
        scored_values = [c.rerank_score for c in chunks if c.rerank_score is not None]
        if scored_values and max(scored_values) < threshold:
            return GenerationResult(
                answer=ABSTENTION_MESSAGE,
                abstained=True,
                citations=[],
                abstention_reason="low_rerank_score",
            )

        sources = _group_chunks_into_sources(chunks)
        user_prompt = _format_sources_prompt(cleaned_question, sources)

        response = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": _GENERATION_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            format=self._json_schema,
            stream=False,
            think=False,
            options={"temperature": 0.0},
        )

        raw_json = _extract_message_content(response)
        draft = _LLMDraftAnswer.model_validate_json(raw_json)

        if draft.abstained or not draft.answer.strip():
            return GenerationResult(
                answer=ABSTENTION_MESSAGE,
                abstained=True,
                citations=[],
                abstention_reason="llm_insufficient_evidence",
            )

        verified_ids, id_corrections = _verify_evidence_sources(draft.evidence, sources)
        normalized_answer, citations = _normalize_citations(
            draft.answer,
            sources,
            cited_source_ids=verified_ids,
            id_corrections=id_corrections,
        )
        return GenerationResult(
            answer=normalized_answer,
            abstained=False,
            citations=citations,
            abstention_reason=None,
        )


def generate_cited_answer(
    question: str,
    chunks: Sequence[RetrievedChunk],
    *,
    min_rerank_score: float | None = None,
    client: ChatClientProtocol | None = None,
    model: str | None = None,
) -> GenerationResult:
    """Convenience function to run the confidence gate and generate a cited answer."""
    generator = AnswerGenerator(
        client=client,
        model=model,
        min_rerank_score=min_rerank_score,
    )
    return generator.generate(question, chunks, min_rerank_score=min_rerank_score)

