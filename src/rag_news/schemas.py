"""Data schemas shared across ingestion, retrieval, and API layers."""

from __future__ import annotations

import calendar
from datetime import date
import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

_ISO_DATE_PREFIX_RE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})")

Category = Literal[
    "business",
    "technology",
    "politics",
    "sports",
    "world",
    "uk",
    "science_health",
    "culture",
    "other",
]

# Concrete topical categories eligible for SQL query pre-filtering (excludes catch-all 'other')
FilterCategory = Literal[
    "business",
    "technology",
    "politics",
    "sports",
    "world",
    "uk",
    "science_health",
    "culture",
]

ALL_CATEGORIES: tuple[Category, ...] = (
    "business",
    "technology",
    "politics",
    "sports",
    "world",
    "uk",
    "science_health",
    "culture",
    "other",
)


class CleanArticle(BaseModel):
    """Cleaned, deduplicated news article ready for chunking and database storage."""

    url: str = Field(..., description="Normalized canonical article URL")
    title: str = Field(..., min_length=1, description="Cleaned headline without branding suffixes")
    published_at: date = Field(..., description="Publication date (YYYY-MM-DD)")
    category: Category = Field(..., description="Normalized top-level category")
    raw_section: str = Field(default="", description="Original raw section label from dataset")
    description: str = Field(default="", description="Short article summary/standfirst if available")
    body: str = Field(..., min_length=1, description="Cleaned multi-paragraph article text")
    word_count: int = Field(..., ge=1, description="Word count of cleaned body")


class ArticleChunk(BaseModel):
    """Context-prefixed, token-bounded text chunk linked to its parent CleanArticle."""

    article_url: str = Field(..., description="Canonical URL of the parent CleanArticle")
    chunk_index: int = Field(..., ge=0, description="0-based position of chunk within the article")
    title: str = Field(..., min_length=1, description="Parent article headline")
    published_at: date = Field(..., description="Parent article publication date (YYYY-MM-DD)")
    category: Category = Field(..., description="Normalized parent article category")
    chunk_body: str = Field(..., min_length=1, description="Chunk body passage without metadata header")
    text: str = Field(..., min_length=1, description="Full context-prefixed text to embed and rerank")
    token_count: int = Field(..., ge=1, description="Token count of full `text` including special tokens")


class AppliedFilters(BaseModel):
    """Metadata filters applied during SQL + pgvector retrieval."""

    start_date: date | None = Field(default=None, description="Inclusive start date (YYYY-MM-DD)")
    end_date: date | None = Field(default=None, description="Inclusive end date (YYYY-MM-DD)")
    category: FilterCategory | None = Field(default=None, description="Optional category filter")


class QueryFilters(BaseModel):
    """Structured search intent extracted from a natural-language user question."""

    semantic_query: str = Field(
        ...,
        description="Concise semantic search query capturing key entities and concepts",
    )
    start_date: date | None = Field(
        default=None,
        description="Inclusive start date (YYYY-MM-DD) if the question constrains a time window, else null",
    )
    end_date: date | None = Field(
        default=None,
        description="Inclusive end date (YYYY-MM-DD) if the question constrains a time window, else null",
    )
    category: FilterCategory | None = Field(
        default=None,
        description="Single unambiguous news category if clearly applicable, else null",
    )

    @field_validator("start_date", "end_date", mode="before")
    @classmethod
    def _clamp_or_sanitize_llm_date(cls, value: object) -> date | None:
        """Clamp out-of-range LLM calendar days (e.g., '2025-02-29' -> 2025-02-28) and drop malformed strings."""
        if value is None or isinstance(value, date):
            return value
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned or cleaned.lower() in {"null", "none"}:
                return None
            match = _ISO_DATE_PREFIX_RE.match(cleaned)
            if match:
                year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
                if 1 <= year <= 9999 and 1 <= month <= 12:
                    max_day = calendar.monthrange(year, month)[1]
                    clamped_day = min(max(day, 1), max_day)
                    return date(year, month, clamped_day)
            return None
        return None

    @model_validator(mode="after")
    def _ensure_chronological_dates(self) -> QueryFilters:
        if self.start_date is not None and self.end_date is not None and self.start_date > self.end_date:
            self.start_date, self.end_date = self.end_date, self.start_date
        return self

    def to_applied_filters(self) -> AppliedFilters:
        """Return the SQL metadata filter portion without `semantic_query`."""
        return AppliedFilters(
            start_date=self.start_date,
            end_date=self.end_date,
            category=self.category,
        )


class RetrievedChunk(BaseModel):
    """Candidate chunk returned from pgvector Stage 1 and optionally scored by the Stage 2 reranker."""

    chunk_id: int = Field(..., description="Primary key in `chunks` table")
    article_id: int = Field(..., description="Primary key in `articles` table")
    url: str = Field(..., description="Canonical source article URL")
    title: str = Field(..., description="Cleaned source article headline")
    published_at: date = Field(..., description="Publication date (YYYY-MM-DD)")
    category: Category = Field(..., description="Normalized article category")
    chunk_index: int = Field(..., ge=0, description="0-based chunk index within the parent article")
    chunk_body: str = Field(..., description="Chunk passage text without the metadata header")
    text: str = Field(..., description="Header-prefixed chunk text used for embedding and reranking")
    cosine_similarity: float = Field(..., description="Stage 1 bi-encoder cosine similarity")
    rerank_score: float | None = Field(
        default=None,
        description="Stage 2 Cross-Encoder relevance logit score (None if reranking was skipped)",
    )


class RetrievalResult(BaseModel):
    """Output of the two-stage retrieval pipeline."""

    chunks: list[RetrievedChunk] = Field(default_factory=list, description="Final ranked chunks")
    applied_filters: AppliedFilters = Field(
        ...,
        description="Actual SQL metadata filters used during vector search",
    )
    candidate_count: int = Field(
        ...,
        ge=0,
        description="Number of Stage 1 pgvector candidates fetched prior to reranking",
    )
    relaxed_category_filter: bool = Field(
        default=False,
        description="True if an initial category filter returned 0 hits and was relaxed to category=None",
    )


class Citation(BaseModel):
    """Verifiable source article citation referenced inline as `[id]` in a generated answer."""

    id: int = Field(..., ge=1, description="1-based inline citation number")
    title: str = Field(..., description="Source article headline")
    published_at: date = Field(..., description="Publication date (YYYY-MM-DD)")
    category: Category = Field(..., description="Normalized article category")
    url: str = Field(..., description="Canonical source article URL")


class GenerationResult(BaseModel):
    """Output of the confidence gate and grounded LLM answer generator."""

    answer: str = Field(..., description="Grounded cited answer or explicit abstention message")
    abstained: bool = Field(..., description="True when evidence was insufficient to answer")
    citations: list[Citation] = Field(
        default_factory=list,
        description="Ordered source citations corresponding to inline [1], [2], ... markers",
    )
    abstention_reason: str | None = Field(
        default=None,
        description="Diagnostic code when abstained=True ('no_matching_chunks', 'low_rerank_score', 'llm_insufficient_evidence')",
    )


class QueryRequest(BaseModel):
    """Incoming user question payload for the RAG pipeline and `POST /query` endpoint."""

    question: str = Field(..., min_length=1, max_length=1000, description="Natural-language news question")
    reference_date: date | None = Field(
        default=None,
        description="Optional reference date (YYYY-MM-DD) for resolving relative phrases like 'last week'",
    )

    @field_validator("question")
    @classmethod
    def _strip_and_require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be blank or whitespace-only.")
        return cleaned


class HealthResponse(BaseModel):
    """Service readiness payload returned by `GET /health`."""

    status: Literal["ok", "degraded"] = Field(
        ...,
        description="'ok' when PostgreSQL and Ollama are both reachable, else 'degraded'",
    )
    database_connected: bool = Field(..., description="True when PostgreSQL + pgvector responded")
    ollama_reachable: bool = Field(..., description="True when the configured Ollama server responded")
    ollama_model: str = Field(..., description="Configured Ollama model tag")
    ollama_base_url: str = Field(..., description="Configured Ollama base URL")
    pgvector_version: str | None = Field(default=None, description="Installed pgvector extension version")
    article_count: int = Field(default=0, ge=0, description="Number of indexed articles in PostgreSQL")
    chunk_count: int = Field(default=0, ge=0, description="Number of indexed vector chunks in PostgreSQL")
    detail: str | None = Field(default=None, description="Optional diagnostic message if degraded")


class QueryResponse(BaseModel):
    """Structured end-to-end RAG response returned to CLI, Web UI, and REST API callers."""

    answer: str = Field(..., description="Grounded answer with inline [1], [2] citations or abstention message")
    abstained: bool = Field(..., description="True when indexed news lacked sufficient evidence")
    applied_filters: AppliedFilters = Field(
        ...,
        description="Metadata filters applied during database retrieval",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Verifiable source articles matching inline [n] markers",
    )
    abstention_reason: str | None = Field(
        default=None,
        description="Optional diagnostic reason when abstained=True",
    )
    latency_ms: float | None = Field(
        default=None,
        ge=0.0,
        description="End-to-end query execution latency in milliseconds",
    )


class RAGTrace(BaseModel):
    """Full execution trace bundling the public QueryResponse with intermediate retrieval artifacts."""

    question: str = Field(..., description="Original user question")
    extracted_filters: QueryFilters = Field(..., description="Structured output from Step 1 query parser")
    retrieval: RetrievalResult = Field(..., description="Stage 1 + Stage 2 retrieval output")
    response: QueryResponse = Field(..., description="Final cited answer or abstention payload")


BenchmarkGroup = Literal["time_category_bounded", "general_factual", "unanswerable"]


class BenchmarkQuestion(BaseModel):
    """Single ground-truth evaluation item for comparing Baseline Vector Search vs. Full RAG."""

    id: str = Field(..., min_length=1, description="Unique benchmark item identifier (e.g., 'tc_01')")
    group: BenchmarkGroup = Field(..., description="Evaluation slice category")
    question: str = Field(..., min_length=1, description="Natural-language question posed to the RAG pipeline")
    expected_abstain: bool = Field(
        default=False,
        description="True when the archive lacks evidence and the pipeline must abstain",
    )
    reference_answer: str = Field(
        ...,
        min_length=1,
        description="Human-verified ground-truth answer (or explanation of why the query is unanswerable)",
    )
    expected_urls: list[str] = Field(
        default_factory=list,
        description="Canonical BBC article URLs in PostgreSQL that directly support the answer",
    )
    expected_facts: list[str] = Field(
        default_factory=list,
        description="Key factual substrings/entities expected in a grounded answer",
    )
    expected_filters: AppliedFilters = Field(
        default_factory=AppliedFilters,
        description="Expected date window and/or category when constrained by the question",
    )

    @model_validator(mode="after")
    def _validate_abstention_consistency(self) -> BenchmarkQuestion:
        if self.expected_abstain:
            if self.expected_urls:
                raise ValueError(f"Unanswerable benchmark item '{self.id}' must have empty expected_urls.")
            if self.group != "unanswerable":
                raise ValueError(f"Item '{self.id}' with expected_abstain=True must belong to group='unanswerable'.")
        else:
            if not self.expected_urls:
                raise ValueError(f"Answerable benchmark item '{self.id}' must list at least one expected_url.")
            if self.group == "unanswerable":
                raise ValueError(f"Answerable item '{self.id}' cannot belong to group='unanswerable'.")
        return self


class BenchmarkDataset(BaseModel):
    """Versioned collection of ground-truth benchmark questions."""

    name: str = Field(..., min_length=1, description="Benchmark dataset title")
    corpus_window: str = Field(..., min_length=1, description="Indexed news coverage window")
    questions: list[BenchmarkQuestion] = Field(..., min_length=1, description="Ordered benchmark items")

    @model_validator(mode="after")
    def _ensure_unique_ids(self) -> BenchmarkDataset:
        seen: set[str] = set()
        for item in self.questions:
            if item.id in seen:
                raise ValueError(f"Duplicate benchmark question id: '{item.id}'")
            seen.add(item.id)
        return self







