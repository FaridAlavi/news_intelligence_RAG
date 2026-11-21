"""Phase 3 Step 4: End-to-end RAG pipeline orchestrating filter parsing, retrieval, reranking, and generation."""

from __future__ import annotations

import time
from datetime import date
from functools import lru_cache

from rag_news.embeddings import EmbeddingService, get_embedding_service
from rag_news.generator import AnswerGenerator
from rag_news.query_parser import QueryParser
from rag_news.retrieval import (
    DEFAULT_CANDIDATE_TOP_K,
    DEFAULT_FINAL_TOP_K,
    RerankerService,
    get_reranker_service,
    retrieve_and_rerank,
)
from rag_news.schemas import QueryFilters, QueryResponse, RAGTrace


class RAGPipeline:
    """End-to-end News Intelligence RAG pipeline with toggleable filtering and reranking."""

    def __init__(
        self,
        *,
        query_parser: QueryParser | None = None,
        embedder: EmbeddingService | None = None,
        reranker: RerankerService | None = None,
        generator: AnswerGenerator | None = None,
        database_url: str | None = None,
    ) -> None:
        self.query_parser = query_parser or QueryParser()
        self.embedder = embedder or get_embedding_service()
        self.reranker = reranker or get_reranker_service()
        self.generator = generator or AnswerGenerator()
        self.database_url = database_url

    def query_with_trace(
        self,
        question: str,
        *,
        reference_date: date | None = None,
        use_filter_extraction: bool = True,
        use_reranker: bool = True,
        candidate_top_k: int = DEFAULT_CANDIDATE_TOP_K,
        final_top_k: int = DEFAULT_FINAL_TOP_K,
        min_rerank_score: float | None = None,
    ) -> RAGTrace:
        """Execute the RAG workflow and return both the final `QueryResponse` and intermediate trace."""
        t0 = time.perf_counter()
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question must not be empty.")

        # Step 1: Extract structured date/category filters (or bypass in baseline vector-only mode)
        if use_filter_extraction:
            extracted_filters = self.query_parser.parse(
                cleaned_question,
                reference_date=reference_date,
            )
        else:
            extracted_filters = QueryFilters(
                semantic_query=cleaned_question,
                start_date=None,
                end_date=None,
                category=None,
            )

        # Step 2: SQL-filtered pgvector search -> optional Cross-Encoder reranking
        effective_candidate_k = candidate_top_k if use_reranker else final_top_k
        retrieval = retrieve_and_rerank(
            cleaned_question,
            extracted_filters,
            candidate_top_k=effective_candidate_k,
            final_top_k=final_top_k,
            use_reranker=use_reranker,
            embedder=self.embedder,
            reranker=self.reranker if use_reranker else None,
            database_url=self.database_url,
        )

        # Step 3: Confidence gate + grounded cited answer generation
        generation = self.generator.generate(
            cleaned_question,
            retrieval.chunks,
            min_rerank_score=min_rerank_score,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        response = QueryResponse(
            answer=generation.answer,
            abstained=generation.abstained,
            applied_filters=retrieval.applied_filters,
            citations=generation.citations,
            abstention_reason=generation.abstention_reason,
            latency_ms=elapsed_ms,
        )

        return RAGTrace(
            question=cleaned_question,
            extracted_filters=extracted_filters,
            retrieval=retrieval,
            response=response,
        )

    def answer(
        self,
        question: str,
        *,
        reference_date: date | None = None,
        use_filter_extraction: bool = True,
        use_reranker: bool = True,
        candidate_top_k: int = DEFAULT_CANDIDATE_TOP_K,
        final_top_k: int = DEFAULT_FINAL_TOP_K,
        min_rerank_score: float | None = None,
    ) -> QueryResponse:
        """Execute the full RAG workflow and return the public `QueryResponse`."""
        trace = self.query_with_trace(
            question,
            reference_date=reference_date,
            use_filter_extraction=use_filter_extraction,
            use_reranker=use_reranker,
            candidate_top_k=candidate_top_k,
            final_top_k=final_top_k,
            min_rerank_score=min_rerank_score,
        )
        return trace.response


@lru_cache(maxsize=1)
def get_rag_pipeline() -> RAGPipeline:
    """Return a cached singleton `RAGPipeline` with warm embedding and reranker models."""
    return RAGPipeline()


def answer_question(
    question: str,
    *,
    reference_date: date | None = None,
    use_filter_extraction: bool = True,
    use_reranker: bool = True,
) -> QueryResponse:
    """Convenience entry point to answer a user question using the singleton RAGPipeline."""
    pipeline = get_rag_pipeline()
    return pipeline.answer(
        question,
        reference_date=reference_date,
        use_filter_extraction=use_filter_extraction,
        use_reranker=use_reranker,
    )

