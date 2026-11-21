"""Phase 3 Step 2: Two-stage retrieval (SQL-filtered pgvector HNSW top-20 + Cross-Encoder top-5 reranker)."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
import os
import re

import numpy as np
from sentence_transformers import CrossEncoder
import torch

from rag_news.db import get_connection
from rag_news.embeddings import EmbeddingService, get_embedding_service
from rag_news.schemas import (
    AppliedFilters,
    QueryFilters,
    RetrievalResult,
    RetrievedChunk,
)

DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"
DEFAULT_CANDIDATE_TOP_K = 20
DEFAULT_FINAL_TOP_K = 5
DEFAULT_CATEGORY_RELAX_THRESHOLD = 0.0

_ALNUM_NORM_RE = re.compile(r"[^a-z0-9]+")


def get_reranker_model(override: str | None = None) -> str:
    """Resolve the Cross-Encoder model name from explicit override or RERANKER_MODEL env var."""
    if override and override.strip():
        return override.strip()
    env_model = os.getenv("RERANKER_MODEL", "").strip()
    return env_model or DEFAULT_RERANKER_MODEL


class RerankerService:
    """Wraps a Cross-Encoder model to re-score (question, chunk.text) candidate pairs."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
    ) -> None:
        resolved_model = get_reranker_model(model_name)
        self.model_name = resolved_model
        # Force Identity() so checkpoints like BAAI/bge-reranker-base (which configure Sigmoid()
        # by default) emit un-squashed raw logits centered at 0.0 for consistent thresholding.
        self.model = CrossEncoder(
            resolved_model,
            device=device,
            activation_fn=torch.nn.Identity(),
        )

    @property
    def device(self) -> str:
        """Device string where the Cross-Encoder model resides."""
        return str(self.model.device)

    def rerank(
        self,
        question: str,
        candidates: Sequence[RetrievedChunk],
        *,
        semantic_query: str | None = None,
        top_k: int = DEFAULT_FINAL_TOP_K,
    ) -> list[RetrievedChunk]:
        """Score candidates against `question` (and `semantic_query` if distinct) to handle both factual and meta-queries."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question must not be empty.")
        if not candidates or top_k <= 0:
            return []

        cleaned_sem = (semantic_query or "").strip()
        norm_q = _ALNUM_NORM_RE.sub(" ", cleaned_question.lower()).strip()
        norm_sem = _ALNUM_NORM_RE.sub(" ", cleaned_sem.lower()).strip()
        use_dual_query = bool(norm_sem) and norm_sem != norm_q

        if use_dual_query:
            n = len(candidates)
            combined_pairs = [(cleaned_question, c.text) for c in candidates] + [
                (cleaned_sem, c.text) for c in candidates
            ]
            all_scores = np.asarray(self.model.predict(combined_pairs, show_progress_bar=False), dtype=np.float32)
            raw_scores = np.maximum(all_scores[:n], all_scores[n:])
        else:
            pairs = [(cleaned_question, chunk.text) for chunk in candidates]
            raw_scores = np.asarray(self.model.predict(pairs, show_progress_bar=False), dtype=np.float32)

        scored = [
            chunk.model_copy(update={"rerank_score": float(score)})
            for chunk, score in zip(candidates, raw_scores, strict=True)
        ]
        scored.sort(
            key=lambda c: (
                c.rerank_score if c.rerank_score is not None else float("-inf"),
                c.cosine_similarity,
            ),
            reverse=True,
        )
        return scored[:top_k]


@lru_cache(maxsize=2)
def get_reranker_service(
    model_name: str | None = None,
    device: str | None = None,
) -> RerankerService:
    """Return a cached singleton RerankerService so model weights load only once per process."""
    return RerankerService(model_name=get_reranker_model(model_name), device=device)


def vector_search_chunks(
    semantic_query: str,
    *,
    filters: AppliedFilters | None = None,
    top_k: int = DEFAULT_CANDIDATE_TOP_K,
    embedder: EmbeddingService | None = None,
    database_url: str | None = None,
) -> list[RetrievedChunk]:
    """Stage 1: Embed `semantic_query` and run metadata-filtered pgvector HNSW cosine search."""
    if top_k <= 0:
        return []

    embedding_service = embedder or get_embedding_service()
    query_vec = embedding_service.embed_query(semantic_query)

    where_clauses: list[str] = []
    filter_params: list[object] = []

    if filters is not None:
        if filters.start_date is not None:
            where_clauses.append("a.published_at >= %s")
            filter_params.append(filters.start_date)
        if filters.end_date is not None:
            where_clauses.append("a.published_at <= %s")
            filter_params.append(filters.end_date)
        if filters.category is not None:
            where_clauses.append("a.category = %s")
            filter_params.append(filters.category)

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    sql = f"""
    SELECT
        c.id AS chunk_id,
        c.article_id,
        a.url,
        a.title,
        a.published_at,
        a.category,
        c.chunk_index,
        c.chunk_body,
        c.text,
        1.0 - (c.embedding <=> %s) AS cosine_similarity
    FROM chunks c
    JOIN articles a ON a.id = c.article_id
    {where_sql}
    ORDER BY c.embedding <=> %s
    LIMIT %s;
    """

    with get_connection(database_url, register_pgvector=True) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, [query_vec, *filter_params, query_vec, top_k])
            rows = cur.fetchall()

    return [RetrievedChunk.model_validate(row) for row in rows]


def retrieve_and_rerank(
    question: str,
    filters: QueryFilters,
    *,
    candidate_top_k: int = DEFAULT_CANDIDATE_TOP_K,
    final_top_k: int = DEFAULT_FINAL_TOP_K,
    use_reranker: bool = True,
    relax_category_on_empty: bool = True,
    category_relax_threshold: float = DEFAULT_CATEGORY_RELAX_THRESHOLD,
    embedder: EmbeddingService | None = None,
    reranker: RerankerService | None = None,
    database_url: str | None = None,
) -> RetrievalResult:
    """Run Stage 1 filtered pgvector retrieval followed by Stage 2 Cross-Encoder reranking."""
    applied = filters.to_applied_filters()
    relaxed_category = False

    candidates = vector_search_chunks(
        filters.semantic_query,
        filters=applied,
        top_k=candidate_top_k,
        embedder=embedder,
        database_url=database_url,
    )

    # If a narrow LLM-inferred category returned 0 hits, retry keeping any date bounds intact
    if not candidates and relax_category_on_empty and applied.category is not None:
        applied = applied.model_copy(update={"category": None})
        relaxed_category = True
        candidates = vector_search_chunks(
            filters.semantic_query,
            filters=applied,
            top_k=candidate_top_k,
            embedder=embedder,
            database_url=database_url,
        )

    if not candidates:
        return RetrievalResult(
            chunks=[],
            applied_filters=applied,
            candidate_count=0,
            relaxed_category_filter=relaxed_category,
        )

    if use_reranker:
        reranker_service = reranker or get_reranker_service()
        final_chunks = reranker_service.rerank(
            question,
            candidates,
            semantic_query=filters.semantic_query,
            top_k=final_top_k,
        )

        # Editorial taxonomy fallback: if an LLM-inferred category yielded no relevant passage
        # (e.g. BBC filed US legal news under 'world' rather than 'politics'), retry without
        # category while strictly preserving start_date and end_date.
        top_score = final_chunks[0].rerank_score if final_chunks else None
        if (
            not relaxed_category
            and relax_category_on_empty
            and applied.category is not None
            and top_score is not None
            and top_score < category_relax_threshold
        ):
            broader_filters = applied.model_copy(update={"category": None})
            broader_candidates = vector_search_chunks(
                filters.semantic_query,
                filters=broader_filters,
                top_k=candidate_top_k,
                embedder=embedder,
                database_url=database_url,
            )
            if broader_candidates:
                broader_ranked = reranker_service.rerank(
                    question,
                    broader_candidates,
                    semantic_query=filters.semantic_query,
                    top_k=final_top_k,
                )
                broader_top = broader_ranked[0].rerank_score if broader_ranked else None
                if broader_top is not None and broader_top >= category_relax_threshold:
                    applied = broader_filters
                    candidates = broader_candidates
                    final_chunks = broader_ranked
                    relaxed_category = True
    else:
        final_chunks = list(candidates[:final_top_k])

    return RetrievalResult(
        chunks=final_chunks,
        applied_filters=applied,
        candidate_count=len(candidates),
        relaxed_category_filter=relaxed_category,
    )

