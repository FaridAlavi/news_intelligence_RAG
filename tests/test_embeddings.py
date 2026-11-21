"""Tests for the BAAI/bge-small-en-v1.5 EmbeddingService."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_news.db import EMBEDDING_DIM  # noqa: E402
from rag_news.embeddings import BGE_QUERY_INSTRUCTION, get_embedding_service  # noqa: E402


def test_embed_passages_shape_dtype_and_unit_norm() -> None:
    embedder = get_embedding_service()
    passages = [
        "Title: ECB Cuts Interest Rates | Published: 2024-06-06 | Category: business\n\n"
        "The European Central Bank lowered its key deposit rate by 25 basis points to 3.75%.",
        "Title: England Win Euro Opener | Published: 2024-06-16 | Category: sports\n\n"
        "Jude Bellingham scored a first-half header as England beat Serbia 1-0 in Gelsenkirchen.",
    ]

    matrix = embedder.embed_passages(passages)
    assert matrix.shape == (2, EMBEDDING_DIM)
    assert matrix.dtype == np.float32

    norms = np.linalg.norm(matrix, axis=1)
    np.testing.assert_allclose(norms, np.ones(2, dtype=np.float32), atol=1e-5)


def test_embed_query_applies_bge_prefix_and_ranks_semantically_matching_chunk_first() -> None:
    embedder = get_embedding_service()
    query = "What happened to European borrowing costs and central bank rates?"
    assert embedder.format_query(query).startswith(BGE_QUERY_INSTRUCTION)

    q_vec = embedder.embed_query(query)
    assert q_vec.shape == (EMBEDDING_DIM,)
    assert q_vec.dtype == np.float32
    assert float(np.linalg.norm(q_vec)) == pytest.approx(1.0, abs=1e-5)

    passages = [
        "Title: ECB Cuts Interest Rates | Published: 2024-06-06 | Category: business\n\n"
        "Policymakers in Frankfurt reduced benchmark interest rates for the first time in five years.",
        "Title: England Win Euro Opener | Published: 2024-06-16 | Category: sports\n\n"
        "England secured three points in their opening European Championship group match.",
        "Title: Glastonbury Line-Up Announced | Published: 2024-05-15 | Category: culture\n\n"
        "Organisers revealed the full stage schedule for this summer's music festival in Somerset.",
    ]
    p_vecs = embedder.embed_passages(passages)

    # Since vectors are L2-normalized, dot product equals cosine similarity
    similarities = p_vecs @ q_vec
    assert int(np.argmax(similarities)) == 0
    assert similarities[0] > similarities[1] + 0.10
    assert similarities[0] > similarities[2] + 0.10


def test_empty_passages_and_blank_query_edge_cases() -> None:
    embedder = get_embedding_service()

    empty = embedder.embed_passages([])
    assert empty.shape == (0, EMBEDDING_DIM)
    assert empty.dtype == np.float32

    with pytest.raises(ValueError, match="must not be empty"):
        embedder.embed_query("   ")


