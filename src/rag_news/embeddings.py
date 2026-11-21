"""Local dense text embedding service backed by BAAI/bge-small-en-v1.5."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from rag_news.chunking import DEFAULT_EMBEDDING_MODEL
from rag_news.db import EMBEDDING_DIM

# Official BAAI asymmetric retrieval instruction for short query -> passage search on BGE v1.5
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
DEFAULT_BATCH_SIZE = 128


class EmbeddingService:
    """Wraps SentenceTransformer to produce L2-normalized float32 embeddings for chunks and queries."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)

        get_dim = getattr(
            self.model,
            "get_embedding_dimension",
            self.model.get_sentence_embedding_dimension,
        )
        dim = get_dim()
        if dim != EMBEDDING_DIM:
            raise ValueError(
                f"Model '{model_name}' produces {dim}-dim vectors, "
                f"but database schema expects EMBEDDING_DIM={EMBEDDING_DIM}."
            )
        self.embedding_dim: int = dim
        self._is_bge_model = "bge" in model_name.lower()

    @property
    def device(self) -> str:
        """Device string where the embedding model resides (e.g., 'cuda:0' or 'cpu')."""
        return str(self.model.device)

    def embed_passages(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode document chunks (without query prefix) into an (N, 384) float32 unit-norm matrix."""
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        vectors = self.model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress_bar,
        )
        return np.asarray(vectors, dtype=np.float32)

    def format_query(self, query: str) -> str:
        """Apply BAAI's asymmetric retrieval instruction prefix for BGE models."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query text must not be empty.")
        if self._is_bge_model and not cleaned.startswith(BGE_QUERY_INSTRUCTION):
            return f"{BGE_QUERY_INSTRUCTION}{cleaned}"
        return cleaned

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single user search query into a 1D (384,) float32 unit-norm vector."""
        formatted = self.format_query(query)
        vector = self.model.encode(
            formatted,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vector, dtype=np.float32)


@lru_cache(maxsize=2)
def get_embedding_service(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    device: str | None = None,
) -> EmbeddingService:
    """Return a cached singleton EmbeddingService so model weights load only once per process."""
    return EmbeddingService(model_name=model_name, device=device)

