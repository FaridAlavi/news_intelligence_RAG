"""Context-prefixed, sentence- and paragraph-aware overlapping text chunker."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Iterable

from tokenizers import Tokenizer

from rag_news.schemas import ArticleChunk, CleanArticle

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_MAX_CHUNK_TOKENS = 450
DEFAULT_OVERLAP_TOKENS = 60

TokenCounter = Callable[[str], int]

# Split after sentence-ending punctuation followed by whitespace, avoiding common titles/initials
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\bMr)(?<!\bMs)(?<!\bDr)(?<!\bSt)(?<!\bvs)(?<!\bJr)(?<!\bSr)"
    r"(?<!\bMrs)(?<!\bProf)"
    r"(?<=[.!?])\s+(?=[\"'“‘(\[]?[A-Z0-9])"
)
_WORD_OR_PUNCT_RE = re.compile(r"\w+|[^\w\s]")


@dataclass(frozen=True)
class _SentenceUnit:
    """Atomic sentence unit annotated with its source paragraph index."""

    text: str
    paragraph_idx: int


def regex_token_counter(text: str) -> int:
    """Fast offline subword approximation (+2 for [CLS]/[SEP]), useful for unit tests."""
    if not text:
        return 2
    return len(_WORD_OR_PUNCT_RE.findall(text)) + 2


@lru_cache(maxsize=4)
def get_bge_token_counter(model_name: str = DEFAULT_EMBEDDING_MODEL) -> TokenCounter:
    """Load the exact Hugging Face WordPiece tokenizer with truncation disabled."""
    tokenizer = Tokenizer.from_pretrained(model_name)
    tokenizer.no_truncation()

    def _count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=True).ids)

    return _count


def format_chunk_header(article: CleanArticle) -> str:
    """Build the contextual metadata header prepended to every chunk of an article."""
    return (
        f"Title: {article.title} | "
        f"Published: {article.published_at.isoformat()} | "
        f"Category: {article.category}"
    )


def _join_units(units: list[_SentenceUnit]) -> str:
    """Reassemble sentence units preserving `\\n\\n` between paragraphs and spaces within them."""
    if not units:
        return ""
    parts: list[str] = [units[0].text]
    for prev, curr in zip(units, units[1:]):
        sep = "\n\n" if curr.paragraph_idx != prev.paragraph_idx else " "
        parts.append(sep)
        parts.append(curr.text)
    return "".join(parts)


def _split_oversized_sentence(
    sentence: str,
    paragraph_idx: int,
    header: str,
    max_chunk_tokens: int,
    count_tokens: TokenCounter,
) -> list[_SentenceUnit]:
    """Word-level fallback if a single run-on sentence exceeds the entire chunk token budget."""
    words = sentence.split()
    sub_units: list[_SentenceUnit] = []
    current_words: list[str] = []

    for word in words:
        candidate = " ".join([*current_words, word])
        if current_words and count_tokens(f"{header}\n\n{candidate}") > max_chunk_tokens:
            sub_units.append(_SentenceUnit(text=" ".join(current_words), paragraph_idx=paragraph_idx))
            current_words = [word]
        else:
            current_words.append(word)

    if current_words:
        sub_units.append(_SentenceUnit(text=" ".join(current_words), paragraph_idx=paragraph_idx))

    return sub_units


def _extract_sentence_units(
    body: str,
    header: str,
    max_chunk_tokens: int,
    count_tokens: TokenCounter,
) -> list[_SentenceUnit]:
    """Split multi-paragraph article text into sentence units guaranteed to fit inside a chunk."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", body.strip()) if p.strip()]
    units: list[_SentenceUnit] = []

    for p_idx, para in enumerate(paragraphs):
        raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
        for sent in raw_sentences:
            if count_tokens(f"{header}\n\n{sent}") <= max_chunk_tokens:
                units.append(_SentenceUnit(text=sent, paragraph_idx=p_idx))
            else:
                units.extend(
                    _split_oversized_sentence(sent, p_idx, header, max_chunk_tokens, count_tokens)
                )

    return units


def chunk_article(
    article: CleanArticle,
    max_chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    count_tokens: TokenCounter | None = None,
) -> list[ArticleChunk]:
    """Split a CleanArticle into overlapping, header-prefixed chunks bounded by `max_chunk_tokens`."""
    if overlap_tokens < 0 or overlap_tokens >= max_chunk_tokens:
        raise ValueError("`overlap_tokens` must satisfy 0 <= overlap_tokens < max_chunk_tokens.")

    token_fn = count_tokens or get_bge_token_counter()
    header = format_chunk_header(article)

    header_tokens = token_fn(f"{header}\n\n")
    if header_tokens >= max_chunk_tokens - 16:
        raise ValueError(
            f"Metadata header ({header_tokens} tokens) leaves insufficient space for max_chunk_tokens={max_chunk_tokens}."
        )

    # Fast path: entire article + header already fits in a single chunk
    full_text = f"{header}\n\n{article.body.strip()}"
    full_tokens = token_fn(full_text)
    if full_tokens <= max_chunk_tokens:
        return [
            ArticleChunk(
                article_url=article.url,
                chunk_index=0,
                title=article.title,
                published_at=article.published_at,
                category=article.category,
                chunk_body=article.body.strip(),
                text=full_text,
                token_count=full_tokens,
            )
        ]

    units = _extract_sentence_units(article.body, header, max_chunk_tokens, token_fn)
    chunks: list[ArticleChunk] = []
    n_units = len(units)
    start_idx = 0

    while start_idx < n_units:
        end_idx = start_idx + 1
        while end_idx < n_units:
            candidate_body = _join_units(units[start_idx : end_idx + 1])
            if token_fn(f"{header}\n\n{candidate_body}") > max_chunk_tokens:
                break
            end_idx += 1

        chunk_body = _join_units(units[start_idx:end_idx])
        chunk_text = f"{header}\n\n{chunk_body}"
        chunk_tokens = token_fn(chunk_text)

        chunks.append(
            ArticleChunk(
                article_url=article.url,
                chunk_index=len(chunks),
                title=article.title,
                published_at=article.published_at,
                category=article.category,
                chunk_body=chunk_body,
                text=chunk_text,
                token_count=chunk_tokens,
            )
        )

        # Reached the end of the article—stop so we don't emit a redundant overlap-only tail
        if end_idx >= n_units:
            break

        # Walk backward from `end_idx` to carry trailing complete sentences up to `overlap_tokens`
        overlap_start = end_idx
        if overlap_tokens > 0:
            while overlap_start > start_idx + 1:
                candidate_overlap = _join_units(units[overlap_start - 1 : end_idx])
                # Subtract the two [CLS]/[SEP] special tokens when measuring body-only overlap
                overlap_len = max(0, token_fn(candidate_overlap) - 2)
                if overlap_len > overlap_tokens:
                    break
                overlap_start -= 1

        # Guarantee forward progress of at least 1 sentence unit
        start_idx = max(start_idx + 1, overlap_start)

    return chunks


def chunk_articles(
    articles: Iterable[CleanArticle],
    max_chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    count_tokens: TokenCounter | None = None,
) -> list[ArticleChunk]:
    """Chunk an iterable of CleanArticles in order."""
    token_fn = count_tokens or get_bge_token_counter()
    all_chunks: list[ArticleChunk] = []
    for article in articles:
        all_chunks.extend(
            chunk_article(
                article,
                max_chunk_tokens=max_chunk_tokens,
                overlap_tokens=overlap_tokens,
                count_tokens=token_fn,
            )
        )
    return all_chunks


