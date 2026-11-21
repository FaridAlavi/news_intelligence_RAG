"""Unit and live Ollama integration tests for Phase 3 Step 3 confidence gate & cited generation."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_news.generator import (  # noqa: E402
    ABSTENTION_MESSAGE,
    AnswerGenerator,
    generate_cited_answer,
)
from rag_news.query_parser import parse_query_filters  # noqa: E402
from rag_news.retrieval import retrieve_and_rerank  # noqa: E402
from rag_news.schemas import RetrievedChunk  # noqa: E402


class _SpyOllamaClient:
    """Fake Ollama client recording whether `chat()` was called."""

    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload
        self.call_count = 0

    def chat(self, **kwargs: object) -> dict[str, object]:
        self.call_count += 1
        return {"message": {"role": "assistant", "content": json.dumps(self.payload)}}


def _make_chunk(
    *,
    chunk_id: int,
    url: str,
    title: str,
    chunk_index: int = 0,
    body: str = "Sample passage text.",
    rerank_score: float | None = 4.5,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        article_id=chunk_id,
        url=url,
        title=title,
        published_at=date(2024, 6, 6),
        category="business",
        chunk_index=chunk_index,
        chunk_body=body,
        text=f"Title: {title} | Published: 2024-06-06 | Category: business\n\n{body}",
        cosine_similarity=0.75,
        rerank_score=rerank_score,
    )


def test_confidence_gate_abstains_without_calling_llm_on_empty_or_low_rerank_score() -> None:
    spy = _SpyOllamaClient({"abstained": False, "answer": "Should never be reached [1]."})
    gen = AnswerGenerator(client=spy, min_rerank_score=-1.0)

    # 1. Empty chunk list -> abstains before LLM call
    res_empty = gen.generate("What happened?", [])
    assert res_empty.abstained is True
    assert res_empty.abstention_reason == "no_matching_chunks"
    assert res_empty.answer == ABSTENTION_MESSAGE
    assert res_empty.citations == []
    assert spy.call_count == 0

    # 2. Low Cross-Encoder score (-4.2 < -1.0) -> abstains before LLM call
    low_chunk = _make_chunk(
        chunk_id=1,
        url="https://www.bbc.co.uk/news/articles/low",
        title="Unrelated Baguette Story",
        rerank_score=-4.2,
    )
    res_low = gen.generate("How do you bake sourdough bread?", [low_chunk])
    assert res_low.abstained is True
    assert res_low.abstention_reason == "low_rerank_score"
    assert res_low.citations == []
    assert spy.call_count == 0


def test_url_deduplication_and_sequential_citation_renumbering() -> None:
    # Two chunks share URL A (source [1]) and a third chunk has URL B (source [2]).
    # Fake LLM cites [2], [1, 99] -> should strip invalid 99 and renumber [2]->[1], [1]->[2]!
    chunks = [
        _make_chunk(
            chunk_id=10,
            url="https://www.bbc.co.uk/news/articles/ecb-a",
            title="ECB Cuts Rates",
            chunk_index=0,
            body="ECB lowered deposit rate to 3.75%.",
        ),
        _make_chunk(
            chunk_id=11,
            url="https://www.bbc.co.uk/news/articles/ecb-a",
            title="ECB Cuts Rates",
            chunk_index=1,
            body="It was the first rate cut since 2019.",
        ),
        _make_chunk(
            chunk_id=20,
            url="https://www.bbc.co.uk/news/articles/boe-b",
            title="Bank of England Holds Rates",
            chunk_index=0,
            body="The Bank of England held rates at 5.25%.",
        ),
    ]
    spy = _SpyOllamaClient(
        {
            "abstained": False,
            "answer": "The Bank of England kept rates at 5.25% [2], after the ECB cut to 3.75% [1, 99].",
        }
    )
    gen = AnswerGenerator(client=spy)
    result = gen.generate("What happened to interest rates?", chunks)

    assert result.abstained is False
    assert result.answer == "The Bank of England kept rates at 5.25% [1], after the ECB cut to 3.75% [2]."
    assert len(result.citations) == 2
    assert result.citations[0].id == 1
    assert result.citations[0].url == "https://www.bbc.co.uk/news/articles/boe-b"
    assert result.citations[1].id == 2
    assert result.citations[1].url == "https://www.bbc.co.uk/news/articles/ecb-a"


def test_evidence_quote_verification_autocorrects_misnumbered_source_id() -> None:
    chunks = [
        _make_chunk(
            chunk_id=1,
            url="https://www.bbc.co.uk/sport/football/articles/fifa-arg",
            title="Hugo Lloris on 2022 World Cup Final",
            body="France captain Hugo Lloris reflected on their 2022 World Cup final defeat by Argentina in Qatar.",
        ),
        _make_chunk(
            chunk_id=2,
            url="https://www.bbc.co.uk/sport/cricket/articles/t20-ind",
            title="T20 World Cup Final: India Beat South Africa",
            body="India surged back to beat South Africa in the T20 cricket World Cup final in Barbados.",
        ),
    ]
    # Simulate an LLM mistakenly writing source_id=2 while quoting source 1's Argentina text
    spy = _SpyOllamaClient(
        {
            "abstained": False,
            "evidence": [
                {
                    "source_id": 2,
                    "quote": "2022 World Cup final defeat by Argentina in Qatar",
                }
            ],
            "answer": "Argentina won the 2022 FIFA World Cup in Qatar [2].",
        }
    )
    gen = AnswerGenerator(client=spy)
    res = gen.generate("Who won the last FIFA world cup?", chunks)

    assert res.abstained is False
    assert res.answer == "Argentina won the 2022 FIFA World Cup in Qatar [1]."
    assert len(res.citations) == 1
    assert res.citations[0].url == "https://www.bbc.co.uk/sport/football/articles/fifa-arg"


def test_live_granite_generates_cited_answer_and_abstains_on_unanswerable_query() -> None:
    # 1. Answerable in-scope question
    q_in = "What did central banks announce about interest rates in June 2024?"
    qf_in = parse_query_filters(q_in, reference_date=date(2024, 8, 1))
    ret_in = retrieve_and_rerank(q_in, qf_in)
    gen_in = generate_cited_answer(q_in, ret_in.chunks)

    assert gen_in.abstained is False
    assert "3.75%" in gen_in.answer
    assert "[1]" in gen_in.answer
    assert len(gen_in.citations) >= 1
    assert gen_in.citations[0].id == 1
    assert gen_in.citations[0].url.startswith("https://www.bbc.")

    # 2. Disambiguated FIFA vs Cricket World Cup: never conflates T20 Cricket World Cup with FIFA
    q_fifa = "Who has won the last FIFA world cup?"
    qf_fifa = parse_query_filters(q_fifa, reference_date=date(2024, 8, 1))
    ret_fifa = retrieve_and_rerank(q_fifa, qf_fifa)
    assert all("/cricket/" not in c.url for c in ret_fifa.chunks)
    gen_fifa = generate_cited_answer(q_fifa, ret_fifa.chunks)
    if gen_fifa.abstained:
        assert gen_fifa.citations == []
    else:
        assert "Argentina" in gen_fifa.answer
        assert "India" not in gen_fifa.answer
        assert all("/cricket/" not in c.url for c in gen_fifa.citations)

    # 3. Paraphrased interest-rate query passes BAAI/bge-reranker-base gate and returns cited answer
    q_rate = "Interest rate direction of change"
    qf_rate = parse_query_filters(q_rate, reference_date=date(2024, 8, 1))
    ret_rate = retrieve_and_rerank(q_rate, qf_rate)
    gen_rate = generate_cited_answer(q_rate, ret_rate.chunks)
    assert gen_rate.abstained is False
    assert len(gen_rate.citations) >= 1
    assert all(c.category == "business" for c in gen_rate.citations)

    # 4. Out-of-scope question triggers abstention gate cleanly
    q_out = "What is the population of SpaceX's Mars colony in 2024?"
    qf_out = parse_query_filters(q_out, reference_date=date(2024, 8, 1))
    ret_out = retrieve_and_rerank(q_out, qf_out)
    gen_out = generate_cited_answer(q_out, ret_out.chunks)

    assert gen_out.abstained is True
    assert gen_out.citations == []

