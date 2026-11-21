"""Phase 3 Step 1: Structured natural-language query filter extraction via Ollama + Pydantic."""

from __future__ import annotations

import calendar
from datetime import date
import re
from typing import Protocol

import ollama

from rag_news.llm import get_ollama_client, get_ollama_model
from rag_news.schemas import QueryFilters

_MONTH_NUMBERS: dict[str, int] = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}
_MONTH_PATTERN = "|".join(_MONTH_NUMBERS.keys())
_DMY_RE = re.compile(
    rf"\b(?<!since\s)(?<!after\s)(?<!before\s)(?<!until\s)(\d{{1,2}})\s+({_MONTH_PATTERN})\s+((?:19|20)\d{{2}})\b",
    re.IGNORECASE,
)
_MDY_RE = re.compile(
    rf"\b(?<!since\s)(?<!after\s)(?<!before\s)(?<!until\s)({_MONTH_PATTERN})\s+(\d{{1,2}}),?\s+((?:19|20)\d{{2}})\b",
    re.IGNORECASE,
)
_MY_RE = re.compile(
    rf"\b({_MONTH_PATTERN})\s+((?:19|20)\d{{2}})\b",
    re.IGNORECASE,
)
_OPEN_ENDED_PREP_RE = re.compile(
    rf"\b(?:since|after|before|until|prior\s+to|from)\s+(?:\d{{1,2}}\s+)?(?:{_MONTH_PATTERN})\b",
    re.IGNORECASE,
)

_SYSTEM_PROMPT_TEMPLATE = """\
You are a precise search query parser for a BBC News retrieval database.
Today's reference date is {reference_date}.

Convert the user's question into a JSON object with four fields:
1. "semantic_query": A concise search phrase capturing ONLY the core entities, events, and subject concepts (strip conversational or meta-archive wrappers like "Is there any news about", "Tell me about", "articles/stories/news on").
2. "start_date": Inclusive ISO date "YYYY-MM-DD" if the user explicitly specifies a date, month, or relative time window; otherwise null.
3. "end_date": Inclusive ISO date "YYYY-MM-DD" if the user explicitly specifies a date, month, or relative time window; otherwise null.
4. "category": One of ["business", "technology", "politics", "sports", "world", "uk", "science_health", "culture"] ONLY when the topic clearly and unambiguously fits a single category below; otherwise null.

DATE RULES:
- Any explicit Month + Year phrase ALWAYS sets start_date and end_date to that full calendar month, even if an event name also appears in the question (e.g., "in May 2024" -> "2024-05-01" to "2024-05-31"; "in June 2024" -> "2024-06-01" to "2024-06-30"; "July 2024" -> "2024-07-01" to "2024-07-31"; "November 2024" -> "2024-11-01" to "2024-11-30").
- Exact day (e.g., "on 5 July 2024" -> "2024-07-05" to "2024-07-05").
- If asked for a specific month and year, start_date is the first day of that month and end_date is the last day of that month.
- Relative expressions ("yesterday", "last week", "this month") -> resolve relative to {reference_date}.
- Year-only tournament names WITHOUT a month name (such as "Euro 2024" or "Paris 2024" alone) are proper nouns, NOT date constraints—leave start_date and end_date as null when no month, day, or relative time phrase is present.
- If no time period is mentioned, set both start_date and end_date to null.

CATEGORY DEFINITIONS (set to null whenever uncertain or cross-cutting):
- "business": central banks, interest rates, inflation, GDP, economy, companies, earnings, financial markets, retail, employment, trade.
- "technology": artificial intelligence, software, semiconductors, cybersecurity, tech firms, smartphones, social media platforms.
- "politics": elections, voting, parliament, prime minister/president campaigns, political parties, cabinet ministers, legislation.
- "sports": football, Euro 2024, Olympics, Wimbledon, tennis, cricket, Formula 1, rugby, golf, matches, tournaments, athletes.
- "science_health": medical studies, NHS/hospitals, diseases, pharmaceuticals, space/astronomy (NASA, Boeing Starliner), climate/environment.
- "culture": music, Glastonbury, film, television, theatre, books, art, awards, celebrities.
- "uk" or "world": ONLY select "uk" or "world" if the user explicitly asks broadly for domestic UK news or general international news without a specific topic above. Do NOT use "uk" or "world" for topic-specific queries (e.g., UK election -> "politics"; ECB rate cut -> "business").
- When in doubt, set "category" to null so relevant articles are not filtered out.\
"""


class ChatClientProtocol(Protocol):
    """Minimal protocol satisfied by `ollama.Client` and lightweight unit-test fakes."""

    def chat(self, **kwargs: object) -> object: ...


class QueryParser:
    """Extracts structured date/category SQL filters and a clean semantic query via Ollama."""

    def __init__(
        self,
        *,
        client: ChatClientProtocol | None = None,
        model: str | None = None,
    ) -> None:
        self.client: ChatClientProtocol = client or get_ollama_client()
        self.model = get_ollama_model(model)
        self._json_schema = QueryFilters.model_json_schema()

    def parse(
        self,
        question: str,
        *,
        reference_date: date | None = None,
    ) -> QueryFilters:
        """Parse a natural-language question into validated `QueryFilters`."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question must not be empty.")

        ref_date = (reference_date or date.today()).isoformat()
        system_prompt = _SYSTEM_PROMPT_TEMPLATE.format(reference_date=ref_date)

        response = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": cleaned_question},
            ],
            format=self._json_schema,
            stream=False,
            think=False,
            options={"temperature": 0.0},
        )

        raw_json = _extract_message_content(response)
        try:
            parsed = QueryFilters.model_validate_json(raw_json)
        except Exception:
            parsed = QueryFilters(semantic_query=cleaned_question)

        # Fallback if the LLM ever returned whitespace for `semantic_query`
        if not parsed.semantic_query.strip():
            parsed = parsed.model_copy(update={"semantic_query": cleaned_question})
        else:
            parsed = parsed.model_copy(update={"semantic_query": parsed.semantic_query.strip()})

        # Deterministic guard: if a small local LLM left dates null despite an explicit
        # unambiguous calendar day or Month + Year phrase (e.g., "in June 2024"), fill it in.
        if parsed.start_date is None and parsed.end_date is None:
            inferred_bounds = _infer_explicit_calendar_bounds(cleaned_question)
            if inferred_bounds is not None:
                parsed = parsed.model_copy(
                    update={
                        "start_date": inferred_bounds[0],
                        "end_date": inferred_bounds[1],
                    }
                )

        return parsed


def _infer_explicit_calendar_bounds(question: str) -> tuple[date, date] | None:
    """Extract deterministic `(start_date, end_date)` from a single explicit Day+Month+Year or Month+Year."""
    if _OPEN_ENDED_PREP_RE.search(question):
        return None

    exact_dates: set[date] = set()
    for day_s, month_s, year_s in _DMY_RE.findall(question):
        try:
            exact_dates.add(date(int(year_s), _MONTH_NUMBERS[month_s.lower()], int(day_s)))
        except ValueError:
            pass
    for month_s, day_s, year_s in _MDY_RE.findall(question):
        try:
            exact_dates.add(date(int(year_s), _MONTH_NUMBERS[month_s.lower()], int(day_s)))
        except ValueError:
            pass
    if len(exact_dates) == 1:
        only_day = next(iter(exact_dates))
        return only_day, only_day
    if len(exact_dates) > 1:
        return None

    months: set[tuple[int, int]] = {
        (int(year_s), _MONTH_NUMBERS[month_s.lower()])
        for month_s, year_s in _MY_RE.findall(question)
    }
    if len(months) == 1:
        year, month = next(iter(months))
        last_day = calendar.monthrange(year, month)[1]
        return date(year, month, 1), date(year, month, last_day)
    return None


def _extract_message_content(response: object) -> str:
    """Support both `ollama.ChatResponse` objects and plain dict responses."""
    if isinstance(response, ollama.ChatResponse):
        return response.message.content or ""
    if isinstance(response, dict):
        msg = response.get("message") or {}
        if isinstance(msg, dict):
            return str(msg.get("content") or "")
    msg_attr = getattr(response, "message", None)
    if msg_attr is not None:
        return str(getattr(msg_attr, "content", "") or "")
    raise TypeError(f"Unexpected response object from Ollama client: {type(response)!r}")


def parse_query_filters(
    question: str,
    *,
    reference_date: date | None = None,
    client: ChatClientProtocol | None = None,
    model: str | None = None,
) -> QueryFilters:
    """Convenience function to parse a user question into `QueryFilters`."""
    parser = QueryParser(client=client, model=model)
    return parser.parse(question, reference_date=reference_date)

