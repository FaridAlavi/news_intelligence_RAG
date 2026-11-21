"""Article cleaning, URL deduplication, boilerplate removal, and category normalization."""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Iterable
from urllib.parse import urlparse

from rag_news.schemas import Category, CleanArticle

# Non-article media stubs, audio players, live hubs, and BBC promo pages
EXCLUDED_URL_PREFIXES: tuple[str, ...] = (
    "/news/videos",
    "/sport/videos",
    "/sounds/",
    "/iplayer/",
    "/news/topics",
    "/news/live",
    "/sport/live",
    "/news/resources",
    "/weather/",
    "/news/10318089",
    "/news/10628994",
)

# Trailing branding suffixes appended to BBC page <title> tags
TITLE_SUFFIX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\s+-\s+In depth and expert analysis from BBC News$", re.IGNORECASE),
    re.compile(r"\s+-\s+latest news, updates & video highlights.*$", re.IGNORECASE),
    re.compile(
        r"\s+-\s+(?:BBC\s+(?:News|Sport|Sounds|iPlayer|Weather)|Live\s+Sport|News)$",
        re.IGNORECASE,
    ),
)

# Recurring scraper/UI boilerplate lines embedded inside BBC article bodies
BOILERPLATE_SUBSTRINGS: tuple[str, ...] = (
    "this video can not be played to play this video you need to enable javascript",
    "available to uk users only.",
    "the bbc is not responsible for the content of external sites.",
    "javascript seems to be disabled. please enable javascript",
    "a modern browser with javascript and a stable internet connection is required",
    "sign up for our morning newsletter and get bbc news in your inbox.",
    "listen to newsbeat live at",
    "if you are reading this page and can't see the form you will need to visit the mobile version",
    "some mobile users may experience difficulties. if you cannot see the quiz",
    "the bbc does not charge you to access mobile content.",
    "get cricket news sent straight to your phone",
)

SPORTS_SECTIONS: frozenset[str] = frozenset(
    {
        "sport",
        "olympic games",
        "tennis",
        "european championship",
        "england men",
        "england women",
        "scotland men",
        "wales men",
        "cricket",
        "county cricket",
        "the hundred",
        "southern brave",
        "formula 1",
        "motorsport",
        "motorbikes",
        "golf",
        "football",
        "european football",
        "women's football",
        "welsh football",
        "fa cup",
        "premier league",
        "man utd",
        "man city",
        "everton",
        "chelsea",
        "arsenal",
        "rangers",
        "aston villa",
        "tottenham",
        "inverness ct",
        "millwall",
        "wolves",
        "nottm forest",
        "west ham",
        "rugby union",
        "rugby league",
        "scottish rugby",
        "irish rugby",
        "welsh rugby",
        "english rugby",
        "scarlets",
        "athletics",
        "cycling",
        "boxing",
        "mma",
        "darts",
        "snooker",
        "swimming",
        "horse racing",
        "disability sport",
        "basketball",
        "gaelic games",
        "netball",
    }
)

WORLD_SECTIONS: frozenset[str] = frozenset(
    {
        "world",
        "us & canada",
        "europe",
        "middle east",
        "asia",
        "africa",
        "latin america",
        "latin america & caribbean",
        "australia",
        "india",
        "china",
        "spain",
        "france",
        "portugal",
        "pakistan",
        "turkey",
        "ireland",
        "germany",
        "croatia",
        "italy",
        "new zealand",
    }
)

SCIENCE_HEALTH_SECTIONS: frozenset[str] = frozenset(
    {
        "health",
        "science & environment",
        "climate",
        "disability",
    }
)

CULTURE_SECTIONS: frozenset[str] = frozenset(
    {
        "culture",
        "entertainment & arts",
        "newsbeat",
        "in pictures",
    }
)

UK_SECTIONS: frozenset[str] = frozenset(
    {
        "uk",
        "england",
        "scotland",
        "wales",
        "northern ireland",
        "london",
        "family & education",
        "the papers",
        "manchester",
        "west yorkshire",
        "essex",
        "nottingham",
        "liverpool",
        "beds, herts & bucks",
        "lancashire",
        "glasgow & west scotland",
        "edinburgh, fife & east",
        "derby",
        "surrey",
        "somerset",
        "dorset",
        "lincolnshire",
        "wiltshire",
        "birmingham & black country",
        "leicester",
        "coventry & warwickshire",
        "kent",
        "south yorkshire",
        "cambridgeshire",
        "berkshire",
        "oxford",
        "sussex",
        "northamptonshire",
        "tayside & central scotland",
        "hampshire & isle of wight",
        "tees",
        "cumbria",
        "sheffield & south yorkshire",
        "bristol",
        "devon",
        "north yorkshire",
        "ne, orkney & shetland",
        "tyne",
        "suffolk",
        "leeds & west yorkshire",
        "norfolk",
        "gloucestershire",
        "hereford & worcester",
        "highlands & islands",
        "shropshire",
        "york & north yorkshire",
        "hull & east yorkshire",
        "south scotland",
        "stoke & staffordshire",
        "jersey",
        "wolverhampton",
        "wear",
        "leeds",
        "northampton",
        "cornwall",
        "guernsey",
        "brighton",
        "bradford",
        "bournemouth",
        "bath",
        "peterborough",
    }
)


def normalize_url(url: str) -> str:
    """Return canonical HTTPS URL without query string, fragment, or trailing slash."""
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    if not parsed.netloc or not parsed.path:
        return ""
    scheme = "https" if parsed.scheme.lower() in ("http", "https") else parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    if netloc == "bbc.co.uk":
        netloc = "www.bbc.co.uk"
    elif netloc == "bbc.com":
        netloc = "www.bbc.com"
    path = re.sub(r"/+", "/", parsed.path).rstrip("/")
    return f"{scheme}://{netloc}{path}"


def is_excluded_url(url: str) -> bool:
    """Return True if the URL points to a video/audio stub, live page, or service page."""
    path = urlparse(url).path.lower()
    return any(path.startswith(prefix) for prefix in EXCLUDED_URL_PREFIXES)


def clean_title(title: str) -> str:
    """Strip BBC trailing branding suffixes and collapse whitespace."""
    cleaned = re.sub(r"\s+", " ", (title or "")).strip()
    for pattern in TITLE_SUFFIX_PATTERNS:
        cleaned = pattern.sub("", cleaned).strip()
    return cleaned


def _is_boilerplate_line(line: str) -> bool:
    lower = line.lower()
    return any(snippet in lower for snippet in BOILERPLATE_SUBSTRINGS)


def clean_body(content: str) -> str:
    """Remove scraper/UI boilerplate while preserving paragraph breaks (`\\n\\n`)."""
    if not content:
        return ""
    text = content.replace("\r\n", "\n").replace("\r", "\n")
    raw_paragraphs = re.split(r"\n\s*\n+", text)

    cleaned_paragraphs: list[str] = []
    for para in raw_paragraphs:
        kept_lines: list[str] = []
        for raw_line in para.split("\n"):
            line = re.sub(r"[ \t]+", " ", raw_line).strip()
            if not line or _is_boilerplate_line(line):
                continue
            kept_lines.append(line)
        if kept_lines:
            cleaned_paragraphs.append(" ".join(kept_lines))

    return "\n\n".join(cleaned_paragraphs)


def normalize_category(section: str | None, url: str, raw_title: str = "") -> Category:
    """Map granular BBC section labels and URL paths to a fixed 9-category taxonomy."""
    sec = (section or "").strip().lower()
    path = urlparse(url).path.lower()
    title_lower = (raw_title or "").strip().lower()

    # 1. URL/title sport indicators take priority (disambiguates e.g. Liverpool FC vs Liverpool city)
    if (
        path.startswith("/sport/")
        or title_lower.endswith("- bbc sport")
        or title_lower.endswith("- live sport")
    ):
        return "sports"

    # 2. Explicit section checks
    if sec:
        if "business" in sec:
            return "business"
        if sec == "technology":
            return "technology"
        if "politics" in sec or "election" in sec:
            return "politics"
        if sec in SPORTS_SECTIONS:
            return "sports"
        if sec in SCIENCE_HEALTH_SECTIONS:
            return "science_health"
        if sec in CULTURE_SECTIONS:
            return "culture"
        if sec in WORLD_SECTIONS:
            return "world"
        if sec in UK_SECTIONS:
            return "uk"

    # 3. URL path fallbacks when section is missing or generic
    if "/business" in path:
        return "business"
    if "/technology" in path:
        return "technology"
    if "/politics" in path or "/uk-politics" in path or "/election" in path:
        return "politics"
    if "/science-environment" in path or "/science_and_environment" in path or "/health" in path:
        return "science_health"
    if "/entertainment-arts" in path or path.startswith("/culture/") or "/newsbeat" in path:
        return "culture"
    if path.startswith("/news/world"):
        return "world"
    if path.startswith("/news/uk"):
        return "uk"

    return "other"


def _merge_duplicate_article(existing: CleanArticle, candidate: CleanArticle) -> CleanArticle:
    """Merge duplicate scrapes of the same URL, keeping earliest date and richest text/metadata."""
    published_at = min(existing.published_at, candidate.published_at)

    if candidate.word_count > existing.word_count:
        primary, secondary = candidate, existing
    else:
        primary, secondary = existing, candidate

    category: Category = (
        primary.category if primary.category != "other" else secondary.category
    )
    raw_section = primary.raw_section or secondary.raw_section
    description = primary.description or secondary.description

    return CleanArticle(
        url=primary.url,
        title=primary.title,
        published_at=published_at,
        category=category,
        raw_section=raw_section,
        description=description,
        body=primary.body,
        word_count=primary.word_count,
    )


def clean_and_deduplicate_articles(
    raw_records: Iterable[dict[str, Any]],
    min_words: int = 60,
) -> tuple[list[CleanArticle], dict[str, int]]:
    """Clean raw dataset rows, filter non-article stubs, and deduplicate by canonical URL."""
    stats = {
        "raw_rows": 0,
        "dropped_missing_fields": 0,
        "dropped_invalid_date": 0,
        "dropped_excluded_url": 0,
        "dropped_short_body": 0,
        "duplicates_merged": 0,
        "clean_articles": 0,
    }

    by_url: dict[str, CleanArticle] = {}

    for row in raw_records:
        stats["raw_rows"] += 1

        url = normalize_url(str(row.get("link") or row.get("url") or ""))
        raw_title = str(row.get("title") or "")
        title = clean_title(raw_title)
        raw_date = str(row.get("published_date") or row.get("published_at") or "").strip()

        if not url or not title or not raw_date:
            stats["dropped_missing_fields"] += 1
            continue

        if is_excluded_url(url) or raw_title.strip().lower().endswith(
            ("- bbc sounds", "- bbc iplayer")
        ):
            stats["dropped_excluded_url"] += 1
            continue

        try:
            published_at = date.fromisoformat(raw_date[:10])
        except ValueError:
            stats["dropped_invalid_date"] += 1
            continue

        body = clean_body(str(row.get("content") or row.get("body") or ""))
        word_count = len(body.split())
        if word_count < min_words:
            stats["dropped_short_body"] += 1
            continue

        raw_section = re.sub(r"\s+", " ", str(row.get("section") or "")).strip()
        description = re.sub(r"\s+", " ", str(row.get("description") or "")).strip()
        category = normalize_category(raw_section, url=url, raw_title=raw_title)

        article = CleanArticle(
            url=url,
            title=title,
            published_at=published_at,
            category=category,
            raw_section=raw_section,
            description=description,
            body=body,
            word_count=word_count,
        )

        if url in by_url:
            stats["duplicates_merged"] += 1
            by_url[url] = _merge_duplicate_article(by_url[url], article)
        else:
            by_url[url] = article

    articles = sorted(by_url.values(), key=lambda a: (a.published_at, a.url))
    stats["clean_articles"] = len(articles)
    return articles, stats

