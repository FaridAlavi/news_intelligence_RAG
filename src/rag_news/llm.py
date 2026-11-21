"""Shared Ollama and OpenAI LLM client configuration for RAG and evaluation judging."""

from __future__ import annotations

from functools import lru_cache
import os
import re
from typing import Literal

from dotenv import load_dotenv
import ollama
import openai

load_dotenv()

JudgeProvider = Literal["ollama", "openai"]

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "granite4.1:8b"
DEFAULT_OLLAMA_TIMEOUT = 120.0

DEFAULT_OPENAI_JUDGE_MODEL = "gpt-6.1-terra"
DEFAULT_OPENAI_TIMEOUT = 120.0


def get_ollama_base_url(base_url: str | None = None) -> str:
    """Resolve the Ollama server URL from explicit arg or OLLAMA_BASE_URL env var."""
    return (base_url or os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL).rstrip("/")


def get_ollama_model(model: str | None = None) -> str:
    """Resolve the Ollama model tag from explicit arg or OLLAMA_MODEL env var."""
    return (model or os.getenv("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL).strip()


@lru_cache(maxsize=4)
def get_ollama_client(
    base_url: str | None = None,
    timeout: float = DEFAULT_OLLAMA_TIMEOUT,
) -> ollama.Client:
    """Return a cached synchronous Ollama HTTP client."""
    resolved_url = get_ollama_base_url(base_url)
    return ollama.Client(host=resolved_url, timeout=timeout)


def _normalize_openai_model(model: str) -> str:
    """Normalize friendly OpenAI model names such as 'GPT-6.1 Terra' to API IDs ('gpt-6.1-terra')."""
    cleaned = model.strip()
    if cleaned.lower().startswith(("gpt ", "gpt-")):
        return re.sub(r"\s+", "-", cleaned.lower())
    return cleaned


def get_openai_api_key(api_key: str | None = None) -> str:
    """Resolve the OpenAI API key from explicit arg or OPENAI_API_KEY env var."""
    resolved = (api_key or os.getenv("OPENAI_API_KEY") or "").strip().strip("'\"")
    if not resolved:
        raise ValueError(
            "OPENAI_API_KEY is not set. Add OPENAI_API_KEY=sk-... to your .env file "
            "or set it as an environment variable."
        )
    return resolved


def get_openai_base_url(base_url: str | None = None) -> str | None:
    """Resolve an optional custom OpenAI base URL from explicit arg or OPENAI_BASE_URL env var."""
    resolved = (base_url or os.getenv("OPENAI_BASE_URL") or "").strip()
    return resolved.rstrip("/") if resolved else None


@lru_cache(maxsize=4)
def _build_openai_client(
    api_key: str,
    base_url: str | None,
    timeout: float,
    max_retries: int,
) -> openai.OpenAI:
    return openai.OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        max_retries=max_retries,
    )


def get_openai_client(
    api_key: str | None = None,
    *,
    base_url: str | None = None,
    timeout: float = DEFAULT_OPENAI_TIMEOUT,
    max_retries: int = 3,
) -> openai.OpenAI:
    """Return a cached synchronous OpenAI client configured from env or explicit args."""
    key = get_openai_api_key(api_key)
    resolved_base_url = get_openai_base_url(base_url)
    return _build_openai_client(key, resolved_base_url, timeout, max_retries)


def get_judge_provider(provider: str | None = None) -> JudgeProvider:
    """Resolve the evaluation judge provider ('openai' or 'ollama')."""
    raw = (provider or os.getenv("JUDGE_PROVIDER") or "").strip().lower()
    if raw:
        if raw not in ("ollama", "openai"):
            raise ValueError(f"Unsupported judge provider {raw!r}. Expected 'openai' or 'ollama'.")
        return "openai" if raw == "openai" else "ollama"
    if (os.getenv("OPENAI_API_KEY") or "").strip():
        return "openai"
    return "ollama"


def get_judge_model(
    model: str | None = None,
    *,
    provider: JudgeProvider = "openai",
) -> str:
    """Resolve the model name for the evaluation judge based on `provider`."""
    if model and model.strip():
        return _normalize_openai_model(model) if provider == "openai" else model.strip()

    if provider == "openai":
        env_model = (
            os.getenv("OPENAI_JUDGE_MODEL")
            or os.getenv("JUDGE_MODEL")
            or os.getenv("OPENAI_MODEL")
            or DEFAULT_OPENAI_JUDGE_MODEL
        )
        return _normalize_openai_model(env_model)

    ollama_judge = os.getenv("OLLAMA_JUDGE_MODEL")
    if ollama_judge and ollama_judge.strip():
        return ollama_judge.strip()
    if (os.getenv("JUDGE_PROVIDER") or "").strip().lower() == "ollama":
        generic_judge = os.getenv("JUDGE_MODEL")
        if generic_judge and generic_judge.strip():
            return generic_judge.strip()
    return get_ollama_model()



