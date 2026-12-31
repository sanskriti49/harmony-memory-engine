"""What Harmony knows about each hosted model provider: address, key format, and a sensible first model."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

import httpx


@dataclass(frozen=True)
class Hosted:
    name: str
    base_url: str
    key_env: str
    key_page: str
    # Matches only formats that belong to this provider alone. A key that fits none is never guessed at.
    key_format: str = ""
    # Models to try first, best starting point first: quick and inexpensive, since the key's owner pays.
    prefer: tuple[str, ...] = ()
    free_keys: bool = False


HOSTED: dict[str, Hosted] = {
    "gemini": Hosted("Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY",
                     "https://aistudio.google.com/apikey", r"AIza[\w-]{20,}|AQ\.[\w.-]{20,}",
                     (r"gemini-[\d.]+-flash-lite", r"gemini-flash-lite-latest", r"gemini-[\d.]+-flash", r"gemini-.*flash.*"), True),
    "groq": Hosted("Groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY", "https://console.groq.com/keys", r"gsk_\w{20,}",
                   (r"openai/gpt-oss-120b", r"openai/gpt-oss-20b", r"qwen/.*", r"llama.*"), True),
    "openrouter": Hosted("OpenRouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "https://openrouter.ai/keys",
                         r"sk-or-[\w-]{20,}", (r"openrouter/free", r"(?!~).*:free"), True),
    "openai": Hosted("OpenAI", "https://api.openai.com/v1", "OPENAI_API_KEY", "https://platform.openai.com/api-keys",
                     r"sk-(?:proj|svcacct|admin)-[\w-]{20,}|sk-\w{20}T3BlbkFJ\w{20}",
                     (r"gpt-[\d.]+-(?:mini|luna)", r"gpt-[\d.]+-nano", r"gpt-4o-mini", r"gpt-[\d.]+")),
    "anthropic": Hosted("Anthropic", "https://api.anthropic.com/v1", "ANTHROPIC_API_KEY",
                        "https://platform.claude.com/settings/keys", r"sk-ant-[\w-]{20,}",
                        (r"claude-haiku-.*", r"claude-sonnet-.*", r"claude-.*haiku.*")),
    "mistral": Hosted("Mistral", "https://api.mistral.ai/v1", "MISTRAL_API_KEY", "https://console.mistral.ai/api-keys", "",
                      (r"mistral-small-latest", r"mistral-[\d]+-flash", r"mistral-small.*", r"mistral-medium.*")),
    "deepseek": Hosted("DeepSeek", "https://api.deepseek.com", "DEEPSEEK_API_KEY", "https://platform.deepseek.com/api_keys", "",
                       (r"deepseek-.*flash", r"deepseek-chat", r"deepseek-.*")),
    "xai": Hosted("xAI", "https://api.x.ai/v1", "XAI_API_KEY", "https://console.x.ai", r"xai-\w{20,}",
                  (r"grok-.*fast.*non-reasoning.*", r"grok-.*fast.*", r"grok-.*mini.*", r"grok-[\d.]+")),
    "cerebras": Hosted("Cerebras", "https://api.cerebras.ai/v1", "CEREBRAS_API_KEY", "https://cloud.cerebras.ai", r"csk-\w{20,}",
                       (r"gpt-oss-120b", r"qwen.*", r"llama.*"), True),
}

_NOT_CHAT = re.compile(
    r"embed|tts|whisper|transcri|speech|audio|voice|voxtral|realtime|live|image|imagen|banana|dall-e|sora|veo|video|lyria|music|"
    r"moderation|guard|safety|robotics|computer-use|\baqa\b|ocr|rerank|davinci|babbage|-instruct-0914|gpt-3\.5-turbo-instruct|"
    r"codex|deep-research|search-(?:api|preview)|multi-agent|:batch$|^~|^openrouter/(?:fusion|bodybuilder)", re.I)


def detect_provider(key: str) -> str:
    """Whose key this is, or "" when its format doesn't say. Guessing would hand someone's key to the wrong company."""
    return next((name for name, p in HOSTED.items() if p.key_format and re.fullmatch(p.key_format, key)), "")


def _version(name: str) -> tuple[int, ...]:
    return tuple(int(n[:9]) for n in re.findall(r"\d+", name))


def chat_models(names: list[str]) -> list[str]:
    return [n for n in names if not _NOT_CHAT.search(n)]


def first_choices(provider: str, names: list[str], limit: int = 3) -> list[str]:
    """The models worth trying for a new key: newest of the preferred family first, then the next family."""
    picked: list[str] = []
    for pattern in HOSTED[provider].prefer:
        family = sorted((n for n in names if re.fullmatch(pattern, n) and n not in picked), key=_version, reverse=True)
        picked += family[:2]
    return (picked or names)[:limit]


def _error_kind(response: httpx.Response) -> str:
    if response.status_code in (401, 403) or (response.status_code == 400 and "key" in response.text[:2000].lower()):
        return "key"
    return "" if response.status_code == 200 else "other"


class ListingError(Exception):
    """Why a provider's models could not be listed: "key", "offline" or "other"."""


def list_models(base_url: str, key: str, provider: str = "", *, get: Any = None) -> list[str]:
    headers: dict[str, str] = {"Authorization": f"Bearer {key}"} if key else {}
    if provider == "anthropic":
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    query = "?limit=1000" if provider == "anthropic" else ""
    try:
        response = (get or httpx.get)(f"{base_url.rstrip('/')}/models{query}", timeout=10, headers=headers)
    except httpx.HTTPError:
        raise ListingError("offline") from None
    if kind := _error_kind(response):
        raise ListingError(kind)
    try:
        items = response.json()["data"]
        return sorted({str(item["id"]).removeprefix("models/") for item in items})[:2000]
    except (ValueError, KeyError, TypeError):
        raise ListingError("other") from None


def describe_providers() -> list[dict[str, Optional[Any]]]:
    return [{"id": name, "name": p.name, "key_page": p.key_page, "free": p.free_keys} for name, p in HOSTED.items()]
