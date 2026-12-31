"""Build the configured LLM provider. Secrets come only from the environment."""

from __future__ import annotations

import os

from app.config import Settings
from app.llm.budget import RequestBudget
from app.llm.openai_compat import OpenAICompatibleProvider

DEFAULT_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "ollama": "http://127.0.0.1:11434/v1",
}
_KEY_ENV = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}


def provider_key(cfg: Settings, provider: str) -> str:
    """The key set specifically for this provider, from .env or the environment."""
    if provider == "gemini":
        return (cfg.gemini_api_key.get_secret_value() or os.environ.get("GEMINI_API_KEY", "")
                or cfg.google_api_key.get_secret_value() or os.environ.get("GOOGLE_API_KEY", ""))
    return os.environ.get(_KEY_ENV.get(provider, ""), "")


def build_llm(cfg: Settings, *, budget: RequestBudget | None = None):
    provider = cfg.llm_provider.lower()
    if provider == "local":
        from app.llm.local import LocalBrain

        return LocalBrain(demo=cfg.demo_mode)
    if provider == "mock":
        from app.llm.demo import OfflineDemoLLM

        return OfflineDemoLLM()
    if not cfg.llm_allow_inference:
        raise ValueError("Inference is disabled. Explicitly enable LLM_ALLOW_INFERENCE for an authorized run.")
    if provider in (*DEFAULT_BASE_URLS, "openai_compatible"):
        if provider == "gemini":
            key = provider_key(cfg, provider) or cfg.llm_api_key.get_secret_value()
        else:
            key = cfg.llm_api_key.get_secret_value() or provider_key(cfg, provider)
        if provider in _KEY_ENV and not key:
            raise ValueError(f"Configure the API key for {provider} before starting inference.")
        base = cfg.llm_base_url or DEFAULT_BASE_URLS.get(provider, "")
        if not base:
            raise ValueError("LLM_BASE_URL is required for openai_compatible providers.")
        return OpenAICompatibleProvider(
            base_url=base,
            api_key=key,
            model=cfg.llm_model,
            timeout_s=cfg.llm_timeout_s,
            max_retries=cfg.llm_max_retries,
            max_retry_wait_s=cfg.llm_max_retry_wait_s,
            validation_retries=cfg.llm_validation_retries,
            budget=budget,
            name=provider,
        )
    raise ValueError(f"Unknown LLM_PROVIDER '{cfg.llm_provider}'.")
