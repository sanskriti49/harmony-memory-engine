"""Build the configured LLM provider. Secrets come only from the environment."""

from __future__ import annotations

import os

from app.config import Settings
from app.llm.openai_compat import OpenAICompatibleProvider

_DEFAULT_BASE = {
    "groq": "https://api.groq.com/openai/v1",
    "openai": "https://api.openai.com/v1",
}
_KEY_ENV = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY"}


def build_llm(cfg: Settings):
    provider = cfg.llm_provider.lower()
    if provider == "mock":
        from app.llm.mock import ScriptedLLM

        return ScriptedLLM()
    if provider in ("groq", "openai", "openai_compatible"):
        key = cfg.llm_api_key or os.environ.get(_KEY_ENV.get(provider, ""), "")
        base = cfg.llm_base_url or _DEFAULT_BASE.get(provider, "")
        if not base:
            raise ValueError("LLM_BASE_URL is required for openai_compatible providers.")
        return OpenAICompatibleProvider(
            base_url=base,
            api_key=key,
            model=cfg.llm_model,
            timeout_s=cfg.llm_timeout_s,
            max_retries=cfg.llm_max_retries,
            max_retry_wait_s=cfg.llm_max_retry_wait_s,
            name=provider,
        )
    raise ValueError(f"Unknown LLM_PROVIDER '{cfg.llm_provider}'.")
