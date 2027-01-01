"""Composition root shared by the API, CLI demo and evaluation (one implementation)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from fastapi import Request
from pydantic import SecretStr

from app.accounts import Accounts
from app.config import Settings, settings as default_settings
from app.graph.assistant import Assistant, postgres_checkpointer, sqlite_checkpointer
from app.llm.base import LLMError
from app.llm.fallback import FallbackLLM
from app.llm.factory import DEFAULT_BASE_URLS, build_llm, provider_key
from app.llm.personal import PersonalLLM
from app.llm.providers import HOSTED, ListingError, chat_models, describe_providers, detect_provider, first_choices, list_models
from app.memory.embeddings import HashingEmbedder, build_embedder
from app.memory.engine import MemoryEngine
from app.reminders import Reminders
from app.storage.sqlite_repo import SQLiteMemoryRepository, open_repository

log = logging.getLogger("harmony.service")


class ModelSettingsError(ValueError):
    """A model connection problem, worded for the person setting it up."""


@dataclass
class Services:
    cfg: Settings
    repo: SQLiteMemoryRepository
    engine: MemoryEngine
    assistant: Assistant
    llm: object
    accounts: Optional[Accounts] = None
    reminders: Optional[Reminders] = None

    def saved_key(self, provider: str, base_url: str = "") -> str:
        """The key already in use for this provider and address, so it need not be typed twice."""
        if provider == self.cfg.llm_provider and base_url == self.cfg.llm_base_url:
            if key := self.cfg.llm_api_key.get_secret_value():
                return key
        return "" if base_url else provider_key(self.cfg, provider)

    def _visitor_model(self, visitor: str) -> Optional[tuple[Any, Settings]]:
        return self.llm.owned_by(visitor) if visitor and isinstance(self.llm, PersonalLLM) else None

    def describe_model(self, visitor: str = "") -> dict[str, Any]:
        own = self._visitor_model(visitor)
        llm, cfg = own or (self.llm, self.cfg)
        return {"provider": cfg.llm_provider, "model": cfg.llm_response_model or cfg.llm_model, "base_url": cfg.llm_base_url,
                "generative": bool(getattr(llm, "generative", False)), "own_key": own is not None,
                "can_use_key": cfg.demo_mode or cfg.model_settings_access != "off", "providers": describe_providers(),
                "semantic_search": not isinstance(self.engine.embedder, HashingEmbedder),
                "can_change": cfg.model_settings_access != "off", "demo": cfg.demo_mode}

    def connect_model(self, provider: str, model: str = "", api_key: str = "", base_url: str = "") -> None:
        """Test a model, then use it for replies, extraction and reconciliation."""
        self._use(*self._tested(provider, model, api_key or self.saved_key(provider, base_url), base_url))

    def connect_key(self, api_key: str = "", provider: str = "", model: str = "", visitor: str = "") -> dict[str, Any]:
        """Do the rest from an API key alone: whose it is, what it offers, and which model answers.

        With `visitor`, the key serves only that visitor. Without, it becomes this server's model.
        """
        own = self._visitor_model(visitor)
        if not api_key:
            saved = own[1] if own else None if visitor else self.cfg
            if saved is not None and saved.llm_provider in HOSTED:
                provider = provider or saved.llm_provider
                if provider == saved.llm_provider:
                    api_key = saved.llm_api_key.get_secret_value() or ("" if visitor else provider_key(saved, provider))
        if not api_key:
            raise ModelSettingsError("Paste an API key first.")
        provider = provider or detect_provider(api_key)
        if not provider:
            return {"needs_provider": True}
        try:
            models = chat_models(list_models(DEFAULT_BASE_URLS[provider], api_key, provider))
        except ListingError as exc:
            name = HOSTED[provider].name
            raise ModelSettingsError({"key": f"{name} didn't accept that key. Check that you copied all of it.",
                                      "offline": f"Couldn't reach {name}. Try again in a moment."}.get(
                                          str(exc), f"{name} couldn't list its models just now. Try again in a moment.")) from None
        if not models:
            raise ModelSettingsError("That key doesn't give access to any chat models.")
        problem, started = None, time.monotonic()
        for choice in [model] if model else first_choices(provider, models):
            if problem and time.monotonic() - started > 25:
                break
            asked = time.monotonic()
            try:
                cfg, llm = self._tested(provider, choice, api_key, "", quick=True)
            except ModelSettingsError as exc:
                problem = problem or exc
                continue
            took = round((time.monotonic() - asked) * 1000)
            if visitor:
                self.llm.connect(visitor, llm, cfg)
            else:
                self._use(cfg, llm)
            return {**self.describe_model(visitor), "models": models, "ms": took}
        raise problem

    def disconnect_key(self, visitor: str = "") -> None:
        if visitor:
            self.llm.disconnect(visitor)
        else:
            self._use(*self._tested("local", "", "", ""))

    def _tested(self, provider: str, model: str, key: str, base_url: str, quick: bool = False) -> tuple[Settings, Any]:
        if provider in HOSTED and not key:
            raise ModelSettingsError("Enter an API key for this provider.")
        if provider == "openai_compatible" and not base_url.startswith(("http://", "https://")):
            raise ModelSettingsError("Enter the server address, starting with http:// or https://.")
        if provider != "local" and not model:
            raise ModelSettingsError("Choose a model.")
        cfg = self.cfg.model_copy(update={
            "llm_provider": provider, "llm_model": model, "llm_base_url": base_url,
            "llm_api_key": SecretStr(key), **({"gemini_api_key": SecretStr(key)} if provider == "gemini" else {}),
            "llm_allow_inference": provider != "local",
            "llm_response_model": "", "llm_extraction_model": "", "llm_reconciliation_model": "",
        })
        try:
            llm = build_llm(cfg)
            if provider != "local":
                retries = llm.max_retries
                llm.max_retries = 0 if quick else retries
                llm.complete([{"role": "user", "content": "Reply with the single word: ready"}],
                             purpose="connection_test", max_tokens=200)
                llm.max_retries = retries
        except LLMError as exc:
            raise ModelSettingsError(_connection_problem(str(exc))) from None
        except ValueError as exc:
            raise ModelSettingsError(str(exc)) from None
        return cfg, llm

    def _use(self, cfg: Settings, llm: Any) -> None:
        self.cfg, self.llm = cfg, llm
        self.engine.llm = self.assistant.llm = llm
        self.engine.extraction_model = self.engine.reconciliation_model = self.assistant.response_model = None

    def close(self) -> None:
        if self.reminders is not None:
            self.reminders.close()
        self.engine.shutdown()
        connection = getattr(self.assistant.checkpointer, "conn", None)
        if connection is not None:
            connection.close()
        self.repo.close()
        close_llm = getattr(self.llm, "close", None)
        if close_llm is not None:
            close_llm()


def _connection_problem(error: str) -> str:
    said = error.lower()
    if "http_402" in said or any(word in said for word in ("insufficient_quota", "insufficient balance", "credit balance", "billing details")):
        return "The key works, but the account has no credit left. Add some with the provider, or pick a free model."
    if "http_401" in said or "http_403" in said or "api key" in said or "api_key" in said:
        return "The provider didn't accept that key for this model."
    if "http_404" in error:
        return "The provider doesn't have a model with that name."
    if "http_429" in error:
        return "The key works, but its limit is used up right now. Try again later or pick another model."
    if "connection_error" in error or "timeout" in error:
        return "Couldn't reach that provider. Check the address and that it's running."
    return "The model didn't answer the test message. Try a different model."


def services_for(app: Any) -> Services:
    svc = getattr(app.state, "services", None)
    if svc is None:
        svc = app.state.services = build_services(getattr(app.state, "cfg", default_settings), embedding_fallback=True)
    return svc


def get_services(request: Request) -> Services:
    return services_for(request.app)


def _embedder(name: str, fallback: bool):
    try:
        return build_embedder(name)
    except Exception as exc:
        if not fallback:
            raise
        log.warning("Embedding model '%s' could not be loaded (%s). Using word matching until it is available.",
                    name, type(exc).__name__)
        return HashingEmbedder()


def _demo_llm(cfg: Settings) -> tuple[Any, Settings]:
    """The configured model with a safety net. A missing key or setting means the built-in engine, not a broken demo."""
    if cfg.llm_provider != "local":
        try:
            llm = build_llm(cfg)
            return (FallbackLLM(llm) if cfg.llm_provider != "mock" else llm), cfg
        except ValueError as exc:
            log.warning("The demo is using the built-in engine: %s", exc)
    cfg = cfg.model_copy(update={"llm_provider": "local", "llm_model": "", "llm_response_model": "",
                                 "llm_extraction_model": "", "llm_reconciliation_model": ""})
    return build_llm(cfg), cfg


def build_services(cfg: Optional[Settings] = None, *, llm=None, embedder=None,
                   in_memory_checkpoints: bool = False, budget=None, embedding_fallback: bool = False) -> Services:
    cfg = cfg or default_settings
    if llm is None:
        llm, cfg = _demo_llm(cfg) if cfg.demo_mode else (build_llm(cfg, budget=budget), cfg)
        if cfg.demo_mode:
            llm = PersonalLLM(llm)
    repo = open_repository(cfg)
    embedder = embedder or _embedder(cfg.embedding_model, embedding_fallback)
    engine = MemoryEngine(repo, llm, embedder, extraction_mode=cfg.extraction_mode,
                          extraction_model=cfg.llm_extraction_model or None,
                          reconciliation_model=cfg.llm_reconciliation_model or None)
    if in_memory_checkpoints:
        checkpointer = None
    elif cfg.hosted_database:
        checkpointer = postgres_checkpointer(repo.pool)
    else:
        Path(cfg.checkpoint_db_path).parent.mkdir(parents=True, exist_ok=True)
        checkpointer = sqlite_checkpointer(cfg.checkpoint_db_path)
    assistant = Assistant(engine, llm, checkpointer=checkpointer, response_model=cfg.llm_response_model or None)
    return Services(cfg, repo, engine, assistant, llm, Accounts(repo) if cfg.accounts else None, Reminders(repo))
