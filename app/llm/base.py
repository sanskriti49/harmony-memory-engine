"""Provider-neutral LLM interface with structured-output validation.

Failure semantics (never conflated with a legitimate empty result):
- LLMUnavailableError: transport failure, timeout, auth, rate limit after retries.
- LLMInvalidOutputError: the model answered but not with valid structured output.
Callers must treat both as "no decision" and must not mutate memory on them.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Base class for provider failures."""


class LLMUnavailableError(LLMError):
    """Provider could not be reached or refused the request."""


class LLMInvalidOutputError(LLMError):
    """Provider returned output that failed schema validation."""


@dataclass
class LLMUsage:
    """Thread-safe token/latency accounting, keyed by purpose."""

    calls: dict[str, int] = field(default_factory=dict)
    prompt_tokens: dict[str, int] = field(default_factory=dict)
    completion_tokens: dict[str, int] = field(default_factory=dict)
    latency_ms: dict[str, list[float]] = field(default_factory=dict)
    failures: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, purpose: str, prompt: int, completion: int, ms: float) -> None:
        with self._lock:
            self.calls[purpose] = self.calls.get(purpose, 0) + 1
            self.prompt_tokens[purpose] = self.prompt_tokens.get(purpose, 0) + prompt
            self.completion_tokens[purpose] = self.completion_tokens.get(purpose, 0) + completion
            self.latency_ms.setdefault(purpose, []).append(ms)

    def record_failure(self, purpose: str) -> None:
        with self._lock:
            self.failures[purpose] = self.failures.get(purpose, 0) + 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "calls": dict(self.calls),
                "prompt_tokens": dict(self.prompt_tokens),
                "completion_tokens": dict(self.completion_tokens),
                "failures": dict(self.failures),
                "latency_ms": {k: list(v) for k, v in self.latency_ms.items()},
            }


class LLMProvider(Protocol):
    """Minimal interface: chat completion returning text (JSON when json_mode)."""

    name: str
    usage: LLMUsage

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        purpose: str,
        json_mode: bool = False,
        max_tokens: int = 800,
        temperature: float = 0.0,
        model: str | None = None,
    ) -> str: ...


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def _extract_json(text: str) -> Any:
    cleaned = _FENCE.sub("", text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def structured_call(
    llm: LLMProvider,
    messages: list[dict[str, str]],
    schema: type[T],
    *,
    purpose: str,
    max_tokens: int = 900,
    model: str | None = None,
    validation_retries: int = 1,
) -> T:
    """Call the model in JSON mode and validate against `schema`.

    One corrective retry on invalid output (the validation error is fed back).
    Raises LLMUnavailableError / LLMInvalidOutputError; never returns a default.
    """
    convo = list(messages)
    last_err: Exception | None = None
    for _attempt in range(validation_retries + 1):
        text = llm.complete(
            convo, purpose=purpose, json_mode=True, max_tokens=max_tokens, model=model
        )
        try:
            return schema.model_validate(_extract_json(text))
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_err = exc
            convo = convo + [
                {"role": "assistant", "content": text[:2000]},
                {
                    "role": "user",
                    "content": "That output was invalid ("
                    + str(exc)[:300]
                    + "). Reply again with ONLY a JSON object matching the required schema.",
                },
            ]
    llm.usage.record_failure(purpose)
    raise LLMInvalidOutputError(f"{purpose}: invalid structured output: {last_err}")
