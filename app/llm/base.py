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
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)
_turn_usage: ContextVar[dict | None] = ContextVar("turn_usage", default=None)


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
    reasoning_tokens: dict[str, int] = field(default_factory=dict)
    unknown_usage_calls: dict[str, int] = field(default_factory=dict)
    latency_ms: dict[str, list[float]] = field(default_factory=dict)
    failures: dict[str, int] = field(default_factory=dict)
    attempts: dict[str, int] = field(default_factory=dict)
    errors: dict[str, int] = field(default_factory=dict)
    resolved_models: dict[str, int] = field(default_factory=dict)
    last_error_detail: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(
        self,
        purpose: str,
        prompt: int,
        completion: int,
        ms: float,
        *,
        reasoning: int = 0,
        resolved_model: str = "",
    ) -> None:
        with self._lock:
            self.calls[purpose] = self.calls.get(purpose, 0) + 1
            self.prompt_tokens[purpose] = self.prompt_tokens.get(purpose, 0) + prompt
            self.completion_tokens[purpose] = self.completion_tokens.get(purpose, 0) + completion
            if reasoning > 0:
                self.reasoning_tokens[purpose] = self.reasoning_tokens.get(purpose, 0) + reasoning
            if resolved_model:
                self.resolved_models[resolved_model] = self.resolved_models.get(resolved_model, 0) + 1
            samples = self.latency_ms.setdefault(purpose, [])
            samples.append(ms)
            if len(samples) >= 4096:
                del samples[:2048]
        scoped = _turn_usage.get()
        if scoped is not None:
            stage = scoped.setdefault(purpose, {"calls": 0, "input_tokens": 0, "output_tokens": 0,
                                                "reasoning_tokens": 0, "provider_ms": 0.0})
            stage["calls"] += 1
            stage["input_tokens"] += prompt
            stage["output_tokens"] += completion
            stage["reasoning_tokens"] += reasoning
            stage["provider_ms"] += round(ms, 2)
            if resolved_model:
                stage["resolved_model"] = resolved_model

    @contextmanager
    def capture(self):
        """Attribute completed provider calls to one turn or job."""
        span: dict = {}
        token = _turn_usage.set(span)
        try:
            yield span
        finally:
            _turn_usage.reset(token)

    def record_unknown_usage(self, purpose: str) -> None:
        with self._lock:
            self.unknown_usage_calls[purpose] = self.unknown_usage_calls.get(purpose, 0) + 1

    def record_attempt(self, purpose: str) -> None:
        with self._lock:
            self.attempts[purpose] = self.attempts.get(purpose, 0) + 1

    def record_failure(self, purpose: str, code: str = "provider_error", detail: str = "") -> None:
        with self._lock:
            self.failures[purpose] = self.failures.get(purpose, 0) + 1
            self.errors[code] = self.errors.get(code, 0) + 1
            if detail:
                self.last_error_detail = detail

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "calls": dict(self.calls),
                "prompt_tokens": dict(self.prompt_tokens),
                "completion_tokens": dict(self.completion_tokens),
                "reasoning_tokens": dict(self.reasoning_tokens),
                "unknown_usage_calls": dict(self.unknown_usage_calls),
                "failures": dict(self.failures),
                "attempts": dict(self.attempts),
                "errors": dict(self.errors),
                "resolved_models": dict(self.resolved_models),
                "last_error_detail": self.last_error_detail,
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


def strict_json_schema(schema: type[BaseModel]) -> dict[str, Any]:
    """Produce an OpenAI/Gemini-compatible JSON Schema with inlined $defs and strict objects."""
    raw = schema.model_json_schema()
    defs = raw.get("$defs", {})

    def _clean(node: Any) -> Any:
        if isinstance(node, list):
            return [_clean(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            ref_name = str(node["$ref"]).split("/")[-1]
            resolved = dict(defs.get(ref_name, {}))
            for k, v in node.items():
                if k != "$ref":
                    resolved[k] = v
            return _clean(resolved)

        out: dict[str, Any] = {}
        for k, v in node.items():
            if k in ("$defs", "default", "title", "maxLength", "minLength"):
                continue
            out[k] = _clean(v)

        if out.get("type") == "object" and "properties" in out:
            out["additionalProperties"] = False
            out["required"] = list(out["properties"].keys())
        return out

    return _clean(raw)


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
    validation_retries = min(validation_retries, getattr(llm, "validation_retries", 1))
    extras = {"response_schema": strict_json_schema(schema)} if getattr(llm, "supports_json_schema", False) else {}
    for _attempt in range(validation_retries + 1):
        try:
            text = llm.complete(
                convo, purpose=purpose, json_mode=True, max_tokens=max_tokens, model=model, **extras
            )
            return schema.model_validate(_extract_json(text))
        except LLMUnavailableError:
            if _attempt:
                break  # a failed repair still leaves the first structured output invalid
            raise
        except LLMInvalidOutputError:
            pass  # provider recorded the failed completion
        except (json.JSONDecodeError, ValidationError, ValueError):
            llm.usage.record_failure(purpose, "invalid_structured_output")
        convo = messages + [{"role": "user", "content": "Return only a JSON object with the required fields."}]
    raise LLMInvalidOutputError(f"{purpose}: invalid structured output")
