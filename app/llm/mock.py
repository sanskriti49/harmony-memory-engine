"""Deterministic scripted provider for integration tests ONLY.

It has no intelligence: each call pops the next scripted response for its
purpose. It is never selected implicitly; evaluation reports state the provider.
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from typing import Any, Callable, Union

from app.llm.base import LLMUnavailableError, LLMUsage

Script = Union[str, dict, list, Exception, Callable[[list[dict[str, str]]], Any]]


class ScriptedLLM:
    name = "mock"

    def __init__(self, scripts: dict[str, list[Script]] | None = None, default_reply: str = "OK.") -> None:
        self.usage = LLMUsage()
        self.queues: dict[str, deque] = defaultdict(deque)
        self.calls: list[tuple[str, list[dict[str, str]]]] = []
        self.default_reply = default_reply
        for purpose, items in (scripts or {}).items():
            self.queues[purpose].extend(items)

    def add(self, purpose: str, *items: Script) -> None:
        self.queues[purpose].extend(items)

    def complete(self, messages, *, purpose, json_mode=False, max_tokens=800, temperature=0.0, model=None) -> str:
        self.calls.append((purpose, messages))
        if not self.queues[purpose]:
            if purpose == "response":
                self.usage.record(purpose, 0, 0, 0.0)
                return self.default_reply
            if json_mode:
                raise LLMUnavailableError(f"mock: no script for purpose '{purpose}'")
            return self.default_reply
        item = self.queues[purpose].popleft()
        if callable(item) and not isinstance(item, Exception):
            item = item(messages)
        if isinstance(item, Exception):
            self.usage.record_failure(purpose)
            raise item
        self.usage.record(purpose, 0, 0, 0.0)
        return item if isinstance(item, str) else json.dumps(item)
