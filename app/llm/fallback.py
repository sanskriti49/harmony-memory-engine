"""A connected model with the built-in engine behind it, so a demo keeps answering when a free quota runs out."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

from app.llm.base import LLMError
from app.llm.local import LocalBrain

log = logging.getLogger("harmony.llm")

PAUSE_S = 60


class FallbackLLM:
    generative = True

    def __init__(self, primary: Any) -> None:
        self.primary, self.spare = primary, LocalBrain(demo=True)
        self.name, self.usage = primary.name, primary.usage
        self._paused_until = 0.0
        self._lock = threading.Lock()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.primary, name)

    def _try(self, call: Callable[[Any], Any]) -> Any:
        if time.monotonic() >= self._paused_until:
            try:
                return call(self.primary)
            except LLMError as exc:
                log.warning("The connected model failed (%s). Using the built-in engine for %s seconds.", type(exc).__name__, PAUSE_S)
                with self._lock:
                    self._paused_until = time.monotonic() + PAUSE_S
        return call(self.spare)

    def complete(self, messages: list[dict[str, Any]], **options: Any) -> str:
        return self._try(lambda llm: llm.complete(messages, **options))

    def tool_turn(self, messages: list[dict[str, Any]], **options: Any) -> Any:
        return self._try(lambda llm: llm.tool_turn(messages, **options))
