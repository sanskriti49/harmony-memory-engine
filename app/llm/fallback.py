"""A connected model with the built-in engine behind it, so a demo keeps answering when a free quota runs out."""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any, Callable

from app.llm.base import LLMError, LLMInvalidOutputError
from app.llm.local import LocalBrain

log = logging.getLogger("harmony.llm")

PAUSE_S = 60
_THIS_REQUEST = re.compile(r"\bhttp_(?:400|413|422)\b")


def _is_outage(exc: LLMError) -> bool:
    """One message the model couldn't handle says nothing about the next person's."""
    return not isinstance(exc, LLMInvalidOutputError) and not _THIS_REQUEST.search(str(exc))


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
                if not _is_outage(exc):
                    log.warning("The connected model couldn't answer one request (%s). Using the built-in engine for it.", type(exc).__name__)
                    return call(self.spare)
                log.warning("The connected model failed (%s). Using the built-in engine for %s seconds.", type(exc).__name__, PAUSE_S)
                with self._lock:
                    self._paused_until = time.monotonic() + PAUSE_S
        return call(self.spare)

    def complete(self, messages: list[dict[str, Any]], **options: Any) -> str:
        return self._try(lambda llm: llm.complete(messages, **options))

    def tool_turn(self, messages: list[dict[str, Any]], **options: Any) -> Any:
        return self._try(lambda llm: llm.tool_turn(messages, **options))
