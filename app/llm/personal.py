"""A model per visitor on a shared server, so one person's API key only ever answers that person."""

from __future__ import annotations

import re
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator, Optional

_acting: ContextVar[str] = ContextVar("acting_user", default="")
_OWNER = re.compile(r"demo-([0-9a-f]{24})-")


@contextmanager
def acting_for(user_id: str) -> Iterator[None]:
    """Model calls made inside this block belong to this user."""
    token = _acting.set(user_id)
    try:
        yield
    finally:
        _acting.reset(token)


class PersonalLLM:
    """The server's own model, except for visitors who connected one. Keys live only in this object's memory."""

    def __init__(self, shared: Any) -> None:
        self._shared = shared
        self._own: dict[str, tuple[Any, Any]] = {}
        self._lock = threading.Lock()

    def _current(self) -> tuple[Any, bool]:
        match = _OWNER.match(_acting.get())
        own = self._own.get(match[1]) if match else None
        return (own[0], True) if own else (self._shared, False)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._current()[0], name)

    def _options(self, own: bool, options: dict[str, Any]) -> dict[str, Any]:
        # A model name set for the server's provider means nothing to the visitor's.
        return {**options, "model": None} if own else options

    def complete(self, messages: list[dict[str, Any]], **options: Any) -> str:
        llm, own = self._current()
        return llm.complete(messages, **self._options(own, options))

    def tool_turn(self, messages: list[dict[str, Any]], **options: Any) -> Any:
        llm, own = self._current()
        return llm.tool_turn(messages, **self._options(own, options))

    def connect(self, owner: str, llm: Any, cfg: Any) -> None:
        with self._lock:
            self._own[owner] = (llm, cfg)

    def disconnect(self, owner: str) -> None:
        with self._lock:
            self._own.pop(owner, None)

    def owned_by(self, owner: str) -> Optional[tuple[Any, Any]]:
        return self._own.get(owner)

    def close(self) -> None:
        for llm in (self._shared, *(own[0] for own in self._own.values())):
            if close := getattr(llm, "close", None):
                close()
        self._own.clear()
