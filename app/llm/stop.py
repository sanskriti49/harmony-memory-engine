"""Let someone stop a reply: waiting for the model ends at once, and whatever it answers later is ignored."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from typing import Callable, Iterator, Optional, TypeVar

T = TypeVar("T")
CHECK_S = 0.05
_stop: ContextVar[Optional[threading.Event]] = ContextVar("stop_turn", default=None)


class TurnStopped(Exception):
    """The person pressed Stop. Nothing went wrong."""

    written = ""  # what they had already seen of the reply


@contextmanager
def stoppable(event: Optional[threading.Event]) -> Iterator[None]:
    token = _stop.set(event)
    try:
        yield
    finally:
        _stop.reset(token)


def check_stopped() -> None:
    """Called while a reply arrives, so the connection is closed and the provider stops writing."""
    event = _stop.get()
    if event is not None and event.is_set():
        raise TurnStopped


def until_stopped(call: Callable[[], T]) -> T:
    """Run `call`, or raise TurnStopped as soon as Stop is pressed. Only for calls that change nothing themselves."""
    event = _stop.get()
    if event is None:
        return call()
    if event.is_set():
        raise TurnStopped
    finished = threading.Event()
    outcome: dict = {}

    def work() -> None:
        try:
            outcome["value"] = call()
        except BaseException as exc:
            outcome["error"] = exc
        finally:
            finished.set()

    threading.Thread(target=copy_context().run, args=(work,), name="harmony-model-call", daemon=True).start()
    while not finished.wait(CHECK_S):
        if event.is_set():
            raise TurnStopped
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]
