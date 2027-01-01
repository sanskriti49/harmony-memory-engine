"""Show a reply while the model is still writing it, and put its streamed pieces back together."""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Iterable, Iterator, Optional

import httpx

from app.llm.stop import check_stopped

WORTH_KEEPING = 200  # characters. A reply that breaks off sooner than this is asked for again.


class LiveText:
    """What has been shown of a reply so far."""

    def __init__(self, emit: Callable[[dict[str, Any]], None]) -> None:
        self._emit = emit
        self.text = ""

    def add(self, text: str) -> None:
        self.text += text
        self._emit({"type": "text", "text": text})

    def restart(self) -> None:
        """What was shown isn't the reply after all: the model used a tool, or is being asked again."""
        if self.text:
            self.text = ""
            self._emit({"type": "restart"})


_live: ContextVar[Optional[LiveText]] = ContextVar("live_text", default=None)


@contextmanager
def showing(live: Optional[LiveText]) -> Iterator[None]:
    """Replies asked for inside this block are shown as they are written, by models that can."""
    token = _live.set(live)
    try:
        yield
    finally:
        _live.reset(token)


def live_text() -> Optional[LiveText]:
    return _live.get()


def _error_response(error: Any) -> httpx.Response:
    """A provider that fails part-way has already said 200, so the real status is in the message."""
    error = error if isinstance(error, dict) else {"message": str(error)}
    status = next((s for s in (error.get("status_code"), error.get("code")) if isinstance(s, int) and 400 <= s < 600), None)
    return httpx.Response(status or (400 if error.get("type") == "invalid_request_error" else 502), json={"error": error})


def _add_call(calls: list[dict[str, Any]], places: dict[Any, int], piece: dict[str, Any]) -> None:
    """Tool calls arrive in pieces. Extras are kept, as some providers need them sent back."""
    place = piece.get("index")
    at = places.get(place)
    # Some providers number every call 0, or not at all, and send each one whole.
    if at is None or place is None or (piece.get("id") and calls[at].get("id") and piece["id"] != calls[at]["id"]):
        places[place] = at = len(calls)
        calls.append({"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
    call, function = calls[at], piece.get("function") or {}
    call.update({k: v for k, v in piece.items() if k not in ("index", "function") and v})
    call["function"]["name"] = call["function"]["name"] or function.get("name") or ""
    arguments = function.get("arguments") or ""
    call["function"]["arguments"] += arguments if isinstance(arguments, str) else json.dumps(arguments)


def read_stream(lines: Iterable[str], live: LiveText) -> httpx.Response:
    """Show a streamed completion as it arrives, and return it as the response it would have been unstreamed."""
    live.restart()
    text, calls, places = "", [], {}
    finish = usage = broken = None
    model, done = "", False
    try:
        for line in lines:
            check_stopped()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                broken = _error_response(chunk["error"])
                break
            model = chunk.get("model") or model
            usage = chunk.get("usage") or (chunk.get("x_groq") or {}).get("usage") or usage
            for choice in (chunk.get("choices") or [])[:1]:
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                for piece in delta.get("tool_calls") or []:
                    _add_call(calls, places, piece)
                if isinstance(delta.get("content"), str) and delta["content"]:
                    text += delta["content"]
                    if text.strip():
                        live.add(delta["content"])
    except httpx.RequestError as exc:
        broken = exc
    except (ValueError, KeyError, TypeError, AttributeError):
        return httpx.Response(200, json={})  # not a completion, which the caller reports
    if not broken and not done and finish is None:
        broken = httpx.RemoteProtocolError("the reply broke off")
    if broken and finish is None:
        if calls or len(text) < WORTH_KEEPING:
            if isinstance(broken, httpx.Response):
                return broken
            raise broken
        finish = "length"  # the person can ask for the rest
    message: dict[str, Any] = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = calls
    return httpx.Response(200, json={"model": model, "usage": usage, "choices": [{"finish_reason": finish, "message": message}]})
