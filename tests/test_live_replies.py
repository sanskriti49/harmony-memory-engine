"""Replies shown as they are written: put back together correctly, whatever the provider does on the way."""

from __future__ import annotations

import json
import threading
import time

import httpx
import pytest

from app.agent.loop import run_agent
from app.agent.tools import ToolContext
from app.llm.base import LLMInvalidOutputError, LLMUnavailableError
from app.llm.fallback import FallbackLLM
from app.llm.openai_compat import OpenAICompatibleProvider
from tests.test_everyday_chat import site  # noqa: F401
from tests.test_workspace import reply, say, values  # noqa: F401

LONG = "All the king's horses and all the king's men. " * 6


def chunk(text=None, finish=None, calls=None, **extra):
    delta = {**({"content": text} if text is not None else {}), **({"tool_calls": calls} if calls else {})}
    return {"model": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}


def sse(*chunks, done=True):
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + ("data: [DONE]\n\n" if done else "")


class Dropped(httpx.SyncByteStream):
    """A connection that breaks after sending this much."""

    def __init__(self, text):
        self.text = text

    def __iter__(self):
        yield self.text.encode()
        raise httpx.ReadError("gone")


def streamed(body):
    headers = {"content-type": "text/event-stream"}
    return httpx.Response(200, headers=headers, stream=body) if isinstance(body, httpx.SyncByteStream) else httpx.Response(200, headers=headers, text=body)


def provider(*answers, name="openai", **options):
    """A provider that gives these answers in turn, and remembers what it was asked."""
    asked, left = [], list(answers)

    def handler(request):
        asked.append(json.loads(request.content))
        answer = left.pop(0) if len(left) > 1 else left[0]
        return answer(asked[-1]) if callable(answer) else answer
    llm = OpenAICompatibleProvider(base_url="https://provider.invalid/v1", api_key="k", model="m", name=name,
                                   transport=httpx.MockTransport(handler), **{"max_retries": 0, **options})
    llm.asked = asked
    return llm


def ask(llm, svc, live=True):
    """Run one reply and return it with what was shown on the way."""
    from datetime import datetime, timezone
    events, now = [], datetime.now(timezone.utc)
    result = run_agent(llm, [{"role": "system", "content": "Hi"}, {"role": "user", "content": "hello"}],
                       ToolContext(svc.engine, "u", "t", now, now.date(), can_read=True, can_write=True), emit=events.append, live=live)
    return result, events


def on_screen(events):
    text = ""
    for e in events:
        text = text + e["text"] if e["type"] == "text" else "" if e["type"] == "restart" else text
    return text


def test_text_is_shown_in_pieces_and_usage_is_counted(svc):
    llm = provider(streamed(": hello\n\n" + sse(chunk(""), chunk("Good "), chunk("morning"), chunk(finish="stop"),
                                                {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2}})))
    result, events = ask(llm, svc)
    assert result.text == "Good morning" == on_screen(events) and not result.truncated
    assert [e["text"] for e in events] == ["Good ", "morning"]
    assert llm.asked[0]["stream"] is True and llm.usage.prompt_tokens["response"] == 7


def test_nothing_is_streamed_unless_someone_is_watching(svc):
    llm = provider(httpx.Response(200, json={"choices": [{"message": {"content": "Hi"}}]}))
    result, events = ask(llm, svc, live=False)
    assert result.text == "Hi" and events == [] and "stream" not in llm.asked[0]
    llm.complete([{"role": "user", "content": "x"}], purpose="extraction")
    assert "stream" not in llm.asked[1]


def test_a_provider_that_ignores_the_request_to_stream_still_answers(svc):
    result, events = ask(provider(httpx.Response(200, json={"choices": [{"message": {"content": "Hi"}}]})), svc)
    assert result.text == "Hi" and events == []


@pytest.mark.parametrize("said, gone", [
    ("Your organization must be verified to stream this model.", {"stream", "stream_options"}),
    ("Extra inputs are not permitted: stream_options", {"stream_options"})])
def test_a_refusal_to_stream_is_worked_around_and_remembered(svc, said, gone):
    def answer(body):
        if gone & set(body):
            return httpx.Response(400, json={"error": {"message": said}})
        return streamed(sse(chunk("Hi"), chunk(finish="stop"))) if body.get("stream") else httpx.Response(200, json={"choices": [{"message": {"content": "Hi"}}]})
    llm = provider(answer)
    assert ask(llm, svc)[0].text == ask(llm, svc)[0].text == "Hi"
    assert len(llm.asked) == 3


CALLS = {
    "in pieces": [[{"index": 0, "id": "a", "type": "function", "function": {"name": "calculate", "arguments": ""}}],
                  [{"index": 0, "function": {"arguments": '{"expression"'}}], [{"index": 0, "function": {"arguments": ': "6*7"}'}}],
                  [{"index": 1, "id": "b", "function": {"name": "calculate", "arguments": '{"expression": "2+2"}'}}]],
    "whole and all numbered 0": [[{"index": 0, "id": "a", "function": {"name": "calculate", "arguments": '{"expression": "6*7"}'}, "extra_content": {"google": {"thought_signature": "s"}}}],
                                 [{"index": 0, "id": "b", "function": {"name": "calculate", "arguments": '{"expression": "2+2"}'}}]],
    "whole and not numbered": [[{"id": "a", "function": {"name": "calculate", "arguments": '{"expression": "6*7"}'}},
                                {"id": "b", "function": {"name": "calculate", "arguments": {"expression": "2+2"}}}]],
}


@pytest.mark.parametrize("pieces", CALLS.values(), ids=CALLS)
def test_tool_calls_are_put_back_together(svc, pieces):
    llm = provider(streamed(sse(chunk("Let me work that out."), *[chunk(calls=p) for p in pieces], chunk(finish="tool_calls"))),
                   streamed(sse(chunk("42 and 4"), chunk(finish="stop"))))
    result, events = ask(llm, svc)
    assert result.text == "42 and 4" == on_screen(events), "the thinking aloud is cleared"
    assert [e["type"] for e in events][:2] == ["text", "restart"]
    assert [e["result"]["result"] for e in events if e.get("status") == "done"] in ([42, 4], ["42", "4"])
    sent = llm.asked[1]["messages"][2]["tool_calls"]
    assert [c["id"] for c in sent] == ["a", "b"] and not any("index" in c for c in sent)
    if "extra_content" in pieces[0][0]:
        assert sent[0]["extra_content"] == {"google": {"thought_signature": "s"}}


def test_a_long_reply_that_breaks_off_is_kept_and_can_be_continued(svc):
    for broken in (streamed(Dropped(sse(chunk(LONG), done=False))), streamed(sse(chunk(LONG), done=False)),
                   streamed(sse(chunk(LONG), {"error": {"code": 503, "message": "overloaded"}}))):
        result, events = ask(provider(broken), svc)
        assert result.text == LONG == on_screen(events) and result.truncated


def test_a_reply_that_breaks_off_at_once_is_asked_for_again(svc, monkeypatch):
    monkeypatch.setattr("app.llm.openai_compat.time.sleep", lambda s: None)
    good = streamed(sse(chunk("Hello there"), chunk(finish="stop")))
    for broken in (streamed(Dropped(sse(chunk("Hel"), done=False))), streamed(sse(chunk("Hel"), {"error": {"code": 503}}))):
        result, events = ask(provider(broken, good, max_retries=1), svc)
        assert result.text == "Hello there" == on_screen(events)
    with pytest.raises(LLMUnavailableError):
        ask(provider(streamed(Dropped(sse(chunk("Hel"), done=False)))), svc)


@pytest.mark.parametrize("body", ["data: nonsense\n\n", 'data: {"choices": [5]}\n\n', sse(chunk(finish="stop")), sse(chunk("Hm"), chunk(finish="content_filter"))])
def test_nonsense_is_an_error_rather_than_a_reply(svc, body):
    with pytest.raises(LLMInvalidOutputError):
        ask(provider(streamed(body)), svc)


def test_a_model_that_only_thought_gets_more_room(svc):
    llm = provider(streamed(sse(chunk(finish="length"))), streamed(sse(chunk("Done"), chunk(finish="stop"))))
    assert ask(llm, svc)[0].text == "Done"
    assert llm.asked[1]["max_completion_tokens"] > llm.asked[0]["max_completion_tokens"]


def test_the_length_limit_still_offers_the_rest(svc):
    result, _ = ask(provider(streamed(sse(chunk("Once upon"), chunk(finish="length")))), svc)
    assert result.text == "Once upon" and result.truncated


def test_the_built_in_engine_takes_over_from_a_half_finished_reply(svc):
    llm = FallbackLLM(provider(streamed(Dropped(sse(chunk("Hel"), done=False)))))
    result, _ = ask(llm, svc)
    assert result.text and not result.text.startswith("Hel")


class Slow(httpx.SyncByteStream):
    """Writes some of a reply, then one word at a time until the connection is closed."""

    def __init__(self, first):
        self.first, self.closed = first, threading.Event()

    def __iter__(self):
        yield sse(chunk(self.first), done=False).encode()
        for _ in range(200):
            time.sleep(0.03)
            yield sse(chunk("more "), done=False).encode()

    def close(self):
        self.closed.set()


def test_stop_keeps_what_was_written_and_hangs_up(site):  # noqa: F811
    body = Slow("The first part. ")
    client = site(provider(streamed(body)))
    events = []
    asking = threading.Thread(target=lambda: events.extend(say(client, "I love filter coffee", turn_id="one")))
    asking.start()
    time.sleep(0.5)
    assert client.post("/chat/stop", json={"user_id": "u", "turn_id": "one"}).json() == {"stopped": True}
    asking.join(5)
    ended = reply(events)
    assert ended["status"] == "stopped" and ended["truncated"] and ended["reply"].startswith("The first part. more")
    assert body.closed.wait(2), "the provider is told to stop writing"
    assert values(client) == set()
    shown = client.get(f"/threads/{ended['thread_id']}/messages", params={"user_id": "u"}).json()["messages"]
    assert shown[1]["content"] == ended["reply"]


def test_the_page_receives_text_before_the_reply(site):  # noqa: F811
    client = site(provider(lambda body: streamed(sse(chunk("Good "), chunk("morning"), chunk(finish="stop"))) if body.get("stream")
                           else httpx.Response(200, json={"choices": [{"message": {"content": "Good morning"}}]})))
    events = say(client, "hello")
    kinds = [e["type"] for e in events]
    assert kinds.index("text") < kinds.index("reply") and on_screen(events) == reply(events)["reply"] == "Good morning"
    assert client.post("/chat", json={"user_id": "u", "message": "hello"}).json()["reply"] == "Good morning"
