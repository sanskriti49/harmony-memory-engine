"""The everyday things: long replies, Undo, reminders with a time, Stop, Try again, and several people at once."""

from __future__ import annotations

import json
import threading
import time
from datetime import date, datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agent.dates import TaskWords, find_time, next_due, read_task
from app.llm.base import LLMInvalidOutputError, LLMUnavailableError, ToolTurn
from app.llm.fallback import FallbackLLM
from app.llm.local import LocalBrain
from app.llm.openai_compat import OpenAICompatibleProvider
from app.main import create_app
from tests.test_workspace import reply, say, values, web  # noqa: F401

NOW = datetime(2027, 1, 1, 14, 0)  # a Friday


class Writer(LocalBrain):
    """A connected model whose replies the test decides. It learns as the built-in engine does."""

    generative = True

    def __init__(self, answer) -> None:
        super().__init__()
        self.answer, self.asked = answer, []

    def tool_turn(self, messages, **options):
        self.asked.append(messages)
        return self.answer(messages)


@pytest.fixture
def site(make_services):
    opened = []

    def _open(llm, **options):
        svc = make_services(llm=llm, **options)
        client = TestClient(create_app(svc))
        client.svc = svc
        opened.append(svc)
        return client
    yield _open
    for svc in opened:
        svc.engine.shutdown()


# --- long replies ---------------------------------------------------------------

def provider(finish, text="Once upon a time"):
    return OpenAICompatibleProvider(base_url="https://provider.invalid/v1", api_key="k", model="m", max_retries=0, transport=httpx.MockTransport(
        lambda _: httpx.Response(200, json={"choices": [{"finish_reason": finish, "message": {"content": text}}]})))


def test_a_reply_that_reaches_the_length_limit_is_shown_and_marked(site):
    answer = reply(say(site(provider("length")), "Tell me a long story"))
    assert (answer["status"], answer["reply"], answer["truncated"]) == ("ok", "Once upon a time", True)
    assert reply(say(site(provider("stop"), db_name="b.db"), "Tell me a story"))["truncated"] is False


def test_half_a_json_answer_and_an_empty_one_are_still_refused():
    for llm, options in ((provider("length", '{"a":'), {"json_mode": True}), (provider("length", " "), {}), (provider("content_filter"), {})):
        with pytest.raises(LLMInvalidOutputError):
            llm.complete([{"role": "user", "content": "json"}], purpose="response", **options)


@pytest.mark.parametrize("error, paused", [(LLMInvalidOutputError("odd"), False), (LLMUnavailableError("response: http_400"), False),
                                           (LLMUnavailableError("response: http_429"), True), (LLMUnavailableError("timeout"), True)])
def test_one_message_the_model_cannot_answer_does_not_switch_everyone_over(error, paused):
    class Once:
        name, usage, failed = "once", LocalBrain().usage, False

        def tool_turn(self, messages, **options):
            if not self.failed:
                self.failed = True
                raise error
            return ToolTurn("From the model.")

    llm = FallbackLLM(Once())
    ask = lambda: llm.tool_turn([{"role": "system", "content": ""}, {"role": "user", "content": "hello"}], tools=[], purpose="response").text  # noqa: E731
    assert ask() != "From the model."
    assert (ask() != "From the model.") is paused


# --- undo -------------------------------------------------------------------------

def test_undo_forgets_what_was_learned_and_leaves_every_chat_alone(web):  # noqa: F811
    say(web, "Help me plan a trip to Porto")
    thread = reply(say(web, "I love filter coffee"))["thread_id"]
    memory = web.get("/users/u/memories").json()[0]["memory_id"]
    assert web.delete(f"/users/u/memories/{memory}", params={"keep_chats": True}).status_code == 200
    assert values(web) == set() and len(web.get("/users/u/threads").json()) == 2
    assert web.get(f"/threads/{thread}/messages", params={"user_id": "u"}).json()["messages"][0]["content"] == "I love filter coffee"
    source = web.svc.repo.recent_messages("u", thread)[0]["message_id"]
    web.svc.engine.process_messages("u", thread, [source])
    assert values(web) == set()  # it can't be learned from the same message again


def test_forgetting_from_the_memory_page_still_clears_the_chats(web):  # noqa: F811
    say(web, "I love filter coffee")
    web.delete(f"/users/u/memories/{web.get('/users/u/memories').json()[0]['memory_id']}")
    assert web.get("/users/u/threads").json() == []


# --- reminders --------------------------------------------------------------------

@pytest.mark.parametrize("text, label, day", [
    ("at 6pm", "at 6pm", 1), ("at 9:30", "at 9:30", 2), ("by 5 p.m.", "by 5 p.m.", 1), ("15:45", "at 15:45", 1), ("at noon", "at noon", 2),
    ("at 5", "at 5", 1), ("at 1", "at 1", 2), ("in 2 hours", "at 16:00", 1), ("in half an hour", "at 14:30", 1), ("in 11 hours", "at 01:00", 2),
])
def test_times_are_read_with_the_day_they_next_come_round(text, label, day):
    found = find_time(text, NOW)
    assert (found.label, found.day) == (label, date(2027, 1, day))


@pytest.mark.parametrize("text", ["look at 3 flats", "meet Sam at 5 Park Road", "buy 2 lamps", "at 25:00", "13pm", "in 2 weeks"])
def test_other_numbers_are_not_times(text):
    assert find_time(text, NOW) is None


def remind(web, text):  # noqa: F811
    answer = reply(say(web, text))["reply"]
    task = web.get("/users/u/tasks").json()[0]
    return task["title"], task["due_on"], task["repeats"], answer, task["due_time"]


def test_reminders_with_a_time_are_saved(web):  # noqa: F811
    def due(text):
        return find_time(text, web.svc_now()).day.isoformat()
    from datetime import timezone
    web.svc_now = lambda: datetime.now(timezone.utc)
    title, day, _, answer, time = remind(web, "Remind me at 6pm to take the bins out")
    assert (title, day, time) == ("Take the bins out", due("at 6pm"), "18:00") and "at 18:00" in answer
    web.delete("/users/u/memories")
    title, day, _, _, time = remind(web, "Remind me in 2 hours to stretch")
    assert title == "Stretch" and day == due("in 2 hours") and time
    web.delete("/users/u/memories")
    title, day, _, _, time = remind(web, "Remind me tomorrow at 5pm to call mum")
    assert (title, day, time) == ("Call mum", (web.svc_now().date() + timedelta(days=1)).isoformat(), "17:00")
    web.delete("/users/u/memories")
    title, day, repeats, _, time = remind(web, "Remind me every Monday at 8am to water the plants")
    assert (title, repeats, date.fromisoformat(day).weekday(), time) == ("Water the plants", "weekly", 0, "08:00")


def test_every_two_weeks_repeats_and_other_intervals_are_owned_up_to(web):  # noqa: F811
    title, _, repeats, answer, _ = remind(web, "Remind me to pay rent every 2 weeks")
    assert (title, repeats) == ("Pay rent", "fortnightly") and "every 2 weeks" in answer
    web.delete("/users/u/memories")
    _, _, repeats, answer, _ = remind(web, "Remind me to change the filter every 3 months")
    assert repeats is None and "won't come back by itself" in answer
    assert read_task("Bins every other Monday", NOW) == TaskWords("Bins", date(2027, 1, 4), None, "fortnightly")
    assert next_due("fortnightly", date(2027, 1, 4), date(2027, 1, 4), date(2027, 1, 20)) == date(2027, 2, 1)
    assert web.post("/users/u/tasks", json={"title": "Bins", "repeats": "fortnightly"}).status_code == 201


def test_a_reminder_it_cannot_read_says_nothing_was_saved(web):  # noqa: F811
    assert "nothing was saved" in reply(say(web, "Remind me later"))["reply"]
    assert web.get("/users/u/tasks").json() == []


# --- stop and try again -------------------------------------------------------------

def start(client, turn, text, **extra):
    """Send a message from another thread. Returns the events it will have received, and the thread to wait for."""
    events = []
    sender = threading.Thread(target=lambda: events.extend(say(client, text, turn_id=turn, **extra)))
    sender.start()
    return events, sender


def wait_for(check, seconds=5.0):
    until = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < until, "it never happened"
        time.sleep(0.01)


def test_stop_ends_the_turn_at_once_and_the_chat_carries_on(site):
    release = threading.Event()

    def answer(messages):
        if "slow" in messages[-1]["content"]:
            release.wait(10)
        return ToolTurn("Done.")
    llm = Writer(answer)
    client = site(llm)
    try:
        events, sender = start(client, "one", "I live in Pune, and this is slow")
        wait_for(lambda: llm.asked)
        assert client.post("/chat/stop", json={"user_id": "someone-else", "turn_id": "one"}).json() == {"stopped": False}
        stopped = time.monotonic()
        assert client.post("/chat/stop", json={"user_id": "u", "turn_id": "one"}).json() == {"stopped": True}
        sender.join(5)
        assert time.monotonic() - stopped < 2
        ended = reply(events)
        assert (ended["status"], ended["reply"]) == ("stopped", None) and values(client) == set()
        assert next(e for e in events if e["type"] == "started")["thread_id"] == ended["thread_id"]

        assert reply(say(client, "And now?", thread_id=ended["thread_id"]))["reply"] == "Done."
        assert len(client.get("/users/u/threads").json()) == 1
        shown = client.get(f"/threads/{ended['thread_id']}/messages", params={"user_id": "u"}).json()["messages"]
        assert [m["content"] for m in shown if m["content"]] == ["I live in Pune, and this is slow", "And now?", "Done."]
        assert client.post("/chat/stop", json={"user_id": "u", "turn_id": "one"}).json() == {"stopped": False}  # long over
    finally:
        release.set()


def test_nothing_is_saved_when_remember_is_stopped(site):
    release, asked = threading.Event(), threading.Event()

    class SlowReader(Writer):
        def complete(self, messages, **options):
            asked.set()
            release.wait(10)
            return super().complete(messages, **options)

    client = site(SlowReader(lambda messages: ToolTurn("Saved.")))
    try:
        events, sender = start(client, "one", "Remember that I live in Pune")
        assert asked.wait(5)
        client.post("/chat/stop", json={"user_id": "u", "turn_id": "one"})
        sender.join(5)
        assert reply(events)["status"] == "stopped"
    finally:
        release.set()
    time.sleep(0.1)
    assert values(client) == set()


def test_try_again_replaces_the_message_that_got_no_reply(site):
    down = [True]

    def answer(messages):
        if down[0]:
            raise LLMUnavailableError("http_500")
        return ToolTurn("Here you go.")
    llm = Writer(answer)
    client = site(llm)
    first = reply(say(client, "Plan a picnic"))
    assert first["status"] == "degraded" and "couldn't generate" in first["reply"]
    down[0] = False
    thread = {"thread_id": first["thread_id"]}
    assert reply(say(client, "Plan a picnic", replaces=first["message_id"], **thread))["reply"] == "Here you go."
    assert [m["content"] for m in llm.asked[-1] if m["role"] != "system"] == ["Plan a picnic"]
    # Only a message still waiting for its reply can be replaced.
    answered = client.svc.repo.recent_messages("u", first["thread_id"], limit=2)[0]["message_id"]
    say(client, "And drinks?", replaces=answered, **thread)
    assert [m["content"] for m in llm.asked[-1] if m["role"] != "system"] == ["Plan a picnic", "Here you go.", "And drinks?"]


def test_stopping_a_reply_does_not_use_up_a_demo_visitors_messages(site, monkeypatch):
    monkeypatch.setattr("app.api.demo.CHATS_PER_MINUTE", 1)
    svc = site(LocalBrain()).svc
    svc.cfg = svc.cfg.model_copy(update={"demo_mode": True, "allowed_hosts": "*"})
    visitor = TestClient(create_app(svc), headers={"X-Harmony-Visitor": "a" * 32})
    for _ in range(3):
        assert visitor.post("/chat/stop", json={"user_id": "me", "turn_id": "x"}).json() == {"stopped": False}
    assert visitor.post("/chat", json={"user_id": "me", "message": "hello"}).status_code == 200


# --- several people at once -----------------------------------------------------------

def test_people_do_not_wait_for_each_others_learning_but_one_persons_stays_in_order(site):
    running, together, order = [], [0], []
    lock = threading.Lock()

    class Reader(Writer):
        def complete(self, messages, **options):
            text = json.loads(messages[-1]["content"].partition("NEW USER MESSAGE(S):\n")[2])[0]
            person = text.split()[2]
            with lock:
                assert person not in running, "one person's messages must not overlap"
                running.append(person)
                together[0] = max(together[0], len(running))
                order.append(text)
            time.sleep(0.15)
            with lock:
                running.remove(person)
            return '{"memories": []}'

    client = site(Reader(lambda messages: ToolTurn("Okay.")), mode="background")
    engine = client.svc.engine
    for step in range(3):
        for person in ("ann", "bob", "cat"):
            client.svc.assistant.run_turn(person, None, f"I am {person} number {step}")
    engine.flush()
    assert together[0] > 1 and len(order) == 9 and engine.stats["jobs_done"] == 9
    for person in ("ann", "bob", "cat"):
        assert [t for t in order if person in t] == [f"I am {person} number {n}" for n in range(3)]
