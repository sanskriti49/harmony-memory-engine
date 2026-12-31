"""Pasting an API key: whose it is, which model it gets, and that it stays with the person who pasted it."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from app.api import demo
from app.llm import factory
from app.llm.local import LocalBrain
from app.llm.personal import PersonalLLM, acting_for
from app.llm.providers import HOSTED, chat_models, detect_provider, first_choices
from app.main import create_app

ANN, BOB = ({"X-Harmony-Visitor": c * 32} for c in "ab")
GROQ, OPENAI = "gsk_" + "a1" * 20, "sk-proj-" + "b2" * 20


class Provider:
    """A stand-in for a hosted provider that records what it was sent."""

    def __init__(self) -> None:
        self.models = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "whisper-large-v3"]
        self.keys = {GROQ, OPENAI}
        self.failing: dict[str, tuple[int, str]] = {}
        self.refuses: dict[str, str] = {}
        self.thinks_first = False
        self.says = ""
        self.asked: list[tuple[str, dict]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None: ...

            def reply(self, status: int, body: dict) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def key(self) -> str:
                return self.headers.get("Authorization", "").removeprefix("Bearer ")

            def do_GET(self) -> None:
                if self.key() not in outer.keys:
                    return self.reply(401, {"error": {"message": "Invalid API Key"}})
                self.reply(200, {"data": [{"id": m} for m in outer.models]})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.asked.append((self.key(), body))
                if body["model"] in outer.failing:
                    status, message = outer.failing[body["model"]]
                    return self.reply(status, {"error": {"message": message}})
                for name, message in outer.refuses.items():
                    if name in body:
                        return self.reply(400, {"error": {"message": message}})
                room = body.get("max_tokens") or body.get("max_completion_tokens")
                if outer.thinks_first and room < 1000:
                    return self.reply(200, {"choices": [{"finish_reason": "length", "message": {"content": ""}}]})
                self.reply(200, {"choices": [{"finish_reason": "stop", "message": {"content": outer.says or f"from {body['model']}"}}],
                                 "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def provider(monkeypatch):
    p = Provider()
    for name in HOSTED:
        monkeypatch.setitem(factory.DEFAULT_BASE_URLS, name, p.url)
    yield p
    p.server.shutdown()
    p.server.server_close()


@pytest.fixture
def site(make_services, provider):
    svc = make_services(llm=PersonalLLM(LocalBrain(demo=True)))
    svc.cfg = svc.cfg.model_copy(update={"demo_mode": True, "allowed_hosts": "*", "model_settings_access": "off", "llm_provider": "local"})
    client = TestClient(create_app(svc))
    client.svc = svc
    yield client
    svc.close()


def connect(site, who, **body):
    return site.post("/settings/model/key", headers=who, json=body)


def say(site, who, text="Write a haiku about rain"):
    return site.post("/chat", headers=who, json={"user_id": "me", "message": text}).json()["reply"]


@pytest.mark.parametrize("key, name", [
    ("AIza" + "x" * 35, "gemini"), ("AQ.Ab" + "x" * 40, "gemini"), (GROQ, "groq"), (OPENAI, "openai"), ("sk-or-v1-" + "c" * 40, "openrouter"),
    ("sk-ant-api03-" + "d" * 40, "anthropic"), ("xai-" + "e" * 40, "xai"), ("csk-" + "f" * 40, "cerebras"),
    ("sk-" + "0" * 32, ""), ("m" * 32, ""), ("hello", ""), ("", ""),
])
def test_a_key_is_recognised_only_when_its_format_is_certain(key, name):
    assert detect_provider(key) == name


def test_first_choices_are_new_chat_models():
    names = ["gemini-3-flash-lite", "gemini-3.1-flash-lite", "gemini-3.1-flash-image", "gemini-embedding-1", "gemini-3.5-pro"]
    assert chat_models(names) == ["gemini-3-flash-lite", "gemini-3.1-flash-lite", "gemini-3.5-pro"]
    assert first_choices("gemini", chat_models(names))[0] == "gemini-3.1-flash-lite"
    assert first_choices("mistral", ["something-new"]) == ["something-new"]


def test_a_visitor_connects_with_only_a_key(site, provider):
    got = connect(site, ANN, api_key=GROQ).json()
    assert (got["provider"], got["model"], got["own_key"]) == ("groq", "openai/gpt-oss-120b", True)
    assert got["models"] == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"] and got["ms"] >= 0
    assert say(site, ANN) == "from openai/gpt-oss-120b"
    # Switching model needs no key again.
    assert connect(site, ANN, model="openai/gpt-oss-20b").json()["model"] == "openai/gpt-oss-20b"
    assert say(site, ANN) == "from openai/gpt-oss-20b"


def test_one_visitors_key_never_answers_another(site, provider):
    connect(site, ANN, api_key=GROQ)
    before = len(provider.asked)
    assert not say(site, BOB).startswith("from ")
    site.post("/users/me/tune-up", headers=BOB)
    site.svc.engine.flush()
    assert len(provider.asked) == before
    assert site.get("/settings/model", headers=BOB).json()["own_key"] is False
    assert connect(site, BOB, model="openai/gpt-oss-20b").status_code == 422
    site.post("/users/me/tune-up", headers=ANN)
    assert {key for key, _ in provider.asked} == {GROQ}


def test_learning_uses_the_visitors_own_model(site, provider):
    connect(site, ANN, api_key=GROQ)
    say(site, ANN, "I moved to Porto and I play the cello")
    site.svc.engine.flush()
    assert any("EXISTING MEMORIES" in str(body["messages"]) for _, body in provider.asked)


def test_a_key_is_never_shown_and_goes_when_asked(site):
    assert GROQ not in connect(site, ANN, api_key=GROQ).text + site.get("/settings/model", headers=ANN).text
    assert site.request("DELETE", "/settings/model/key", headers=ANN).json()["own_key"] is False
    assert not say(site, ANN).startswith("from ")


def test_a_departed_visitors_key_is_dropped(site, monkeypatch):
    connect(site, ANN, api_key=GROQ)
    assert len(site.svc.llm._own) == 1
    monkeypatch.setattr(demo, "MAX_VISITORS", 1)
    site.get("/users/me/memories", headers=BOB)
    assert site.svc.llm._own == {}


def test_own_keys_do_not_use_up_the_shared_daily_limit(make_services, provider):
    svc = make_services(llm=PersonalLLM(LocalBrain(demo=True)))
    svc.cfg = svc.cfg.model_copy(update={"demo_mode": True, "allowed_hosts": "*", "demo_chats_per_day": 1})
    site = TestClient(create_app(svc))
    connect(site, ANN, api_key=GROQ)
    chat = lambda who: site.post("/chat", headers=who, json={"user_id": "me", "message": "hi there"}).status_code  # noqa: E731
    assert [chat(ANN), chat(ANN), chat(BOB), chat(BOB)] == [200, 200, 200, 429]
    svc.close()


def test_problems_are_explained(site, provider, monkeypatch):
    assert connect(site, ANN, api_key="z" * 32).json() == {"needs_provider": True}
    assert provider.asked == []
    assert "didn't accept" in connect(site, ANN, api_key="gsk_" + "9" * 40).json()["detail"]
    provider.failing = {m: (429, "insufficient_quota: check billing details") for m in provider.models}
    assert "no credit" in connect(site, ANN, api_key=GROQ).json()["detail"]
    assert connect(site, ANN, api_key=GROQ, provider="evil").status_code == 422
    assert connect(site, {}, api_key=GROQ).status_code == 403
    monkeypatch.setattr(demo, "KEYS_PER_MINUTE", 1)
    assert connect(site, BOB, api_key=GROQ).status_code == 422 and connect(site, BOB, api_key=GROQ).status_code == 429


def test_the_next_model_is_tried_when_the_first_is_unavailable(site, provider):
    provider.failing = {"openai/gpt-oss-120b": (404, "model not found")}
    assert connect(site, ANN, api_key=GROQ).json()["model"] == "openai/gpt-oss-20b"


def test_requests_adapt_to_what_a_model_accepts(site, provider):
    provider.models = ["gpt-6-mini"]
    provider.thinks_first = True
    provider.refuses = {"temperature": "Unsupported value: 'temperature' does not support 0 with this model.",
                        "reasoning_effort": "Function tools with reasoning_effort are not supported for this model."}
    assert connect(site, ANN, api_key=OPENAI).json()["model"] == "gpt-6-mini"
    seen = len(provider.asked)
    assert say(site, ANN) == "from gpt-6-mini"
    assert "temperature" not in provider.asked[seen][1]  # remembered, so the refusal isn't repeated


def test_outside_a_demo_the_key_is_the_servers(make_services, provider):
    svc = make_services(llm=LocalBrain())
    web = TestClient(create_app(svc))
    assert connect(web, {}, api_key=GROQ).json()["model"] == "openai/gpt-oss-120b"
    assert svc.cfg.llm_provider == "groq" and say(web, {}) == "from openai/gpt-oss-120b"
    assert web.request("DELETE", "/settings/model/key").json()["provider"] == "local"
    svc.cfg = svc.cfg.model_copy(update={"model_settings_access": "off"})
    assert connect(web, {}, api_key=GROQ).status_code == 403
    svc.close()


def test_acting_for_ends_with_its_block():
    llm = PersonalLLM("shared")
    llm.connect("0" * 24, "own", None)
    with acting_for(f"demo-{'0' * 24}-me"):
        assert llm._current() == ("own", True)
    assert llm._current() == ("shared", False)


def test_all_memories_can_go_while_tasks_stay(site):
    count = lambda: len(site.get("/users/me/memories", headers=ANN).json())  # noqa: E731
    site.post("/users/me/samples", headers=ANN)
    assert count() == 13
    assert site.delete("/users/me/memories?everything=false", headers=ANN).json() == {"deleted_count": 13}
    assert count() == 0 and len(site.get("/users/me/tasks", headers=ANN).json()) == 3


def test_tune_up_asks_the_model_about_a_pair_only_once(site, provider):
    connect(site, ANN, api_key=GROQ)
    site.post("/users/me/samples", headers=ANN)
    tune = lambda: site.post("/users/me/tune-up", headers=ANN).json()  # noqa: E731
    asked = lambda: sum("PAIRS (data)" in str(body["messages"]) for _, body in provider.asked)  # noqa: E731
    provider.says = '{"verdicts": [{"pair": 1, "relation": "conflict", "merged": ""}]}'
    first = tune()
    assert first["used_model"] and first["suggestions"] and asked() == 1
    assert tune()["suggestions"] == first["suggestions"] and asked() == 1
    changed = first["suggestions"][0]["memories"][0]
    site.patch(f"/users/me/memories/{changed['memory_id']}", headers=ANN, json={"expected_revision": 1, "applies_when": "work"})
    tune()
    assert asked() == 2
    site.delete("/users/me/memories?everything=false", headers=ANN)
    assert not any(site.svc.engine.verdicts.values())
