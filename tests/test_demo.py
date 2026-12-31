"""The public demo: separate workspaces, sample data, limits, and nothing left behind."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import demo
from app.config import Settings
from app.llm.base import LLMError, ToolTurn
from app.llm.fallback import FallbackLLM
from app.llm.local import LocalBrain
from app.main import create_app
from app.service import _demo_llm

ANN, BOB = ({"X-Harmony-Visitor": c * 32} for c in "ab")


@pytest.fixture
def site(make_services):
    svc = make_services(llm=LocalBrain())
    svc.cfg = svc.cfg.model_copy(update={"demo_mode": True, "allowed_hosts": "*", "model_settings_access": "off"})
    client = TestClient(create_app(svc))
    client.svc = svc
    yield client
    svc.engine.shutdown()


def memories(site, who, user="me"):
    return {m["value"]: m["memory_id"] for m in site.get(f"/users/{user}/memories", headers=who).json()}


def test_a_new_visitor_starts_with_samples_and_a_second_profile_starts_empty(site):
    assert "Name is Maya" in memories(site, ANN)
    assert len(site.get("/users/me/tasks", headers=ANN).json()) == 3
    assert memories(site, ANN, "work") == {}
    assert site.post("/users/me/tune-up", headers=ANN).json()["suggestions"]


def test_visitors_cannot_see_or_change_each_other(site):
    chat = site.post("/chat", headers=ANN, json={"user_id": "me", "message": "Remember that I collect stamps"}).json()
    site.svc.engine.flush()
    mine, theirs = memories(site, ANN), memories(site, BOB)
    assert any("stamps" in value for value in mine) and not any("stamps" in value for value in theirs)
    thread, target = chat["thread_id"], mine["Name is Maya"]
    real_name = f"demo-{hashlib.sha256(('a' * 32).encode()).hexdigest()[:24]}-me"
    assert site.svc.engine.list_memories(real_name)
    for name in ("me", real_name):
        assert not any("stamps" in value for value in memories(site, BOB, name))
        assert site.get(f"/threads/{thread}/messages", params={"user_id": name}, headers=BOB).status_code == 404
        assert site.delete(f"/threads/{thread}", params={"user_id": name}, headers=BOB).status_code == 404
        assert site.delete(f"/users/{name}/memories/{target}", headers=BOB).status_code == 404
        for path, body in ((f"/threads/{thread}/memory-opt-out", {}), ("/chat", {"thread_id": thread, "message": "hi"})):
            assert site.post(path, headers=BOB, json={"user_id": name, **body}).status_code == 404
    assert site.get(f"/threads/{thread}/messages", params={"user_id": "me"}, headers=ANN).status_code == 200


def test_erasing_affects_one_visitor_and_samples_do_not_return(site):
    memories(site, BOB)
    site.delete("/users/me/memories", headers=ANN)
    assert memories(site, ANN) == {} and memories(site, BOB)


@pytest.mark.parametrize("path", ["/docs", "/openapi.json", "/config", "/admin/flush", "//users/me/memories"])
def test_server_wide_pages_are_closed(site, path):
    assert site.get(path, headers=ANN).status_code == 404


@pytest.mark.parametrize("key", [None, "short", "a" * 65, "a/" * 16])
def test_a_random_key_is_required(site, key):
    assert site.get("/users/me/memories", headers={"X-Harmony-Visitor": key} if key else {}).status_code == 400


def test_model_cannot_be_changed(site):
    current = site.get("/settings/model").json()
    assert current["demo"] and not current["can_change"]
    assert site.post("/settings/model", json={"provider": "local"}).status_code in (403, 404)


def test_limits(site, monkeypatch):
    monkeypatch.setattr(demo, "CHATS_PER_MINUTE", 2)
    say = lambda who: site.post("/chat", headers=who, json={"user_id": "me", "message": "hello there"}).status_code  # noqa: E731
    assert [say(ANN), say(ANN), say(ANN), say(BOB)] == [200, 200, 429, 200]
    assert site.post("/users/me/tasks", headers=BOB, content=b"x" * (demo.MAX_BODY + 1)).status_code == 413
    assert site.post("/users/me/tasks", headers=BOB, content=b"not json").status_code == 422


def test_departed_visitors_are_erased(site, monkeypatch):
    memories(site, ANN)
    monkeypatch.setattr(demo, "MAX_VISITORS", 1)
    memories(site, BOB)
    with site.svc.repo._connect() as conn:
        owners = {row[0] for row in conn.execute("SELECT DISTINCT user_id FROM memories")}
        tasks = {row[0] for row in conn.execute("SELECT DISTINCT user_id FROM tasks")}
    assert len(owners) == len(tasks) == 1


def test_the_demo_never_opens_the_real_databases():
    real = Settings(_env_file=None, demo_mode=True)
    shown = demo.demo_settings(real)
    try:
        assert shown.sqlite_path != real.sqlite_path and shown.checkpoint_db_path != real.checkpoint_db_path
        assert Path(shown.demo_folder).is_dir()
    finally:
        demo.remove_demo_data(shown)
    assert not Path(shown.demo_folder).exists()


def test_the_light_search_model_matches_the_original():
    pytest.importorskip("onnxruntime")
    from app.memory.embeddings import OnnxEmbedder, SentenceTransformerEmbedder
    texts = ["Loves filter coffee", "where should we eat? " * 100, "  Olá  "]
    assert np.allclose(OnnxEmbedder().embed(texts), SentenceTransformerEmbedder().embed(texts), atol=1e-4)


class Flaky:
    name, model, generative = "flaky", "m", True

    def __init__(self):
        from app.llm.base import LLMUsage
        self.usage, self.calls, self.down = LLMUsage(), 0, False

    def complete(self, messages, **options):
        self.calls += 1
        if self.down:
            raise LLMError("http_429")
        return '{"memories": []}' if options.get("json_mode") else "From the model."

    def tool_turn(self, messages, **options):
        return ToolTurn(self.complete(messages))


def test_a_used_up_quota_falls_back_to_the_built_in_engine(make_services, monkeypatch):
    primary = Flaky()
    svc = make_services(llm=FallbackLLM(primary))
    ask = lambda text: svc.assistant.run_turn("u", None, text)  # noqa: E731
    assert ask("hello there").reply == "From the model."
    primary.down = True
    result = ask("What's 18% of 2450?")
    assert "441" in result.reply and result.status == "ok"
    calls = primary.calls
    ask("I live in Pune.")
    assert primary.calls == calls and svc.engine.list_memories("u")  # paused, and still learning
    primary.down = False
    monkeypatch.setattr("app.llm.fallback.time.monotonic", lambda: 1e12)
    assert ask("hello again").reply == "From the model."
    svc.engine.shutdown()


@pytest.mark.parametrize("changes", [{"llm_provider": "gemini"}, {"llm_provider": "groq", "llm_allow_inference": True}])
def test_an_unfinished_model_setup_does_not_break_the_demo(changes, monkeypatch):
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    llm, cfg = _demo_llm(Settings(_env_file=None, demo_mode=True, **changes))
    assert llm.name == "local" and cfg.llm_provider == "local"


def test_demo_visitors_are_not_told_to_change_settings():
    for llm in (LocalBrain(demo=True), FallbackLLM(Flaky()).spare):
        assert "Plan my day" in llm.next_step and "Settings" not in llm.next_step
