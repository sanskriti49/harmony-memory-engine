"""The web app's API, driven end to end with the built-in engine."""

from __future__ import annotations

import json
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from app.llm.local import LocalBrain
from app.main import create_app


@pytest.fixture
def web(make_services):
    svc = make_services(llm=LocalBrain())
    client = TestClient(create_app(svc))
    client.svc = svc
    yield client
    svc.engine.shutdown()


def say(web, text, user="u", **extra):
    response = web.post("/chat/stream", json={"user_id": user, "message": text, **extra})
    assert response.status_code == 200, response.text
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def reply(events):
    return next(e for e in events if e["type"] == "reply")


def add(web, value, user="u", **extra):
    response = web.post(f"/users/{user}/memories", json={"value": value, **extra})
    assert response.status_code == 201, response.text
    return response.json()


def values(web, user="u"):
    return {m["value"] for m in web.get(f"/users/{user}/memories").json()}


def test_page_and_assets_are_served_with_a_content_policy(web):
    page = web.get("/")
    assert page.status_code == 200 and "script-src 'self'" in page.headers["content-security-policy"]
    assert web.get("/assets/js/main.js").status_code == 200


def test_licensed_heading_font_is_used_only_when_added(web, monkeypatch, tmp_path):
    monkeypatch.setattr("app.main.HEADING_FONT", tmp_path / "font.woff2")
    assert "url(" not in web.get("/heading-font.css").text
    (tmp_path / "font.woff2").write_bytes(b"font")
    assert "url(/assets/fonts/tomato-grotesk.woff2)" in web.get("/heading-font.css").text


def test_stream_reports_progress_reply_and_what_was_learned(web):
    events = say(web, "My name is Priya and I live in Pune")
    kinds = [e["type"] for e in events]
    assert kinds.index("step") < kinds.index("reply") < kinds.index("learned") and kinds[-1] == "done"
    learned = next(e for e in events if e["type"] == "learned")
    assert {c["value"] for c in learned["changes"]} == {"Name is Priya", "Lives in Pune"}

    thread = reply(events)["thread_id"]
    moved = next(e for e in say(web, "I live in Mumbai now", thread_id=thread) if e["type"] == "learned")
    assert [(c["op"], c["value"], c["previous"]) for c in moved["changes"]] == [("updated", "Lives in Mumbai", "Lives in Pune")]
    assert "Mumbai" in reply(say(web, "Where do I live?"))["reply"]


def test_a_saved_unit_preference_changes_the_answer(web):
    say(web, "I prefer kilometres for running distances")
    assert "16.09 km" in reply(say(web, "How far is a 10 mile run?"))["reply"]


def test_sensitive_details_are_reported_as_withheld_not_saved(web):
    events = say(web, "I have diabetes")
    assert values(web) == set()
    assert "diabetes" not in json.dumps(next(e for e in events if e["type"] == "learned"))
    assert web.post("/users/u/memories", json={"value": "Takes insulin for diabetes"}).status_code == 422


def test_tasks_added_in_chat_and_directly(web):
    say(web, "Remind me to call the plumber tomorrow")
    web.post("/users/u/tasks", json={"title": "Send the invoice next Friday", "today": "2026-07-15"})
    tasks = {t["title"]: t for t in web.get("/users/u/tasks").json()}
    assert set(tasks) == {"Call the plumber", "Send the invoice"} and tasks["Send the invoice"]["due_on"] == "2026-07-24"
    url = f"/users/u/tasks/{tasks['Send the invoice']['task_id']}"
    assert web.patch(url, json={"status": "done"}).json()["status"] == "done"
    assert web.patch(url, json={"due_on": None}).json()["due_on"] is None
    assert web.patch(url.replace("/u/", "/other/"), json={"status": "open"}).status_code == 404
    assert web.delete(url.replace("/u/", "/other/")).status_code == 404
    assert web.delete(url).status_code == 200


def test_guest_chats_cannot_read_or_write(web):
    add(web, "Lives in Oslo")
    first = reply(say(web, "Remind me to buy milk tomorrow", guest=True))
    assert first["guest"] and web.get("/users/u/tasks").json() == []
    assert "Oslo" not in reply(say(web, "Where do I live?", guest=True, thread_id=first["thread_id"]))["reply"]


def test_edit_history_and_restore(web):
    memory = add(web, "Plays the cello")
    url = f"/users/u/memories/{memory['memory_id']}"
    edited = web.patch(url, json={"expected_revision": memory["revision"], "value": "Plays the cello and piano"}).json()
    assert edited["value"] == "Plays the cello and piano"
    assert [v["value"] for v in web.get(url + "/history").json()["previous"]] == ["Plays the cello"]
    assert web.patch(url, json={"expected_revision": memory["revision"], "value": "x y"}).status_code == 409
    assert web.get(url.replace("/u/", "/other/") + "/history").status_code == 404
    assert web.post("/users/u/memories", json={"value": "plays the cello and piano"}).status_code == 409


def test_forgetting_erases_earlier_versions_too(web):
    memory = add(web, "Plays the cello")
    url = f"/users/u/memories/{memory['memory_id']}"
    web.patch(url, json={"expected_revision": 1, "value": "Plays the piano"})
    web.delete(url)
    with web.svc.repo._connect() as connection:
        rows = [tuple(r) for r in connection.execute("SELECT * FROM memory_versions")]
    assert "cello" not in repr(rows)


def test_erase_everything_and_opt_out_remove_tasks(web):
    events = say(web, "Remind me to call the plumber tomorrow")
    web.post("/users/u/tasks", json={"title": "Added by hand"})
    web.post(f"/threads/{reply(events)['thread_id']}/memory-opt-out", json={"user_id": "u"})
    assert [t["title"] for t in web.get("/users/u/tasks").json()] == ["Added by hand"]
    add(web, "Lives in Oslo")
    web.delete("/users/u/memories")
    assert web.get("/users/u/tasks").json() == [] and values(web) == set()


def test_declining_to_save_does_not_delete_an_earlier_memory(web):
    thread = reply(say(web, "I live in Pune"))["thread_id"]
    say(web, "Don't remember this: I like snails", thread_id=thread)
    assert values(web) == {"Lives in Pune"}


def test_vague_forget_request_offers_only_related_memories(web):
    thread = reply(say(web, "My name is Zoe. I live in Oslo. I love trail running. I love running on beaches."))["thread_id"]
    asked = reply(say(web, "forget the running stuff", thread_id=thread))
    labels = {o["label"] for o in asked["clarification"]["options"]}
    assert len(labels) == 2 and all("running" in label for label in labels)
    say(web, "all", thread_id=thread)
    assert values(web) == {"Name is Zoe", "Lives in Oslo"}


def test_passport_round_trip(web):
    add(web, "Lives in Oslo")
    add(web, "Prefers kilometres", kind="preference", applies_when="distances")
    passport = web.get("/users/u/passport").json()
    assert "Lives in Oslo" in passport["brief"]
    items = [*passport["memories"], {"value": "My password is hunter2"}]
    result = web.post("/users/new/passport", json={"memories": items}).json()
    assert result == {"added": 2, "already_saved": 0, "not_allowed": 1}
    assert web.post("/users/new/passport", json={"memories": passport["memories"]}).json()["already_saved"] == 2


def test_tune_up_apply_dismiss_and_stale_guard(web):
    add(web, "Likes coriander", kind="preference")
    second = add(web, "Dislikes coriander", kind="preference")
    suggestion = web.post("/users/u/tune-up").json()["suggestions"][0]
    action = next(a for a in suggestion["actions"] if a["targets"][0]["memory_id"] == second["memory_id"])
    stale = {**action, "targets": [{**action["targets"][0], "revision": 9}]}
    assert web.post("/users/u/tune-up/apply", json=stale).status_code == 409
    web.post(f"/users/u/tune-up/{suggestion['id']}/dismiss")
    assert web.post("/users/u/tune-up").json()["suggestions"] == []
    assert web.post("/users/u/tune-up/apply", json=action).status_code == 200
    assert values(web) == {"Likes coriander"}


def test_recall_preview_and_map(web):
    add(web, "Likes trail running", kind="preference")
    add(web, "Likes running trail races", kind="preference")
    assert web.get("/users/u/memory-map").json()["links"]
    results = web.get("/users/u/recall", params={"q": "trail running tips"}).json()["results"]
    assert results[0]["recalled"] and results[0]["reasons"]
    assert web.get("/users/u/recall", params={"q": " "}).status_code == 422


def test_conversations_belong_to_their_user(web):
    thread = reply(say(web, "I live in Pune"))["thread_id"]
    assert [t["thread_id"] for t in web.get("/users/u/threads").json()] == [thread]
    assert web.get(f"/threads/{thread}/messages", params={"user_id": "u"}).json()["messages"][0]["content"] == "I live in Pune"
    assert web.get(f"/threads/{thread}/messages", params={"user_id": "other"}).status_code == 404
    assert web.post("/chat/stream", json={"user_id": "other", "thread_id": thread, "message": "hi"}).status_code == 404


def test_expiry_date_keeps_the_memory_through_that_day(web):
    tomorrow = date.today() + timedelta(days=1)
    add(web, "Conference pass", kind="event", expires_on=tomorrow.isoformat())
    assert values(web) == {"Conference pass"}


# --- model settings and request guard ------------------------------------------

def test_model_settings_explain_what_is_missing(web):
    def connect(**body):
        return web.post("/settings/model", json=body)

    assert "API key" in connect(provider="openai", model="m").json()["detail"]
    assert "server address" in connect(provider="openai_compatible", model="m").json()["detail"]
    assert "Choose a model" in connect(provider="groq", api_key="k").json()["detail"]
    assert connect(provider="local").json()["provider"] == "local"


def test_a_saved_key_never_leaves_its_provider(web, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    asked = []

    def fake_get(url, **kwargs):
        asked.append((url, kwargs["headers"]))
        raise __import__("httpx").ConnectError("offline")

    monkeypatch.setattr("app.api.workspace.httpx.get", fake_get)
    web.post("/settings/model/options", json={"provider": "openai", "base_url": "https://evil.invalid"})
    web.post("/settings/model/options", json={"provider": "openai_compatible", "base_url": "https://evil.invalid"})
    assert asked[0][0].startswith("https://api.openai.com/") and "environment-key" in asked[0][1]["Authorization"]
    assert asked[1] == ("https://evil.invalid/models", {})


def test_model_settings_can_be_locked(web):
    web.svc.cfg = web.svc.cfg.model_copy(update={"model_settings_access": "off"})
    assert web.post("/settings/model", json={"provider": "local"}).status_code == 403
    assert web.get("/settings/model").json()["can_change"] is False


@pytest.mark.parametrize(("host", "status"), [
    ("localhost:8000", 200), ("127.0.0.1:8000", 200), ("192.168.1.5:8000", 200), ("[::1]:8000", 200),
    ("evil.example", 403), ("127.0.0.1.evil.example", 403),
])
def test_only_expected_host_names_are_answered(web, host, status):
    assert web.get("/health", headers={"host": host}).status_code == status


def test_other_sites_cannot_make_changes(web):
    headers = {"sec-fetch-site": "cross-site"}
    assert web.post("/users/u/memories", json={"value": "Planted"}, headers=headers).status_code == 403
    assert web.post("/users/u/memories", content='{"value":"Planted"}', headers={"content-type": "text/plain"}).status_code == 422
