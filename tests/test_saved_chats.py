"""Saved chats: kept only when asked for, never with anything private in them, and gone when something is forgotten."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.llm.local import LocalBrain
from app.llm.mock import ScriptedLLM
from app.main import create_app
from app.storage.sqlite_repo import REDACTED_PLACEHOLDER, VOLATILE_PLACEHOLDER
from tests.conftest import extraction, prop
from tests.test_accounts import SECRET, browser, sign_up, start, svc  # noqa: F401
from tests.test_workspace import add, reply, say, values, web  # noqa: F401


def keep(client, on=True, user="u"):
    return client.patch(f"/users/{user}/preferences", json={"save_chats": on})


def restart(client):
    """What a restart does to chat text: only what was written down is left."""
    client.svc.repo._transcript.clear()
    client.svc.repo._thread_labels.clear()


def chats(client, user="u", **params):
    return client.get(f"/users/{user}/threads", params=params).json()


def texts(client, thread, user="u"):
    return [m["content"] for m in client.get(f"/threads/{thread}/messages", params={"user_id": user}).json()["messages"]]


def on_disk(client, user="u"):
    with client.svc.repo._connect() as conn:
        return [r["content"] for r in conn.execute("SELECT content FROM messages WHERE user_id = ? ORDER BY thread_id, idx", (user,))
                if r["content"] not in (VOLATILE_PLACEHOLDER, REDACTED_PLACEHOLDER)]


def talk(client, text, thread=None, **extra):
    return reply(say(client, text, **({"thread_id": thread} if thread else {}), **extra))["thread_id"]


def test_nothing_is_written_unless_asked(web):
    thread = talk(web, "What is the tallest mountain?")
    assert on_disk(web) == [] and chats(web)
    restart(web)
    assert chats(web) == [] and not any(texts(web, thread))


def test_a_saved_chat_outlasts_a_restart_and_carries_on(web):
    keep(web)
    thread = talk(web, "Help me plan a picnic")
    before = texts(web, thread)
    assert len(before) == 2 and all(before)
    restart(web)
    assert [(c["thread_id"], c["title"], c["message_count"]) for c in chats(web)] == [(thread, "Help me plan a picnic", 2)]
    assert texts(web, thread) == before
    talk(web, "What is 12 times 12?", thread)
    assert chats(web)[0]["title"] == "Help me plan a picnic" and chats(web)[0]["message_count"] == 4
    assert [m["content"] for m in web.svc.repo.recent_messages("u", thread, for_model=True)][:2] == before


def test_turning_it_on_saves_open_chats_and_off_erases_them(web):
    thread = talk(web, "Help me plan a picnic")
    web.patch(f"/threads/{thread}", json={"user_id": "u", "title": "Picnic", "pinned": True})
    private = talk(web, "Something between us", guest=True)
    health = talk(web, "I was diagnosed with asthma")
    assert keep(web).json()["save_chats"] is True
    restart(web)
    assert [(c["thread_id"], c["title"], c["pinned"]) for c in chats(web)] == [(thread, "Picnic", True)]
    assert private and health and not any("asthma" in t or "between us" in t for t in on_disk(web))
    assert keep(web, False).json()["save_chats"] is False
    assert on_disk(web) == [] and chats(web) == []
    with web.svc.repo._connect() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM threads WHERE title IS NOT NULL OR pinned = 1").fetchone()["n"] == 0


@pytest.mark.parametrize("text", ["I was diagnosed with asthma last year", "my password is hunter2", "I owe £4,000 on my loan", "My daughter starts primary school"])
def test_private_messages_and_their_replies_are_left_out(web, text):
    keep(web)
    thread = talk(web, "Help me plan a picnic")
    talk(web, text, thread)
    talk(web, "What is 12 times 12?", thread)
    assert all(texts(web, thread)), "still readable while the server is up"
    restart(web)
    shown = web.get(f"/threads/{thread}/messages", params={"user_id": "u"}).json()["messages"]
    assert [bool(m["content"]) for m in shown] == [True, True, False, False, True, True]
    assert [m["left_out"] for m in shown] == [False, False, True, False, False, False]
    assert text not in on_disk(web)


def test_a_message_the_model_calls_private_is_taken_back_out(make_services):
    svc = make_services(llm=ScriptedLLM())
    svc.repo.save_preferences("u", {"save_chats": True})
    client = TestClient(create_app(svc))
    client.svc = svc
    svc.llm.add("extraction", extraction(prop(key="note", value="Goes to the clinic on Mondays", evidence="the usual place on Mondays", sensitive=["health"])))
    talk(client, "I go to the usual place on Mondays")
    assert on_disk(client) == []


def test_private_chats_and_off_the_record_ones_are_never_saved(web):
    keep(web)
    talk(web, "Something between us", guest=True)
    thread = talk(web, "Help me plan a picnic")
    assert len(on_disk(web)) == 2
    web.post(f"/threads/{thread}/memory-opt-out", json={"user_id": "u"})
    talk(web, "And a cake", thread)
    assert on_disk(web) == []


def test_forgetting_one_memory_clears_its_chat_and_repeats_but_not_the_rest(web):
    keep(web)
    learned = talk(web, "I love filter coffee")
    other = talk(web, "Help me plan a picnic")
    talk(web, "Should I bring filter coffee, since I love it?", other)
    talk(web, "What is 12 times 12?", other)
    memory = next(m for m in web.get("/users/u/memories").json() if "coffee" in m["value"])
    restart(web)
    web.delete(f"/users/u/memories/{memory['memory_id']}")
    assert not any("coffee" in t for t in on_disk(web)), on_disk(web)
    assert [c["thread_id"] for c in chats(web)] == [other] and learned != other
    assert [bool(t) for t in texts(web, other)] == [True, True, False, False, True, True]
    # It can still be read, but not by the model, in case it says the same thing in other words.
    assert web.svc.repo.recent_messages("u", other, for_model=True) == []
    assert all(m["unread"] for m in web.get(f"/threads/{other}/messages", params={"user_id": "u"}).json()["messages"])
    say(web, "What is 12 times 12?", thread_id=other)
    assert len(web.svc.repo.recent_messages("u", other, for_model=True)) == 2
    assert values(web) == set()


def test_undo_leaves_saved_chats_alone(web):
    keep(web)
    talk(web, "I love filter coffee")
    memory = web.get("/users/u/memories").json()[0]
    web.delete(f"/users/u/memories/{memory['memory_id']}?keep_chats=true")
    assert len(on_disk(web)) == 2 and values(web) == set()


def test_asking_to_forget_in_a_chat_clears_that_chat(web):
    keep(web)
    talk(web, "I love filter coffee")
    other, here = talk(web, "Help me plan a picnic"), talk(web, "What is 12 times 12?")
    say(web, "Forget that I love filter coffee", thread_id=here)
    assert values(web) == set()
    restart(web)
    assert [c["thread_id"] for c in chats(web)] == [other]


def test_forgetting_something_unknown_does_not_cost_the_other_chats(web):
    keep(web)
    other, here = talk(web, "Help me plan a picnic"), talk(web, "What is 12 times 12?")
    say(web, "Forget that I play the trombone", thread_id=here)
    restart(web)
    assert [c["thread_id"] for c in chats(web)] == [other]


@pytest.mark.parametrize("path, still_on", [("/users/u/memories?everything=false", True), ("/users/u/memories", False)])
def test_erasing_all_memories_or_everything_erases_every_saved_chat(web, path, still_on):
    keep(web)
    talk(web, "I love filter coffee")
    thread = talk(web, "Help me plan a picnic")
    web.patch(f"/threads/{thread}", json={"user_id": "u", "title": "Picnic"})
    web.delete(path)
    assert on_disk(web) == [] and chats(web) == []
    assert web.get("/users/u/preferences").json()["save_chats"] is still_on


def test_deleting_a_chat_erases_it_and_only_it(web):
    keep(web)
    gone, stays = talk(web, "Help me plan a picnic"), talk(web, "What is 12 times 12?")
    web.delete(f"/threads/{gone}", params={"user_id": "u"})
    restart(web)
    assert [c["thread_id"] for c in chats(web)] == [stays] and "Help me plan a picnic" not in on_disk(web)


def test_resetting_settings_keeps_saved_chats(web):
    keep(web)
    talk(web, "Help me plan a picnic")
    web.patch("/users/u/preferences", json={"tone": "warm"})
    after = web.delete("/users/u/preferences").json()
    assert after["save_chats"] is True and after["tone"] == "balanced" and len(on_disk(web)) == 2


def test_names_and_pins_are_saved_but_not_private_ones(web):
    keep(web)
    thread = talk(web, "Help me plan a picnic")
    restart(web)
    label = lambda **changes: web.patch(f"/threads/{thread}", json={"user_id": "u", **changes})  # noqa: E731
    assert label(title="Picnic", pinned=True).status_code == 200
    assert label(title="My asthma diagnosis").status_code == 422
    restart(web)
    assert (chats(web)[0]["title"], chats(web)[0]["pinned"]) == ("Picnic", True)
    assert label(title="").status_code == 200 and chats(web)[0]["title"] == "Help me plan a picnic"
    assert web.patch(f"/threads/{thread}", json={"user_id": "someone", "title": "Mine"}).status_code == 404


def test_saved_chats_can_be_searched_in_any_case_and_language(web):
    keep(web)
    first, second = talk(web, "Où est la GARE de Lyon, près de l'Église?"), talk(web, "Is 100% cotton_wool warm?")
    web.patch(f"/threads/{second}", json={"user_id": "u", "title": "Winter Clothes"})
    restart(web)
    found = lambda q: [c["thread_id"] for c in chats(web, q=q)]  # noqa: E731
    assert found("gare") == found("église") == [first]
    assert found("100%") == found("cotton_") == found("winter clothes") == [second]
    assert found("100_") == found("zebra") == []
    assert "GARE" in chats(web, q="gare")[0]["excerpt"]


def test_older_chats_can_be_reached_and_pinned_ones_always_show(web):
    keep(web)
    made = [talk(web, f"What is {n} times 7?") for n in range(5)]
    web.patch(f"/threads/{made[0]}", json={"user_id": "u", "pinned": True})
    restart(web)
    assert {c["thread_id"] for c in chats(web, limit=3)} == {made[0], made[3], made[4]}
    assert len(chats(web, limit=10)) == 5
    assert web.get("/users/u/threads?limit=0").status_code == 422


def test_people_cannot_see_each_others_saved_chats(web):
    keep(web)
    thread = talk(web, "Help me plan a picnic")
    assert chats(web, user="v") == [] and chats(web, user="v", q="picnic") == []
    assert web.get(f"/threads/{thread}/messages", params={"user_id": "v"}).status_code == 404


def test_only_accounts_can_save_chats_on_a_shared_server(start):  # noqa: F811
    me = browser(start())
    assert keep(me, user="me").status_code == 403
    assert me.patch("/users/me/preferences", json={"tone": "warm"}).status_code == 200
    sign_up(me)
    assert keep(me, user="me").status_code == 200
    thread = reply(say(me, "Help me plan a picnic", user="me"))["thread_id"]
    again = browser(start(), "b")  # a real restart, and another device
    again.post("/session", json={"username": "sam", "password": SECRET})
    assert [c["thread_id"] for c in chats(again, user="me")] == [thread]
    assert texts(again, thread, user="me")[0] == "Help me plan a picnic"
    again.post("/session/close", json={"password": SECRET})
    with again.svc.repo._connect() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM messages WHERE content = ?", ("Help me plan a picnic",)).fetchone()["n"] == 0


def test_a_database_from_before_saved_chats_still_opens(tmp_path):
    import sqlite3

    from app.storage.sqlite_repo import SQLiteMemoryRepository
    SQLiteMemoryRepository(tmp_path / "old.db")
    with sqlite3.connect(tmp_path / "old.db") as conn:
        conn.execute("ALTER TABLE threads DROP COLUMN title")
        conn.execute("ALTER TABLE threads DROP COLUMN pinned")
    repo = SQLiteMemoryRepository(tmp_path / "old.db")
    repo.ensure_thread("u", "t")
    assert repo.conversations("u") == []
