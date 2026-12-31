"""Accounts: signing up keeps a guest's workspace, and only its owner can open it from then on."""

from __future__ import annotations

import sqlite3

import pytest
from fastapi.testclient import TestClient

from app import accounts as rules
from app.api import demo
from app.config import Settings
from app.llm.local import LocalBrain
from app.main import create_app
from app.memory.embeddings import HashingEmbedder
from app.service import build_services
from tests.conftest import database_url

SECRET = "correct horse battery"


@pytest.fixture
def start(tmp_path):
    """Start (or restart) a server with accounts on the same databases."""
    running = []

    def _start():
        while running:
            running.pop().close()
        cfg = demo.demo_settings(Settings(_env_file=None, accounts=True, llm_provider="local", extraction_mode="sync",
                                          database_url=database_url(tmp_path / 'm.db'), checkpoint_db_path=str(tmp_path / "c.db")))
        running.append(build_services(cfg, llm=LocalBrain(), embedder=HashingEmbedder()))
        return running[0]

    yield _start
    while running:
        running.pop().close()


@pytest.fixture
def svc(start):
    return start()


def browser(svc, letter="a"):
    client = TestClient(create_app(svc), headers={"X-Harmony-Visitor": letter * 32})
    client.svc = svc
    return client


def sign_up(client, name="sam", password=SECRET, **extra):
    return client.post("/session/sign-up", json={"username": name, "password": password, **extra})


def sign_in(client, name="sam", password=SECRET):
    return client.post("/session", json={"username": name, "password": password})


def values(client, user="me"):
    return [m["value"] for m in client.get(f"/users/{user}/memories").json()]


def test_signing_up_keeps_what_a_guest_already_has(svc):
    here = browser(svc)
    chat = here.post("/chat", json={"user_id": "me", "message": "Remember that I collect stamps"}).json()
    before = values(here)
    assert before and here.get("/session").json()["guest"]
    assert sign_up(here, " Sam ", profiles=["Me", "Work"]).json()["account"] == {"username": "sam", "profiles": ["Me", "Work"]}
    assert values(here) == before
    assert here.get(f"/threads/{chat['thread_id']}/messages", params={"user_id": "me"}).status_code == 200
    elsewhere = browser(svc, "b")
    assert values(elsewhere) == []
    assert sign_in(elsewhere, "SAM").json()["account"]["profiles"] == ["Me", "Work"]
    assert values(elsewhere) == before


def test_the_old_guest_key_no_longer_opens_a_claimed_workspace(svc):
    here = browser(svc)
    here.put("/users/me/name", json={"name": "Sam"})
    sign_up(here)
    old = browser(svc)
    assert old.get("/users/me/memories").status_code == 401
    assert old.post("/chat", json={"user_id": "me", "message": "hi"}).status_code == 401
    assert old.get("/session").json()["new_visitor"]
    assert sign_up(old, "eve").status_code == 201 and values(old) == []


def test_accounts_and_recent_guests_survive_a_restart(start):
    first = start()
    here, guest = browser(first), browser(first, "b")
    for person, name in ((here, "Sam"), (guest, "Guest")):
        person.put("/users/me/name", json={"name": name})
    sign_up(here)
    cookie = here.cookies["harmony_session"]
    svc = start()
    with TestClient(create_app(svc), headers={"X-Harmony-Visitor": "c" * 32}, cookies={"harmony_session": cookie}) as again:
        assert values(again) == ["Name is Sam"]
        assert values(browser(svc, "b")) == ["Name is Guest"]


def test_guests_who_stay_away_are_erased_when_the_server_starts(start, monkeypatch):
    first = start()
    browser(first, "b").put("/users/me/name", json={"name": "Guest"})
    with first.repo.transaction() as conn:
        conn.execute("UPDATE guests SET seen_at = seen_at - ?", (demo.IDLE_S + 1,))
    svc = start()
    demo.erase_guests(svc)
    assert values(browser(svc, "b")) == []


def test_guests_who_stay_away_are_erased_while_the_server_runs(svc, monkeypatch):
    browser(svc, "b").put("/users/me/name", json={"name": "Guest"})
    with svc.repo.transaction() as conn:
        conn.execute("UPDATE guests SET seen_at = seen_at - ?", (demo.IDLE_S + 1,))
    monkeypatch.setattr(demo, "NOTE_EVERY_S", -1)
    values(browser(svc, "c"))
    assert values(browser(svc, "b")) == []


def test_a_database_that_is_down_is_explained(svc, monkeypatch):
    here = browser(svc)
    here.put("/users/me/name", json={"name": "Sam"})

    def down():
        raise sqlite3.OperationalError("gone")

    with monkeypatch.context() as patch:
        patch.setattr(svc.repo, "_connect", down)
        for answer in (here.get("/users/me/memories"), here.get("/session")):
            assert answer.status_code == 503 and "Try again" in answer.json()["detail"]
    assert values(here) == ["Name is Sam"]


def test_only_the_latest_guests_are_kept_across_a_restart(start, monkeypatch):
    first = start()
    for letter in "bc":
        browser(first, letter).put("/users/me/name", json={"name": "Guest"})
    monkeypatch.setattr(demo, "MAX_VISITORS", 1)
    svc = start()
    demo.erase_guests(svc)
    monkeypatch.setattr(demo, "MAX_VISITORS", 9)
    assert values(browser(svc, "b")) == [] and values(browser(svc, "c")) == ["Name is Guest"]


def test_idle_accounts_are_kept(svc, monkeypatch):
    here = browser(svc)
    here.put("/users/me/name", json={"name": "Sam"})
    sign_up(here)
    monkeypatch.setattr(demo, "MAX_VISITORS", 1)
    values(browser(svc, "b"))
    assert values(here) == ["Name is Sam"]


def test_wrong_passwords_and_unknown_names_look_the_same_and_are_limited(svc, monkeypatch):
    sign_up(browser(svc))
    monkeypatch.setattr(rules, "FAILURES", 3)
    stranger = browser(svc, "b")
    wrong, unknown = sign_in(stranger, password="not it at all"), sign_in(stranger, "nobody")
    assert (wrong.status_code, wrong.json()) == (unknown.status_code, unknown.json()) and wrong.status_code == 401
    assert [sign_in(stranger, password="not it").status_code for _ in range(3)] == [401, 401, 429]
    assert sign_in(browser(svc, "c")).status_code == 429  # the name has to wait, whoever is asking
    monkeypatch.setattr(rules, "FAILURE_WINDOW_S", 0)
    assert sign_in(browser(svc, "c")).status_code == 200


@pytest.mark.parametrize("name, password", [("ab", SECRET), ("has space", SECRET), ("<sam>", SECRET), ("sam", "short"),
                                            ("sam", "password1"), ("samsamsam", "SamSamSam")])
def test_weak_details_are_refused(svc, name, password):
    got = sign_up(browser(svc), name, password)
    assert got.status_code == 422 and isinstance(got.json()["detail"], str)


def test_a_username_is_only_given_once(svc):
    assert sign_up(browser(svc)).status_code == 201
    assert sign_up(browser(svc, "b"), "SAM").status_code == 409


def test_signing_out_ends_the_session_everywhere_it_was_copied(svc):
    here = browser(svc)
    sign_up(here)
    copied = browser(svc, "b")
    copied.cookies.set("harmony_session", here.cookies["harmony_session"])
    assert copied.get("/session").json()["account"]
    assert here.delete("/session").status_code == 200 and "harmony_session" not in here.cookies
    assert copied.get("/users/me/memories").status_code == 401  # not quietly shown an empty workspace
    assert copied.get("/session").json()["expired"]


def test_a_page_that_is_out_of_date_about_who_is_signed_in_is_stopped(svc):
    here = browser(svc)
    assert here.get("/users/me/memories", headers={"X-Harmony-Account": ""}).status_code == 200
    sign_up(here)
    for shown, status in (("", 401), ("eve", 401), ("sam", 200)):
        assert here.get("/users/me/memories", headers={"X-Harmony-Account": shown}).status_code == status


def test_a_new_password_signs_out_other_devices(svc):
    here, phone = browser(svc), browser(svc, "b")
    sign_up(here), sign_in(phone)
    change = lambda current: here.post("/session/password", json={"current": current, "new": "a brand new one"})  # noqa: E731
    assert change("wrong one").status_code == 401 and change(SECRET).status_code == 200
    assert here.get("/users/me/memories").status_code == 200 and phone.get("/users/me/memories").status_code == 401
    assert sign_in(phone).status_code == 401 and sign_in(phone, password="a brand new one").status_code == 200
    svc.accounts.reset_password("sam", "set by the owner")
    assert sign_in(phone, password="set by the owner").status_code == 200


def test_closing_an_account_erases_every_profile(svc):
    here, other = browser(svc), browser(svc, "b")
    for person in (here, other):
        for profile in ("me", "work"):
            person.put(f"/users/{profile}/name", json={"name": "Sam"})
            person.post("/chat", json={"user_id": profile, "message": "Remember that I collect stamps"})
    sign_up(here)
    workspace = svc.accounts.signed_in(here.cookies["harmony_session"]).workspace
    assert here.post("/session/close", json={"password": "wrong one"}).status_code == 401 and values(here)
    assert here.post("/session/close", json={"password": SECRET}).status_code == 200
    with svc.repo._connect() as conn:
        for table in ("memories", "threads", "messages", "traces", "extraction_jobs", "tombstones", "memory_versions", "accounts", "sessions"):
            rows = [dict(row) for row in conn.execute(f"SELECT * FROM {table}")]
            assert not any(workspace in str(row) for row in rows), table
    assert values(other, "work") and sign_in(here).status_code == 401


def test_nothing_secret_is_stored_or_sent_back(svc, tmp_path):
    here = browser(svc)
    got = sign_up(here)
    cookie = got.headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=strict" in cookie and "Secure" not in cookie
    secure = browser(svc, "b").post("/session", json={"username": "sam", "password": SECRET}, headers={"X-Forwarded-Proto": "https"})
    assert "Secure" in secure.headers["set-cookie"]
    stored = b"".join(p.read_bytes() for p in tmp_path.glob("m.db*"))
    assert SECRET.encode() not in stored and here.cookies["harmony_session"].encode() not in stored


def test_other_sites_cannot_sign_someone_in(svc):
    assert browser(svc).post("/session", json={"username": "sam", "password": SECRET}, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403


def test_servers_without_accounts_say_so(make_services):
    svc = make_services()
    client = TestClient(create_app(svc))
    assert client.get("/session").json() == {"accounts": False, "account": None, "guest": False, "expired": False, "new_visitor": False}
    assert sign_up(client).status_code == 404
    svc.close()


def test_accounts_turn_on_separate_workspaces_and_keep_the_database(tmp_path):
    cfg = Settings(_env_file=None, accounts=True, database_url=database_url(tmp_path / 'kept.db'))
    assert cfg.demo_mode and demo.demo_settings(cfg).database_url == cfg.database_url
    assert demo.demo_settings(cfg).model_settings_access == "off"
