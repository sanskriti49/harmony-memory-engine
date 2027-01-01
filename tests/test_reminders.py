"""Reminders: reading when, working out the moment, and getting a notification to the right devices once."""

from __future__ import annotations

import base64
import json
import threading
from datetime import date, datetime, timedelta, timezone

import httpx
import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from app.agent.dates import read_task, read_when
from app.agent.tools import TOOLS, ToolContext
from app.push import Pusher, _point, encrypt, known_service, new_key, unb64
from app.reminders import Reminders, next_reminder, settled, zone_of
from app.storage.sqlite_repo import SQLiteMemoryRepository
from tests.test_accounts import SECRET, browser, sign_in, sign_up, start  # noqa: F401
from tests.test_workspace import reply, say, web  # noqa: F401

FRIDAY = datetime(2027, 1, 1, 14, 0)
UTC = timezone.utc
PLACE = "https://fcm.googleapis.com/fcm/send/"


def b64(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


class Browser:
    """A browser signed up for notifications, which can open what it's sent."""

    def __init__(self, name):
        self.key, self.auth, self.endpoint = ec.generate_private_key(ec.SECP256R1()), name.encode().ljust(16, b"."), PLACE + name
        self.public = _point(self.key.public_key())
        self.subscription = {"endpoint": self.endpoint, "keys": {"p256dh": b64(self.public), "auth": b64(self.auth)}}

    def open(self, body):
        salt, theirs, sealed = body[:16], body[21:86], body[86:]
        shared = self.key.exchange(ec.ECDH(), ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), theirs))
        secret = HKDF(hashes.SHA256(), 32, self.auth, b"WebPush: info\0" + self.public + theirs).derive(shared)
        key = HKDF(hashes.SHA256(), 16, salt, b"Content-Encoding: aes128gcm\0").derive(secret)
        nonce = HKDF(hashes.SHA256(), 12, salt, b"Content-Encoding: nonce\0").derive(secret)
        plain = AESGCM(key).decrypt(nonce, sealed, None)
        assert plain[-1:] == b"\x02"
        return json.loads(plain[:-1])


class PushService:
    """Stands in for every push service. `answers` gives a status for an endpoint, or an error to raise."""

    def __init__(self):
        self.requests, self.answers = [], {}

    def __call__(self, request):
        self.requests.append(request)
        answer = self.answers.get(str(request.url), 201)
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer)

    def seen(self, browser):
        return [browser.open(r.content) for r in self.requests if str(r.url) == browser.endpoint]


@pytest.fixture
def post():
    return PushService()


def watch(svc, post):
    """Use the stand-in push service, and check for reminders only when told to."""
    svc.reminders = Reminders(svc.repo, Pusher(new_key(), httpx.MockTransport(post)))
    return svc.reminders


@pytest.fixture
def phone(web, post):  # noqa: F811
    watch(web.svc, post)
    browser = Browser("phone")
    assert web.put("/users/u/devices", json={**browser.subscription, "zone": "Europe/Lisbon"}).status_code == 200
    with web.svc.repo.transaction() as conn:  # signed up long ago
        conn.execute("UPDATE push_devices SET created_at = ?", ("2026-01-01T00:00:00.000000+00:00",))
    return browser


def add(svc, title="Call Ana", on="2027-01-04", at=None, repeats=None, **columns):
    """A task made well before it is due."""
    task = svc.repo.add_task("u", title, due_on=on, due_time=at, repeats=repeats)
    changes = {"settled_until": "2026-12-01T00:00:00.000000+00:00", **columns}
    with svc.repo.transaction() as conn:
        conn.execute(f"UPDATE tasks SET {', '.join(f'{k} = ?' for k in changes)} WHERE task_id = ?", (*changes.values(), task["task_id"]))
    return task["task_id"]


def utc(text):
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


# --- reading when -------------------------------------------------------------------

@pytest.mark.parametrize("text, title, day, time, repeats", [
    ("Call Ana tomorrow at 5pm", "Call Ana", 2, "17:00", None), ("Call Ana at 5pm tomorrow", "Call Ana", 2, "17:00", None),
    ("Gym 18:30", "Gym", 1, "18:30", None), ("Read John 3:16", "Read John 3:16", None, None, None),
    ("Watch the 10pm news tomorrow", "Watch the 10pm news", 2, "22:00", None), ("Submit the form tomorrow by 5pm", "Submit the form by 5pm", 2, "17:00", None),
    ("Put the bins out tonight", "Put the bins out", 1, "20:00", None), ("Ring the bank tomorrow morning", "Ring the bank", 2, "09:00", None),
    ("Call mum this evening", "Call mum", 1, "19:00", None), ("Buy an evening dress", "Buy an evening dress", None, None, None),
    ("Water the plants every Monday at 8am", "Water the plants", 4, "08:00", "weekly"), ("Vitamins every evening", "Vitamins", 1, "19:00", "daily"),
    ("Vitamins every day at 9", "Vitamins", 2, "09:00", "daily"), ("Stretch in 2 hours", "Stretch", 1, "16:00", None),
    ("Call Ana at 5pm about the trip", "Call Ana about the trip", 1, "17:00", None), ("Meet Sam at 5 Park Road", "Meet Sam at 5 Park Road", None, None, None),
])
def test_when_is_read_from_plain_words(text, title, day, time, repeats):
    task = read_task(text, FRIDAY)
    assert (task.title, task.day, task.time, task.repeats) == (title, date(2027, 1, day) if day else None, time, repeats)


@pytest.mark.parametrize("words, day, time", [
    ("at 9", 1, "21:00"), ("tomorrow at 9", 2, "09:00"), ("tomorrow at 3", 2, "15:00"), ("tonight at 9", 1, "21:00"), ("tomorrow evening at 8", 2, "20:00"),
    ("in the morning", 2, "09:00"), ("2027-01-03T07:30:00", 3, "07:30"), ("2027-01-03", 3, None),
])
def test_an_hour_without_am_or_pm_goes_by_the_day(words, day, time):
    assert read_when(words, FRIDAY) == (date(2027, 1, day), time)


def test_a_reminder_in_a_minute_is_never_early():
    assert read_when("in 1 minute", FRIDAY.replace(second=50)) == (date(2027, 1, 1), "14:02")


@pytest.mark.parametrize("args, title, day, time", [
    ({"title": "Call Ana", "due": "2026-07-16 17:00"}, "Call Ana", "2026-07-16", "17:00"),
    ({"title": "Call Ana at 17:00", "due": "2026-07-16"}, "Call Ana", "2026-07-16", "17:00"),
    ({"title": "Call Ana at 17:00", "due": "tomorrow at 17:00"}, "Call Ana", "2026-07-16", "17:00"),
    ({"title": "Vitamins", "repeats": "every evening"}, "Vitamins", "2026-07-15", "19:00"),
])
def test_however_a_model_puts_it(svc, args, title, day, time):
    now = datetime(2026, 7, 15, 12, tzinfo=UTC)
    added = TOOLS["add_task"].run(ToolContext(svc.engine, "u", "t", now, now.date()), args)
    task = svc.repo.list_tasks("u")[0]
    assert (task["title"], task["due_on"], task["due_time"]) == (title, day, time)
    assert added["added"]["due"].endswith(f"at {time}") and added["sends_notification"] is False


# --- the moment ---------------------------------------------------------------------

def task(on="2027-01-04", at=None, repeats=None, settled_until=None, snoozed=None, start=None, status="open"):
    return {"task_id": "t", "title": "x", "status": status, "due_on": on, "due_time": at, "repeats": repeats, "repeats_from": start or on,
            "settled_until": settled_until, "snoozed_until": snoozed}


@pytest.mark.parametrize("given, after, moment", [
    (task(at="17:00"), "2027-01-01", "2027-01-04T22:00"),  # five in the afternoon in New York
    (task(), "2027-01-01", "2027-01-04T14:00"),  # nine in the morning
    (task(), "2027-01-04T15:00", "2027-01-04T23:00"),  # only noticed after that, so six in the evening
    (task(), "2027-01-05T00:00", None), (task(at="17:00"), "2027-01-04T22:00", None), (task(status="done"), "2027-01-01", None), (task(on=None), "2027-01-01", None),
    (task(at="09:00", repeats="daily"), "2027-03-13T14:00", "2027-03-14T13:00"),  # the clocks went forward
    (task(repeats="weekly"), "2027-01-20", "2027-01-25T14:00"),
    (task(on="2027-01-31", repeats="monthly"), "2027-02-28T23:00", "2027-03-31T13:00"),
    (task(at="17:00", snoozed="2027-01-04T22:10:00+00:00"), "2027-01-04T22:30", "2027-01-04T22:10"),
])
def test_the_moment_follows_the_persons_own_clock(given, after, moment):
    found = next_reminder(given, zone_of("America/New_York"), "09:00", utc(after))
    assert found == (utc(moment) if moment else None)


def test_tasks_without_a_time_can_be_left_out_and_unknown_zones_are_survived():
    assert next_reminder(task(), zone_of("UTC"), "", utc("2027-01-01")) is None
    assert next_reminder(task(at="17:00"), zone_of("../../etc/passwd"), "", utc("2027-01-01")) == utc("2027-01-04T17:00")
    assert settled(task(), utc("2027-01-04T09:00"), zone_of("UTC")) == utc("2027-01-04T18:00")


# --- sending ------------------------------------------------------------------------

def test_a_reminder_is_sent_once_at_its_time(web, phone, post):  # noqa: F811
    add(web.svc, at="17:00")
    send = web.svc.reminders.send_due
    assert send(utc("2027-01-03T18:00")) == utc("2027-01-04T17:00") and post.requests == []
    send(utc("2027-01-04T17:00"))
    send(utc("2027-01-04T17:01"))
    [message] = post.seen(phone)
    assert (message["title"], message["body"], message["user"]) == ("Call Ana", "Due today at 17:00", "u")
    request = post.requests[0]
    assert request.headers["content-encoding"] == "aes128gcm" and request.headers["ttl"] and b"Ana" not in request.content


def test_the_push_service_can_check_who_sent_it(web, phone, post):  # noqa: F811
    add(web.svc, at="17:00")
    web.svc.reminders.send_due(utc("2027-01-04T17:00"))
    token, key = post.requests[0].headers["authorization"].removeprefix("vapid t=").split(", k=")
    assert key == web.get("/users/u/devices").json()["key"]
    said, _, signature = token.rpartition(".")
    raw = unb64(signature)
    ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), unb64(key)).verify(
        encode_dss_signature(int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big")), said.encode(), ec.ECDSA(hashes.SHA256()))
    claims = json.loads(unb64(said.split(".")[1]))
    assert claims["aud"] == "https://fcm.googleapis.com" and claims["sub"] == "https://testserver"


def test_things_due_together_arrive_together(web, phone, post):  # noqa: F811
    for title in ("Buy milk", "Post the letter"):
        add(web.svc, title)
    web.svc.reminders.send_due(utc("2027-01-04T09:00"))
    web.svc.reminders.send_due(utc("2027-01-04T18:00"))
    [message] = post.seen(phone)
    assert message["title"] == "2 reminders" and message["body"] == "Buy milk\nPost the letter" and len(message["tasks"]) == 2


def test_a_server_that_was_asleep_catches_up_but_not_for_ever(web, phone, post):  # noqa: F811
    add(web.svc, "Long ago", on="2027-01-02", at="17:00")
    add(web.svc, "Overnight", at="23:00")
    web.svc.reminders.send_due(utc("2027-01-05T08:00"))
    assert [(m["title"], m["body"]) for m in post.seen(phone)] == [("Overnight", "Was due yesterday at 23:00")]


def test_a_repeating_reminder_comes_back_without_being_ticked_off(web, phone, post):  # noqa: F811
    add(web.svc, "Vitamins", at="08:00", repeats="daily")
    for day in (4, 5, 6):
        web.svc.reminders.send_due(utc(f"2027-01-0{day}T08:00"))
    assert [m["body"] for m in post.seen(phone)] == ["Due today at 08:00"] * 3


def test_nothing_from_before_notifications_were_turned_on(web, post):  # noqa: F811
    watch(web.svc, post)
    today = datetime.now(UTC)
    earlier = today - timedelta(hours=1)
    add(web.svc, on=earlier.date().isoformat(), at=f"{earlier:%H:%M}")
    web.put("/users/u/devices", json={**Browser("new").subscription, "zone": "UTC"})
    web.svc.reminders.send_due(datetime.now(UTC))
    assert post.requests == []


def test_a_browser_that_stopped_listening_is_forgotten(web, phone, post):  # noqa: F811
    tablet = Browser("tablet")
    web.put("/users/u/devices", json=tablet.subscription)
    post.answers[phone.endpoint] = 410
    add(web.svc, at="17:00")
    web.svc.reminders.send_due(utc("2027-01-04T17:00"))
    assert [d["endpoint"] for d in web.svc.repo.devices("u")] == [tablet.endpoint]


def test_an_outage_delays_one_person_and_nobody_else(web, phone, post):  # noqa: F811
    post.answers[phone.endpoint] = httpx.ConnectError("down")
    add(web.svc, at="17:00")
    send, start = web.svc.reminders.send_due, utc("2027-01-04T17:00")
    send(start)
    assert send(start) == start + timedelta(minutes=1) and len(post.requests) == 1
    send(start + timedelta(minutes=1))
    assert send(start + timedelta(minutes=1)) == start + timedelta(minutes=3)
    post.answers.clear()
    send(start + timedelta(minutes=3))
    send(start + timedelta(minutes=9))
    assert len(post.requests) == 3 and web.svc.repo.list_tasks("u")[0]["settled_until"].startswith("2027-01-04T17:00")


def test_two_servers_send_it_once(web, phone, post):  # noqa: F811
    add(web.svc, at="17:00")
    other = Reminders(web.svc.repo, web.svc.reminders.pusher)
    both = threading.Barrier(2)

    def go(reminders):
        both.wait()
        reminders.send_due(utc("2027-01-04T17:00"))
    threads = [threading.Thread(target=go, args=(r,)) for r in (web.svc.reminders, other)]
    [t.start() for t in threads]
    [t.join(10) for t in threads]
    assert len(post.requests) == 1


def test_the_background_check_wakes_when_a_task_is_added(web, post):  # noqa: F811
    arrived = threading.Event()
    watch(web.svc, lambda request: (post(request), arrived.set(), httpx.Response(201))[-1])
    web.put("/users/u/devices", json={**Browser("phone").subscription, "zone": "UTC"})
    with web.svc.repo.transaction() as conn:
        conn.execute("UPDATE push_devices SET created_at = '2026-01-01T00:00:00+00:00'")
    web.svc.reminders.start()
    now = datetime.now(UTC)
    web.svc.repo.add_task("u", "Now", due_on=now.date().isoformat(), due_time=f"{now:%H:%M}")
    web.svc.repo.answer_reminder("u", web.svc.repo.list_tasks("u")[0]["task_id"], now, now)
    assert arrived.wait(10)
    web.svc.reminders.close()


# --- answering ----------------------------------------------------------------------

def test_the_page_is_told_the_moment_and_can_snooze_or_close(web):  # noqa: F811
    now = datetime.now(UTC)
    just = now - timedelta(minutes=5)
    task_id = add(web.svc, on=just.date().isoformat(), at=f"{just:%H:%M}", settled_until=(now - timedelta(days=1)).isoformat())

    def moment():
        return web.get("/users/u/tasks", params={"zone": "UTC"}).json()[0]["remind_at"]
    assert datetime.fromisoformat(moment()) <= now
    assert "remind_at" not in web.get("/users/u/tasks").json()[0]
    path = f"/users/u/tasks/{task_id}/reminded"
    web.post(path, json={"zone": "UTC", "again_in_min": 10})
    assert timedelta(minutes=9) < datetime.fromisoformat(moment()) - now < timedelta(minutes=11)
    web.post(path, json={"zone": "UTC"})
    assert moment() is None
    assert web.post(path.replace("/u/", "/other/"), json={}).status_code == 404
    assert web.post(path, json={"again_in_min": 0}).status_code == 422


def test_closing_a_reminder_already_sent_does_not_bring_it_back_in_the_evening(web, phone, post):  # noqa: F811
    today = datetime.now(UTC).date()
    task_id = add(web.svc, on=(today + timedelta(days=1)).isoformat())
    until = f"{today + timedelta(days=1)}T18:00:00.000000+00:00"
    with web.svc.repo.transaction() as conn:
        conn.execute("UPDATE tasks SET settled_until = ?", (until,))
    assert web.post(f"/users/u/tasks/{task_id}/reminded", json={"zone": "Europe/Lisbon"}).json()["settled_until"] == until


def test_changing_a_task_changes_its_reminder(web, phone, post):  # noqa: F811
    task_id = add(web.svc, at="17:00")
    web.svc.reminders.send_due(utc("2027-01-04T17:00"))
    edited = web.patch(f"/users/u/tasks/{task_id}", json={"due_on": "2027-06-01", "due_time": "08:15"}).json()
    assert edited["due_time"] == "08:15"
    web.svc.reminders.send_due(utc("2027-06-01T07:15"))  # summer time in Lisbon
    assert len(post.requests) == 2
    assert web.patch(f"/users/u/tasks/{task_id}", json={"due_time": "25:00"}).status_code == 422
    assert web.patch(f"/users/u/tasks/{task_id}", json={"due_on": None}).json()["due_time"] is None


def test_finished_and_switched_off_tasks_stay_quiet(web, phone, post):  # noqa: F811
    task_id = add(web.svc, at="17:00")
    add(web.svc, "No time")
    web.patch(f"/users/u/tasks/{task_id}", json={"status": "done"})
    assert web.patch("/users/u/preferences", json={"day_reminder": ""}).status_code == 200
    web.svc.reminders.send_due(utc("2027-01-04T19:00"))
    assert post.requests == []
    assert web.patch("/users/u/preferences", json={"day_reminder": "9am"}).status_code == 422


# --- devices ------------------------------------------------------------------------

@pytest.mark.parametrize("endpoint", [
    "http://fcm.googleapis.com/x", "https://127.0.0.1/x", "https://fcm.googleapis.com.evil.example/x", "https://evil.example/fcm.googleapis.com",
    "https://fcm.googleapis.com:8443/x", "https://a@fcm.googleapis.com/x", "https://metadata.google.internal/", "nonsense", "https://[::1/x",
])
def test_the_server_only_ever_calls_push_services(web, post, endpoint):  # noqa: F811
    watch(web.svc, post)
    assert not known_service(endpoint)
    assert web.put("/users/u/devices", json={**Browser("x").subscription, "endpoint": endpoint}).status_code == 422
    assert web.svc.reminders.pusher.send({"endpoint": endpoint}, {}) == "gone" and post.requests == []


@pytest.mark.parametrize("endpoint", ["https://updates.push.services.mozilla.com/wpush/v2/x", "https://web.push.apple.com/x", "https://db5p.notify.windows.com/w/?token=x"])
def test_every_browser_makers_service_is_known(endpoint):
    assert known_service(endpoint)


def test_keys_must_be_real(web, post):  # noqa: F811
    watch(web.svc, post)
    for keys in ({"p256dh": "AAAA", "auth": b64(b"x" * 16)}, {"p256dh": b64(Browser("x").public), "auth": "AA"}, {"p256dh": "é", "auth": "é"}):
        assert web.put("/users/u/devices", json={"endpoint": PLACE + "x", "keys": keys}).status_code == 422


def test_a_test_notification_and_turning_off(web, phone, post):  # noqa: F811
    assert web.post("/users/u/devices/test", json={"endpoint": phone.endpoint}).status_code == 200
    assert post.seen(phone)[0]["title"] == "Notifications are on"
    assert web.post("/users/other/devices/test", json={"endpoint": phone.endpoint}).status_code == 404
    post.answers[phone.endpoint] = 403
    assert web.post("/users/u/devices/test", json={"endpoint": phone.endpoint}).status_code == 502
    assert web.request("DELETE", "/users/u/devices", json={"endpoint": phone.endpoint}).json() == {"removed": True}
    assert web.svc.repo.devices("u") == []


@pytest.fixture
def shared(start, post):  # noqa: F811
    server = start()
    watch(server, post)
    return server


def test_reminders_follow_the_account_and_name_the_profile(shared, post):
    here, phone = browser(shared), Browser("phone")
    assert here.get("/sw.js").status_code == 200  # before anyone has said who they are
    assert here.put("/users/work/devices", json={**phone.subscription, "zone": "UTC"}).status_code == 200
    sign_up(here)  # a guest's devices come along, like everything else of theirs
    [owner] = shared.repo.people_to_remind(date(2027, 1, 1), date(2027, 1, 2))
    here.post("/users/work/devices/test", json={"endpoint": phone.endpoint})
    shared.repo.add_task(owner, "Call Ana", due_on="2099-01-01", due_time="17:00")
    shared.reminders.send_due(utc("2099-01-01T17:00"))
    assert owner.startswith("demo-") and post.seen(phone)[-1]["user"] == "work"


def test_a_signed_out_device_stops_getting_reminders(shared):
    here, there = browser(shared), browser(shared, "b")
    sign_up(here)
    sign_in(there)
    for client, name in ((here, "laptop"), (there, "phone")):
        assert client.put("/users/me/devices", json=Browser(name).subscription).status_code == 200
    here.post("/session/password", json={"current": SECRET, "new": SECRET + "!"})  # signs out every other device
    assert shared.repo.people_to_remind(date(2027, 1, 1), date(2027, 1, 2)) == {}
    assert here.put("/users/me/devices", json=Browser("laptop").subscription).status_code == 200


def test_the_next_person_on_a_browser_takes_over_its_notifications(shared):
    sam, kim, browser_used = browser(shared), browser(shared, "b"), Browser("shared")
    sign_up(sam, "sam")
    sign_up(kim, "kim")
    for client in (sam, kim):
        client.put("/users/me/devices", json=browser_used.subscription)
        client.put("/users/work/devices", json=browser_used.subscription)
    assert len(shared.repo.people_to_remind(date(2027, 1, 1), date(2027, 1, 2))) == 2  # both of Kim's profiles, neither of Sam's
    kim.post("/session/close", json={"password": SECRET})
    assert shared.repo.people_to_remind(date(2027, 1, 1), date(2027, 1, 2)) == {}


def test_erasing_everything_includes_devices(web, phone):  # noqa: F811
    web.delete("/users/u/memories")
    assert web.svc.repo.devices("u") == []


def test_only_so_many_devices_are_kept(web, post):  # noqa: F811
    watch(web.svc, post)
    for n in range(12):
        web.put("/users/u/devices", json=Browser(f"b{n}").subscription)
    assert [d["endpoint"][-3:].strip("/") for d in web.svc.repo.devices("u")][0] == "b11" and len(web.svc.repo.devices("u")) == 10


def test_the_published_encryption_example():
    """RFC 8291, section 5."""
    sender = ec.derive_private_key(int.from_bytes(unb64("yfWPiYE-n46HLnH0KqZOF1fJJU3MYrct3AELtAQ-oRw"), "big"), ec.SECP256R1())
    sealed = encrypt(b"When I grow up, I want to be a watermelon",
                     unb64("BCVxsr7N_eNgVRqvHtD0zTZsEc6-VV-JvLexhqUzORcxaOzi6-AYWXvTBHm4bjyPjs7Vd8pZGH6SRpkNtoIAiw4"),
                     unb64("BTBZMqHH6r4Tts7J_aSIgg"), ours=sender, salt=unb64("DGv6ra1nlYgDCS1FRnbzlw"))
    assert b64(sealed) == ("DGv6ra1nlYgDCS1FRnbzlwAAEABBBP4z9KsN6nGRTbVYI_c7VJSPQTBtkgcy27mlmlMoZIIgDll6e3vCYLocInmYWAmS6TlzAC8wEqKK6PBru3jl7A_"
                           "yl95bQpu6cVPTpK4Mqgkf1CXztLVBSt2Ks3oZwbuwXPXLWyouBWLVWGNWQexSgSxsj_Qulcy4a-fN")


def test_the_servers_key_outlives_a_restart(svc):
    assert svc.repo.server_secret("push_key", new_key) == svc.repo.server_secret("push_key", new_key)


def test_an_older_database_gains_the_new_columns(tmp_path):
    import sqlite3
    with sqlite3.connect(tmp_path / "old.db") as conn:
        conn.execute("""CREATE TABLE tasks (task_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, title TEXT NOT NULL, due_on TEXT, status TEXT NOT NULL DEFAULT 'open',
                        source_thread_id TEXT, created_at TEXT NOT NULL, completed_at TEXT, repeats TEXT, repeats_from TEXT)""")
        conn.execute("INSERT INTO tasks (task_id, user_id, title, due_on, created_at) VALUES ('t', 'u', 'Old', '2027-01-04', '2026-01-01T00:00:00Z')")
    repo = SQLiteMemoryRepository(tmp_path / "old.db")
    assert next_reminder(repo.get_task("u", "t"), zone_of("UTC"), "09:00", utc("2027-01-01")) == utc("2027-01-04T09:00")


def test_the_page_can_be_installed_and_its_worker_is_served(web):  # noqa: F811
    worker = web.get("/sw.js")
    assert worker.status_code == 200 and "javascript" in worker.headers["content-type"] and worker.headers["cache-control"] == "no-cache"
    manifest = web.get("/assets/manifest.webmanifest").json()
    assert all(web.get(icon["src"]).status_code == 200 for icon in manifest["icons"])
