"""A shared server: every guest and every account gets a workspace of their own.

A guest's browser sends a random key with each request, and someone signed in sends a cookie. Either one leads
to a workspace, and user ids are rewritten here to include it before any route runs, so nobody can name anybody
else's data. Guests' data goes a day after they do. Without accounts, the databases live in a temporary folder, so
turning the demo on never touches real data.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import sqlite3
import tempfile
import threading
import time
from collections import OrderedDict, deque
from datetime import date, timedelta
from functools import cache
from typing import Any, Callable, Optional
from urllib.parse import parse_qsl, quote, urlencode

from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.requests import cookie_parser
from starlette.responses import JSONResponse

from app.config import Settings
from app.memory import manual
from app.storage.sqlite_repo import DuplicateKeyError

log = logging.getLogger("harmony.demo")

VISITOR_HEADER = "x-harmony-visitor"
ACCOUNT_HEADER = "x-harmony-account"  # who the page thinks is signed in, so a change in another tab is noticed
COOKIE = "harmony_session"
MAX_BODY = 256_000
MAX_VISITORS = 300
IDLE_S = 24 * 3600
NOTE_EVERY_S = 3600  # how often a guest's last visit is written down, and old guests are looked for
CHANGES_PER_MINUTE = 60
CHATS_PER_MINUTE = 15
KEYS_PER_MINUTE = 12
SIGN_INS_PER_MINUTE = 12
_KEY = re.compile(r"[A-Za-z0-9_-]{22,64}")
_USER_PATH = re.compile(r"^/users/([^/]+)(/.*)?$")
_OPEN = {"/", "/health", "/heading-font.css", "/sw.js"}
_MODEL = ("/settings/model", "/settings/model/key")

_MEMORIES = [
    ("Lives in Lisbon", "fact", "location.home", "local recommendations, weather, travel"),
    ("Works as a product designer", "fact", "work.role", ""),
    ("Loves filter coffee", "preference", "", ""),
    ("Loves hiking", "preference", "", ""),
    ("Loves jazz", "preference", "", ""),
    ("Dislikes loud restaurants", "preference", "", "choosing places to eat"),
    ("Prefers kilometres", "preference", "", "running distances"),
    ("Is training for a half marathon in March", "goal", "", ""),
    ("Is building a recipe app", "project", "", ""),
    ("Has a dog named Bruno", "relationship", "", ""),
    ("Has a sister named Ana", "relationship", "", ""),
    ("Prefers morning meetings", "preference", "", ""),
    ("Dislikes morning meetings", "preference", "", ""),  # something for Tune-up to find
]
_TASKS = [("Book a sports massage", 1, None), ("Water the plants", 2, "weekly"), ("Send Ana the recipe draft", 5, None)]
SAMPLE = "sample"


def demo_settings(cfg: Settings) -> Settings:
    """The same configuration with the model locked, and throwaway databases unless there are accounts to keep."""
    locked = {"model_settings_access": "off", "allowed_hosts": "*"}
    if cfg.accounts:
        return cfg.model_copy(update=locked)
    folder = tempfile.mkdtemp(prefix="harmony-demo-")
    return cfg.model_copy(update={"database_url": f"sqlite:///{folder}/memory.db", "checkpoint_db_path": f"{folder}/checkpoints.db",
                                  **locked, "demo_folder": folder})


def remove_demo_data(cfg: Settings) -> None:
    if cfg.demo_folder:
        shutil.rmtree(cfg.demo_folder, ignore_errors=True)


def add_samples(svc: Any, user_id: str) -> None:
    """Something to look around with. Everything is marked, so it can be told apart and taken out again."""
    for value, kind, key, applies_when in _MEMORIES:
        try:
            manual.add_memory(svc.engine, user_id, value, kind=kind, key=key, applies_when=applies_when, origin=SAMPLE)
        except DuplicateKeyError:
            continue  # what they told Harmony themselves comes first
    for title, days, repeats in _TASKS:
        svc.repo.add_task(user_id, title, due_on=(date.today() + timedelta(days=days)).isoformat(), repeats=repeats,
                          source_thread_id=SAMPLE)


def sample_ids(svc: Any, user_id: str) -> list[str]:
    return [m.memory_id for m in svc.engine.repo.list_memories(user_id, include_expired=True) if m.metadata.get("origin") == SAMPLE]


def remove_samples(svc: Any, user_id: str) -> int:
    removed = svc.engine.delete_memories(user_id, sample_ids(svc, user_id))
    for task in svc.repo.list_tasks(user_id, include_done=True):
        if task["source_thread_id"] == SAMPLE:
            svc.repo.delete_task(user_id, task["task_id"])
    return len(removed)


def _erase(svc: Any, belongs: Callable[[str], bool]) -> None:
    users, threads = svc.repo.erase_users(belongs)
    for user_id in users:
        svc.engine.forget_working_state(user_id)
    for thread_id in threads:
        svc.assistant.checkpointer.delete_thread(thread_id)


def erase_workspace(svc: Any, workspace: str) -> None:
    if disconnect := getattr(svc.llm, "disconnect", None):
        disconnect(workspace)
    _erase(svc, lambda user_id: user_id.startswith(f"demo-{workspace}-"))


def erase_guests(svc: Any) -> None:
    """Erase guests who have been away for a day. Accounts' workspaces stay, and so do recent guests if the server restarted."""
    if not svc.cfg.demo_mode:
        return

    @cache
    def kept() -> set[str]:
        """Read once the workspaces to check are known, so someone who arrives meanwhile is never missed."""
        return svc.accounts.workspaces() | svc.accounts.recent_guests() if svc.accounts else set()

    if svc.accounts:
        svc.accounts.drop_old_guests(IDLE_S, MAX_VISITORS)
    _erase(svc, lambda user_id: user_id.startswith("demo-") and user_id.split("-")[1] not in kept())


class Visitor:
    def __init__(self, visitor_id: str = "") -> None:
        self.visitor_id = visitor_id
        self.last_seen = time.monotonic()
        self.noted: Optional[float] = None
        self.changes: deque[float] = deque()
        self.chats: deque[float] = deque()
        self.keys: deque[float] = deque()
        self.sign_ins: deque[float] = deque()


def _over(times: deque[float], limit: int, now: float, window: float = 60) -> bool:
    while times and now - times[0] > window:
        times.popleft()
    if len(times) >= limit:
        return True
    times.append(now)
    return False


class DemoWorkspaces:
    def __init__(self, app, get_services: Callable[[], Any], chats_per_day: int) -> None:
        self.app = app
        self.get_services = get_services
        self.chats_per_day = chats_per_day
        self.visitors: OrderedDict[str, Visitor] = OrderedDict()
        self.today: deque[float] = deque()
        self.lock = threading.Lock()
        self.swept = time.monotonic()  # the server looks for old guests as it starts

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        started = False

        async def answer(message) -> None:
            nonlocal started
            started = True
            await send(message)

        try:
            await self._serve(scope, receive, answer)
        except sqlite3.Error:  # from the checks made here. The app answers for its own routes.
            if started:
                raise
            log.warning("the database didn't answer")
            await self._refuse(503, "Memory storage is temporarily unavailable. Try again in a moment.")(scope, receive, send)

    async def _serve(self, scope, receive, send) -> None:
        path = scope["path"]
        if path in _OPEN or path.startswith("/assets/"):
            return await self.app(scope, receive, send)
        about_session = path == "/session" or path.startswith("/session/")
        if not about_session and not path.startswith(("/users/", "/threads/", "/chat")) and path not in _MODEL:
            return await self._refuse(404, "Not available in the demo.")(scope, receive, send)
        headers = Headers(scope=scope)
        key = headers.get(VISITOR_HEADER, "")
        visitor_id = hashlib.sha256(key.encode()).hexdigest()[:24] if _KEY.fullmatch(key) else ""
        state: dict[str, Any] = {}
        if accounts := self.get_services().accounts:
            token = cookie_parser(headers.get("cookie", "")).get(COOKIE, "")
            account = await run_in_threadpool(accounts.signed_in, token)
            claimed = not account and bool(visitor_id) and await run_in_threadpool(accounts.claimed, visitor_id)
            shown = headers.get(ACCOUNT_HEADER)
            if not about_session and ((token and not account) or claimed or (shown is not None and shown != (account.username if account else ""))):
                return await self._refuse(401, "Your sign-in has changed. Reload the page to carry on.")(scope, receive, send)
            visitor_id = account.workspace if account else visitor_id
            state = {"account": account, "claimed": claimed}
        scope = {**scope, "state": {**scope.get("state", {}), **state, "visitor": visitor_id}}
        if path in _MODEL and (scope["method"] == "GET" or not visitor_id):
            # Anyone may see which model answers. Changing it needs a visitor, which the route checks.
            return await self.app(scope, receive, send)
        if not visitor_id:
            return await self._refuse(400, "Open the demo in a browser to use it.")(scope, receive, send)

        visitor, expired = self._visitor(visitor_id)
        changing = scope["method"] not in ("GET", "HEAD")
        problem = self._limit(visitor, path, visitor_id) if changing else ""
        if problem:
            return await self._refuse(429, problem)(scope, receive, send)

        def own(user_id: str) -> str:
            return f"demo-{visitor_id}-{user_id[:80]}"

        if match := _USER_PATH.match(path):
            scope["path"] = f"/users/{own(match[1])}{match[2] or ''}"
            scope["raw_path"] = quote(scope["path"]).encode()
        query = parse_qsl(scope["query_string"].decode("latin-1"), keep_blank_values=True)
        scope["query_string"] = urlencode([(k, own(v) if k == "user_id" else v) for k, v in query]).encode()
        body = await self._body(receive) if changing else b""
        if body is None:
            return await self._refuse(413, "That's too large for the demo.")(scope, receive, send)
        if body:
            try:
                data = json.loads(body)
            except ValueError:
                return await self._refuse(422, "That isn't valid.")(scope, receive, send)
            if isinstance(data, dict) and "user_id" in data:
                data["user_id"] = own(str(data["user_id"]))
            body = json.dumps(data).encode()
        scope["headers"] = [(k, v) for k, v in scope["headers"] if k not in (b"content-length", b"transfer-encoding")]
        if changing:
            scope["headers"].append((b"content-length", str(len(body)).encode()))

        if expired:
            await run_in_threadpool(self._let_go, expired)
        if state and not state["account"]:
            await run_in_threadpool(self._note, visitor)
        sent = False

        async def replay():
            nonlocal sent
            if sent or not changing:
                return await receive()
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, replay, send)

    @staticmethod
    def _refuse(status: int, detail: str) -> JSONResponse:
        return JSONResponse({"detail": detail}, status_code=status)

    @staticmethod
    async def _body(receive) -> Optional[bytes]:
        body = b""
        while True:
            message = await receive()
            body += message.get("body", b"")
            if len(body) > MAX_BODY:
                return None
            if message["type"] == "http.disconnect" or not message.get("more_body"):
                return body

    def _visitor(self, visitor_id: str) -> tuple[Visitor, list[Visitor]]:
        """This visitor, plus any whose data should now go because they left or there are too many."""
        now, expired = time.monotonic(), []
        with self.lock:
            visitor = self.visitors.setdefault(visitor_id, Visitor(visitor_id))
            visitor.last_seen = now
            self.visitors.move_to_end(visitor_id)
            while self.visitors:
                oldest = next(iter(self.visitors.values()))
                if oldest is visitor or (len(self.visitors) <= MAX_VISITORS and now - oldest.last_seen < IDLE_S):
                    break
                expired.append(self.visitors.popitem(last=False)[1])
        return visitor, expired

    def _limit(self, visitor: Visitor, path: str, visitor_id: str = "") -> str:
        now = time.monotonic()
        own_key = getattr(self.get_services().llm, "owned_by", lambda _: None)(visitor_id)
        with self.lock:
            if _over(visitor.changes, CHANGES_PER_MINUTE, now):
                return "That's a lot of changes at once. Try again in a minute."
            if path.startswith("/session") and _over(visitor.sign_ins, SIGN_INS_PER_MINUTE, now):
                return "That's a lot of tries at once. Try again in a minute."
            if path in _MODEL and _over(visitor.keys, KEYS_PER_MINUTE, now):
                return "That's a lot of models at once. Try again in a minute."
            if path.startswith("/chat") and path != "/chat/stop":
                if _over(visitor.chats, CHATS_PER_MINUTE, now):
                    return "That's a lot of messages at once. Try again in a minute."
                # Someone using their own key costs the demo nothing, so the shared daily limit skips them.
                if not own_key and _over(self.today, self.chats_per_day, now, window=86400):
                    return "The demo has reached its message limit for today. Please come back tomorrow."
        return ""

    def _note(self, guest: Visitor) -> None:
        """Remember a guest across restarts. Written before their request runs, so what they save always has an owner."""
        now, svc = time.monotonic(), self.get_services()
        if guest.noted is None or now - guest.noted > NOTE_EVERY_S:
            svc.accounts.guest_seen(guest.visitor_id)
            guest.noted = now
        with self.lock:
            due = now - self.swept > NOTE_EVERY_S
            if due:
                self.swept = now
        if due:
            erase_guests(svc)

    def _let_go(self, expired: list[Visitor]) -> None:
        svc = self.get_services()
        for old in expired:
            if svc.accounts and svc.accounts.claimed(old.visitor_id):
                if disconnect := getattr(svc.llm, "disconnect", None):
                    disconnect(old.visitor_id)
            else:
                erase_workspace(svc, old.visitor_id)
                if svc.accounts:
                    svc.accounts.forget_guest(old.visitor_id)
