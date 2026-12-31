"""Public demo: every visitor gets their own workspace with sample data, and nothing is kept.

The browser sends a random key with each request. User ids are rewritten here to include a hash of that
key, before any route runs, so one visitor can never name another visitor's data. The databases live in a
temporary folder, so turning the demo on never touches real data.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import tempfile
import threading
import time
from collections import OrderedDict, deque
from datetime import date, timedelta
from typing import Any, Callable, Optional
from urllib.parse import parse_qsl, quote, urlencode

from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.responses import JSONResponse

from app.config import Settings
from app.memory import manual
from app.preferences import load_preferences, save_preferences

log = logging.getLogger("harmony.demo")

VISITOR_HEADER = "x-harmony-visitor"
MAX_BODY = 256_000
MAX_VISITORS = 300
IDLE_S = 24 * 3600
CHANGES_PER_MINUTE = 60
CHATS_PER_MINUTE = 15
KEYS_PER_MINUTE = 12
_KEY = re.compile(r"[A-Za-z0-9_-]{22,64}")
_USER_PATH = re.compile(r"^/users/([^/]+)(/.*)?$")
_OPEN = {"/", "/health", "/heading-font.css"}
_MODEL = ("/settings/model", "/settings/model/key")

_MEMORIES = [
    ("Name is Maya", "fact", "identity.name", ""),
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
_SHORTCUTS = [{"label": "Draft a message", "prompt": "Write a short, friendly message to {person} about {topic}"}]


def demo_settings(cfg: Settings) -> Settings:
    """The same configuration on throwaway databases, with the model locked."""
    folder = tempfile.mkdtemp(prefix="harmony-demo-")
    return cfg.model_copy(update={"database_url": f"sqlite:///{folder}/memory.db", "checkpoint_db_path": f"{folder}/checkpoints.db",
                                  "model_settings_access": "off", "allowed_hosts": "*", "demo_folder": folder})


def remove_demo_data(cfg: Settings) -> None:
    if cfg.demo_folder:
        shutil.rmtree(cfg.demo_folder, ignore_errors=True)


def restore_samples(svc: Any, user_id: str) -> None:
    """Put the sample data back for someone who cleared it, leaving their own tasks and shortcuts alone."""
    add_samples(svc, user_id, tasks=not svc.repo.list_tasks(user_id), shortcuts=not load_preferences(svc.repo, user_id).shortcuts)


def add_samples(svc: Any, user_id: str, *, tasks: bool = True, shortcuts: bool = True) -> None:
    for value, kind, key, applies_when in _MEMORIES:
        manual.add_memory(svc.engine, user_id, value, kind=kind, key=key, applies_when=applies_when)
    for title, days, repeats in _TASKS if tasks else ():
        svc.repo.add_task(user_id, title, due_on=(date.today() + timedelta(days=days)).isoformat(), repeats=repeats)
    if shortcuts:
        save_preferences(svc.repo, user_id, {"shortcuts": _SHORTCUTS})


class Visitor:
    def __init__(self, visitor_id: str = "") -> None:
        self.visitor_id = visitor_id
        self.lock = threading.Lock()
        self.users: set[str] = set()
        self.last_seen = time.monotonic()
        self.changes: deque[float] = deque()
        self.chats: deque[float] = deque()
        self.keys: deque[float] = deque()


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

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope["path"]
        if path in _OPEN or path.startswith("/assets/"):
            return await self.app(scope, receive, send)
        if not path.startswith(("/users/", "/threads/", "/chat")) and path not in _MODEL:
            return await self._refuse(404, "Not available in the demo.")(scope, receive, send)
        key = Headers(scope=scope).get(VISITOR_HEADER, "")
        if path in _MODEL and (scope["method"] == "GET" or not _KEY.fullmatch(key)):
            # Anyone may see which model answers. Changing it needs a visitor, which the route checks.
            known = hashlib.sha256(key.encode()).hexdigest()[:24] if _KEY.fullmatch(key) else ""
            return await self.app({**scope, "state": {**scope.get("state", {}), "visitor": known}}, receive, send)
        if not _KEY.fullmatch(key):
            return await self._refuse(400, "Open the demo in a browser to use it.")(scope, receive, send)

        visitor_id = hashlib.sha256(key.encode()).hexdigest()[:24]
        visitor, expired = self._visitor(visitor_id)
        changing = scope["method"] not in ("GET", "HEAD")
        problem = self._limit(visitor, path, visitor_id) if changing else ""
        if problem:
            return await self._refuse(429, problem)(scope, receive, send)

        used: set[str] = set()

        def own(user_id: str) -> str:
            used.add(name := f"demo-{visitor_id}-{user_id[:80]}")
            return name

        scope = {**scope, "state": {**scope.get("state", {}), "visitor": visitor_id}}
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

        await run_in_threadpool(self._prepare, visitor, used, expired)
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
            if path in _MODEL and _over(visitor.keys, KEYS_PER_MINUTE, now):
                return "That's a lot of models at once. Try again in a minute."
            if path.startswith("/chat"):
                if _over(visitor.chats, CHATS_PER_MINUTE, now):
                    return "That's a lot of messages at once. Try again in a minute."
                # Someone using their own key costs the demo nothing, so the shared daily limit skips them.
                if not own_key and _over(self.today, self.chats_per_day, now, window=86400):
                    return "The demo has reached its message limit for today. Please come back tomorrow."
        return ""

    def _prepare(self, visitor: Visitor, used: set[str], expired: list[Visitor]) -> None:
        svc = self.get_services()
        for old in expired:
            if disconnect := getattr(svc.llm, "disconnect", None):
                disconnect(old.visitor_id)
            for user_id in old.users:
                svc.engine.delete_all(user_id)
                svc.repo.save_preferences(user_id, {})
                svc.assistant.forget_thread_state(user_id)
        with visitor.lock:
            for user_id in used - visitor.users:
                first = not visitor.users
                visitor.users.add(user_id)
                if first:
                    try:
                        add_samples(svc, user_id)
                    except Exception:
                        log.exception("could not add the demo's sample data")
