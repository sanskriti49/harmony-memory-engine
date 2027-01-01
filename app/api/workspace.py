"""Endpoints behind the web app: conversations, memory workspace, tasks, tune-up and model settings."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Annotated, Any, Literal, Optional, Union

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field, SecretStr, StringConstraints, ValidationError, model_validator

from app.agent.curator import Curator
from app.agent.dates import TaskWords, read_task
from app.agent.tools import finish_task
from app.api.demo import add_samples, remove_samples, sample_ids
from app.api.reminders import with_reminders
from app.llm.factory import DEFAULT_BASE_URLS
from app.llm.personal import acting_for
from app.llm.providers import ListingError, list_models
from app.memory import manual
from app.memory.contracts import MemoryRecord
from app.preferences import Kind, Preferences, load_preferences, save_preferences
from app.service import ModelSettingsError, Services, get_services

router = APIRouter()

def memory_view(record: MemoryRecord) -> dict[str, Any]:
    return {
        "memory_id": record.memory_id, "key": record.canonical_key, "value": record.value, "kind": record.category,
        "revision": record.revision, "created_at": record.created_at.isoformat(), "updated_at": record.updated_at.isoformat(),
        "expires_at": record.expires_at.isoformat() if record.expires_at else None,
        "applies_when": str(record.metadata.get("applies_when", "")),
        "origin": str(record.metadata.get("origin", "chat")),
        "thread_id": record.source_conversation_id,
    }


# --- conversations -----------------------------------------------------------

@router.get("/users/{user_id}/threads")
def conversations(user_id: str, q: str = "", limit: int = Query(50, ge=1, le=1000), svc: Services = Depends(get_services)) -> list[dict]:
    """Saved conversations, and those still held in process memory. `q` searches titles and messages."""
    return svc.repo.conversations(user_id, limit, query=q[:200])


class ThreadEdit(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    title: Optional[str] = Field(default=None, max_length=80)
    pinned: Optional[bool] = None


@router.patch("/threads/{thread_id}")
def label_conversation(thread_id: str, body: ThreadEdit, svc: Services = Depends(get_services)) -> dict:
    """Rename or pin a conversation. An empty title goes back to the first message."""
    changes = body.model_dump(exclude={"user_id"}, exclude_none=True)
    if "title" in changes:
        changes["title"] = " ".join(changes["title"].split())
    svc.repo.label_thread(body.user_id, thread_id, **changes)
    return {"ok": True}


@router.delete("/threads/{thread_id}")
def delete_conversation(thread_id: str, user_id: str, svc: Services = Depends(get_services)) -> dict:
    """Delete the text of a conversation. What was learned from it stays until it is forgotten."""
    if svc.repo.thread_owner(thread_id) != user_id:
        raise HTTPException(404, "thread not found")
    with svc.engine.user_lock(user_id):
        svc.repo.drop_conversation(user_id, thread_id)
        svc.assistant.checkpointer.delete_thread(thread_id)
    return {"ok": True}


# --- preferences ---------------------------------------------------------------

@router.get("/users/{user_id}/preferences")
def get_preferences(user_id: str, svc: Services = Depends(get_services)) -> Preferences:
    return load_preferences(svc.repo, user_id)


@router.patch("/users/{user_id}/preferences")
def change_preferences(user_id: str, body: dict[str, Any], request: Request, svc: Services = Depends(get_services)) -> Preferences:
    """Change any of the settings. The rest stay as they are. Turning `save_chats` off erases the saved chats."""
    if body.get("save_chats") and svc.cfg.demo_mode and getattr(request.state, "account", None) is None:
        raise HTTPException(403, "Create an account to save your chats.")
    with svc.engine.user_lock(user_id):
        try:
            return save_preferences(svc.repo, user_id, body)
        except ValidationError:
            raise HTTPException(422, "One of those settings isn't valid.") from None


@router.delete("/users/{user_id}/preferences")
def reset_preferences(user_id: str, svc: Services = Depends(get_services)) -> Preferences:
    """Put the settings back to how they started. Saved chats aren't a matter of taste, so they stay."""
    with svc.engine.user_lock(user_id):
        keep = {"save_chats": True} if load_preferences(svc.repo, user_id).save_chats else {}
        svc.repo.save_preferences(user_id, keep)
    return Preferences(**keep)


@router.get("/threads/{thread_id}/messages")
def messages(thread_id: str, user_id: str, svc: Services = Depends(get_services)) -> dict:
    if svc.repo.thread_owner(thread_id) != user_id:
        raise HTTPException(404, "thread not found")
    guest, no_store = svc.repo.thread_memory_state(user_id, thread_id)
    rows, cutoff = svc.repo.recent_messages(user_id, thread_id, limit=1000), svc.repo.history_cutoff(user_id)
    shown = [not m["redacted"] and not m["missing"] for m in rows]
    return {"thread_id": thread_id, "guest": guest, "saving_enabled": not (guest or no_store),
            "clarification": svc.assistant.pending_clarification(user_id, thread_id),
            "messages": [{"message_id": m["message_id"], "role": m["role"], "at": m["observed_at"].isoformat(),
                          "content": m["content"] if shown[i] and not (m["content"].startswith("[") and m["content"].endswith("]")) else None,
                          # too private to save, rather than erased. An unsaved reply is only worth a mention if its question is there.
                          "left_out": m["missing"] and not m["redacted"] and (m["role"] == "user" or (i > 0 and shown[i - 1])),
                          "unread": cutoff is not None and m["observed_at"] <= cutoff} for i, m in enumerate(rows)]}


# --- memories ----------------------------------------------------------------

class MemoryIn(BaseModel):
    value: str = Field(min_length=1, max_length=240)
    kind: Kind = "fact"
    applies_when: str = Field(default="", max_length=240)
    expires_on: Optional[date] = None


class MemoryEdit(BaseModel):
    expected_revision: int = Field(ge=1)
    value: Optional[str] = Field(default=None, min_length=1, max_length=240)
    kind: Optional[Kind] = None
    applies_when: Optional[str] = Field(default=None, max_length=240)
    expires_on: Optional[date] = None


class PassportItem(BaseModel):
    value: str = Field(min_length=1, max_length=240)
    key: str = Field(default="", max_length=80)
    kind: Kind = "fact"
    applies_when: str = Field(default="", max_length=240)
    expires_at: Optional[datetime] = None


class PassportIn(BaseModel):
    memories: list[PassportItem] = Field(max_length=500)


@router.post("/users/{user_id}/memories", status_code=201)
def add_memory(user_id: str, body: MemoryIn, svc: Services = Depends(get_services)) -> dict:
    expires_at = manual.end_of_day(body.expires_on.isoformat()) if body.expires_on else None
    return memory_view(manual.add_memory(svc.engine, user_id, body.value, kind=body.kind,
                                         applies_when=body.applies_when, expires_at=expires_at))


class NameIn(BaseModel):
    name: str = Field(min_length=1, max_length=60)


@router.put("/users/{user_id}/name")
def set_name(user_id: str, body: NameIn, svc: Services = Depends(get_services)) -> dict:
    """What to call this person. It's an ordinary memory, so chats can use, change or forget it."""
    return memory_view(manual.set_name(svc.engine, user_id, body.name))


@router.patch("/users/{user_id}/memories/{memory_id}")
def edit_memory(user_id: str, memory_id: str, body: MemoryEdit, svc: Services = Depends(get_services)) -> dict:
    sent = body.model_dump(exclude_unset=True, exclude={"expected_revision", "expires_on"})
    changes = {k: v for k, v in sent.items() if v is not None}
    if "expires_on" in body.model_fields_set:
        changes["expires_at"] = manual.end_of_day(body.expires_on.isoformat()) if body.expires_on else None
    return memory_view(manual.edit_memory(svc.engine, user_id, memory_id, body.expected_revision, changes))


@router.get("/users/{user_id}/memories/{memory_id}/history")
def memory_history(user_id: str, memory_id: str, svc: Services = Depends(get_services)) -> dict:
    record = svc.repo.get_by_id(user_id, memory_id)
    if record is None:
        raise HTTPException(404, "memory not found")
    return {"current": memory_view(record), "previous": svc.repo.previous_versions(user_id, memory_id)}


@router.get("/users/{user_id}/memory-map")
def memory_map(user_id: str, svc: Services = Depends(get_services)) -> dict:
    records = svc.engine.list_memories(user_id)
    return {"memories": [memory_view(r) for r in records], "links": manual.related_pairs(svc.engine, records)}


@router.get("/users/{user_id}/recall")
def recall(user_id: str, q: str, svc: Services = Depends(get_services)) -> dict:
    """Preview what a message would bring to mind, and why."""
    if not q.strip() or len(q) > 500:
        raise HTTPException(422, "Type something to look for.")
    outcome = svc.engine.retrieve_with_trace(user_id, q)
    chosen = {s.memory.memory_id: s.reasons for s in outcome.selected}
    return {"query": q, "latency_ms": outcome.trace.get("latency_ms", 0), "results": [
        {"memory_id": s.memory.memory_id, "score": round(max(s.score, 0.0), 3), "recalled": s.memory.memory_id in chosen,
         "reasons": chosen.get(s.memory.memory_id, []), "scores": s.scores} for s in outcome.ranked]}


@router.get("/users/{user_id}/passport")
def export_passport(user_id: str, svc: Services = Depends(get_services)) -> dict:
    return manual.export_passport(svc.engine.list_memories(user_id))


@router.post("/users/{user_id}/passport")
def import_passport(user_id: str, body: PassportIn, svc: Services = Depends(get_services)) -> dict:
    items = [item.model_dump() for item in body.memories]
    for item in items:
        if item["expires_at"] and item["expires_at"].tzinfo is None:
            item["expires_at"] = item["expires_at"].replace(tzinfo=timezone.utc)
    return manual.import_passport(svc.engine, user_id, items)


# --- tune-up -----------------------------------------------------------------

class Target(BaseModel):
    memory_id: str
    revision: int = Field(ge=1)


class TuneAction(BaseModel):
    op: Literal["merge", "forget", "keep", "confirm"]
    targets: list[Target] = Field(min_length=1, max_length=500)
    value: Optional[str] = Field(default=None, min_length=1, max_length=240)


@router.post("/users/{user_id}/tune-up")
def tune_up(user_id: str, svc: Services = Depends(get_services)) -> dict:
    with acting_for(user_id):
        curator = Curator(svc.engine, svc.llm, model=svc.cfg.llm_reconciliation_model or None)
        found = curator.run(user_id, datetime.now(timezone.utc))
    return {**found, "waiting": svc.engine.reviews.waiting(user_id)}


class Decision(BaseModel):
    keep: bool


@router.post("/users/{user_id}/reviews/{review_id}")
def review(user_id: str, review_id: str, body: Decision, svc: Services = Depends(get_services)) -> dict:
    """Keep or discard something Harmony asked to remember."""
    result = svc.engine.reviews.decide(user_id, review_id, body.keep)
    if result is None:
        raise HTTPException(409, "That can't be saved any more, because what it came from has changed.")
    return {"ok": True, "memory_id": result.get("memory_id")}


@router.post("/users/{user_id}/tune-up/apply")
def apply_tune_up(user_id: str, body: TuneAction, svc: Services = Depends(get_services)) -> dict:
    """Apply one approved suggestion. Every target must still be at the revision that was reviewed."""
    if body.op == "merge" and (len(body.targets) != 2 or not body.value or body.targets[0].memory_id == body.targets[1].memory_id):
        raise HTTPException(422, "Combining needs two memories and the combined wording.")
    with svc.engine.user_lock(user_id):
        for target in body.targets:
            current = svc.repo.get_revision(user_id, target.memory_id)
            if current is None:
                raise HTTPException(404, "memory not found")
            if current != target.revision:
                raise HTTPException(409, "That memory changed since it was reviewed. Run the tune-up again.")
        first = body.targets[0]
        if body.op == "forget":
            for target in body.targets:
                svc.repo.delete_memory(user_id, target.memory_id, target.revision)
        elif body.op == "merge":
            manual.edit_memory(svc.engine, user_id, first.memory_id, first.revision, {"value": body.value})
            svc.repo.delete_memory(user_id, body.targets[1].memory_id, body.targets[1].revision)
        else:
            changes = {"expires_at": None} if body.op == "keep" else {}
            manual.edit_memory(svc.engine, user_id, first.memory_id, first.revision, changes)
    return {"ok": True}


@router.post("/users/{user_id}/tune-up/{suggestion_id}/dismiss")
def dismiss(user_id: str, suggestion_id: str, svc: Services = Depends(get_services)) -> dict:
    svc.repo.dismiss_suggestion(user_id, suggestion_id[:40])
    return {"ok": True}


# --- tasks -------------------------------------------------------------------

Repeats = Literal["daily", "weekdays", "weekly", "fortnightly", "monthly"]
ClockTime = Annotated[str, StringConstraints(pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")]


class TaskIn(BaseModel):
    title: str = Field(min_length=1, max_length=240)
    due_on: Optional[date] = None
    due_time: Optional[ClockTime] = None
    today: Optional[date] = None
    utc_offset_min: Optional[int] = Field(default=None, ge=-840, le=840)  # where the person is, to read "in 2 hours"
    repeats: Optional[Repeats] = None


class TaskEdit(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=240)
    due_on: Optional[date] = None
    due_time: Optional[ClockTime] = None
    status: Optional[Literal["open", "done"]] = None
    repeats: Optional[Repeats] = None
    today: Optional[date] = None


@router.get("/users/{user_id}/tasks")
def list_tasks(user_id: str, zone: Optional[str] = Query(default=None, max_length=64), svc: Services = Depends(get_services)) -> list[dict]:
    """With a time zone such as Europe/Lisbon, each task also says when its next reminder is (`remind_at`)."""
    tasks = svc.repo.list_tasks(user_id, include_done=True)
    return tasks if zone is None else with_reminders(svc, user_id, tasks, zone)


@router.post("/users/{user_id}/tasks", status_code=201)
def add_task(user_id: str, body: TaskIn, svc: Services = Depends(get_services)) -> dict:
    """Accepts a date and time inside the title ("Call Ana next Friday at 5pm") when `due_on` is not given."""
    now = datetime.now() if body.utc_offset_min is None else datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(minutes=body.utc_offset_min)
    now = datetime.combine(body.today or now.date(), now.time())
    task = read_task(body.title, now) if body.due_on is None else TaskWords(body.title.strip(), body.due_on)
    repeats, due_time = body.repeats or task.repeats, body.due_time or task.time
    day = task.day or (now.date() if repeats or due_time else None)
    return svc.repo.add_task(user_id, task.title, due_on=day.isoformat() if day else None, due_time=due_time, repeats=repeats)


@router.patch("/users/{user_id}/tasks/{task_id}")
def edit_task(user_id: str, task_id: str, body: TaskEdit, svc: Services = Depends(get_services)) -> dict:
    changes: dict[str, Any] = {k: v for k in ("title", "status") if (v := getattr(body, k)) is not None}
    if "due_on" in body.model_fields_set:
        changes["due_on"] = body.due_on.isoformat() if body.due_on else None
    if "due_time" in body.model_fields_set:
        changes["due_time"] = body.due_time
    if "repeats" in body.model_fields_set:
        changes["repeats"] = body.repeats
    if changes == {"status": "done"}:
        return finish_task(svc.repo, user_id, svc.repo.get_task(user_id, task_id), body.today or date.today())
    return svc.repo.update_task(user_id, task_id, **changes)


@router.delete("/users/{user_id}/tasks/{task_id}")
def delete_task(user_id: str, task_id: str, svc: Services = Depends(get_services)) -> dict:
    if not svc.repo.delete_task(user_id, task_id):
        raise HTTPException(404, "task not found")
    return {"ok": True}


@router.post("/users/{user_id}/samples")
def look_around(user_id: str, svc: Services = Depends(get_services)) -> dict:
    """On a demo, add sample data to look around with. It never replaces anything already saved."""
    if not svc.cfg.demo_mode:
        raise HTTPException(404, "Sample data is only part of the demo.")
    with svc.engine.user_lock(user_id):
        if sample_ids(svc, user_id):
            raise HTTPException(409, "The sample data is already here.")
        add_samples(svc, user_id)
    return {"ok": True}


@router.delete("/users/{user_id}/samples")
def clear_samples(user_id: str, svc: Services = Depends(get_services)) -> dict:
    """Take the sample data out again and leave everything the person added."""
    with svc.engine.user_lock(user_id):
        removed = remove_samples(svc, user_id)
        svc.assistant.forget_thread_state(user_id)
    return {"deleted_count": removed}


# --- model settings ----------------------------------------------------------

HostedProvider = Literal["gemini", "groq", "openrouter", "openai", "anthropic", "mistral", "deepseek", "xai", "cerebras"]
Provider = Union[HostedProvider, Literal["local", "ollama", "openai_compatible"]]


class ModelIn(BaseModel):
    provider: Provider
    model: str = Field(default="", max_length=200)
    api_key: SecretStr = SecretStr("")
    base_url: str = Field(default="", max_length=300)

    @model_validator(mode="after")
    def only_custom_servers_have_an_address(self) -> "ModelIn":
        """A saved key must never be sent anywhere but its own provider."""
        self.base_url = self.base_url.strip() if self.provider in ("openai_compatible", "ollama") else ""
        return self


def _model_access(request: Request, svc: Services = Depends(get_services)) -> Services:
    policy = svc.cfg.model_settings_access
    host = request.client.host if request.client else ""
    if policy == "off" or (policy == "loopback" and host not in ("127.0.0.1", "::1", "testclient")):
        raise HTTPException(403, "Model settings can only be changed on the computer running Harmony.")
    return svc


@router.get("/settings/model")
def current_model(request: Request, svc: Services = Depends(get_services)) -> dict:
    return svc.describe_model(getattr(request.state, "visitor", ""))


class KeyIn(BaseModel):
    api_key: SecretStr = Field(default=SecretStr(""), max_length=400)
    provider: Optional[HostedProvider] = None
    model: str = Field(default="", max_length=200)


def _key_owner(request: Request, svc: Services = Depends(get_services)) -> str:
    """On a demo a key belongs to the visitor who pasted it. Elsewhere it is the server's, for whoever may change that."""
    if not svc.cfg.demo_mode:
        _model_access(request, svc)
        return ""
    if not (visitor := getattr(request.state, "visitor", "")):
        raise HTTPException(403, "Open the demo in a browser to use your own key.")
    return visitor


@router.post("/settings/model/key")
def use_key(body: KeyIn, owner: str = Depends(_key_owner), svc: Services = Depends(get_services)) -> dict:
    """Connect from a key alone. It is held in memory, sent only to its own provider, and never written to disk."""
    try:
        return svc.connect_key(body.api_key.get_secret_value().strip(), body.provider or "", body.model.strip(), owner)
    except ModelSettingsError as exc:
        raise HTTPException(422, str(exc)) from None


@router.delete("/settings/model/key")
def drop_key(owner: str = Depends(_key_owner), svc: Services = Depends(get_services)) -> dict:
    svc.disconnect_key(owner)
    return svc.describe_model(owner)


@router.post("/settings/model/options")
def model_options(body: ModelIn, svc: Services = Depends(_model_access)) -> dict:
    """List the models a provider offers for this key."""
    base = (body.base_url or DEFAULT_BASE_URLS.get(body.provider, "")).rstrip("/")
    if not base.startswith(("http://", "https://")):
        raise HTTPException(422, "Enter the server address, starting with http:// or https://.")
    key = body.api_key.get_secret_value() or svc.saved_key(body.provider, body.base_url)
    try:
        return {"models": list_models(base, key, body.provider)[:500]}
    except ListingError as exc:
        status, detail = {"key": (422, "The provider didn't accept that key."),
                          "offline": (502, "Couldn't reach that provider. Check the address and that it's running.")}.get(
                              str(exc), (502, "The provider didn't return a list of models. You can type a model name instead."))
        raise HTTPException(status, detail) from None


@router.post("/settings/model")
def connect_model(body: ModelIn, svc: Services = Depends(_model_access)) -> dict:
    """Switch models after a test call succeeds. The key is held in memory and never written to disk."""
    try:
        svc.connect_model(body.provider, body.model.strip(), body.api_key.get_secret_value(), body.base_url.strip())
    except ModelSettingsError as exc:
        raise HTTPException(422, str(exc)) from None
    return svc.describe_model()
