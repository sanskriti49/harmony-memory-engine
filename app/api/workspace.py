"""Endpoints behind the web app: conversations, memory workspace, tasks, tune-up and model settings."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Literal, Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, SecretStr, model_validator

from app.agent.curator import Curator
from app.agent.dates import find_date
from app.llm.factory import DEFAULT_BASE_URLS
from app.memory import manual
from app.memory.contracts import MemoryRecord
from app.service import ModelSettingsError, Services, get_services

router = APIRouter()

Kind = Literal["fact", "preference", "communication_preference", "project", "goal", "event", "relationship", "other"]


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
def conversations(user_id: str, svc: Services = Depends(get_services)) -> list[dict]:
    """Conversations still held in process memory. Text is never written to disk."""
    return svc.repo.conversations(user_id)


@router.get("/threads/{thread_id}/messages")
def messages(thread_id: str, user_id: str, svc: Services = Depends(get_services)) -> dict:
    if svc.repo.thread_owner(thread_id) != user_id:
        raise HTTPException(404, "thread not found")
    guest, no_store = svc.repo.thread_memory_state(user_id, thread_id)
    rows = svc.repo.recent_messages(user_id, thread_id, limit=200)
    return {"thread_id": thread_id, "guest": guest, "saving_enabled": not (guest or no_store),
            "clarification": svc.assistant.pending_clarification(user_id, thread_id),
            "messages": [{"message_id": m["message_id"], "role": m["role"], "at": m["observed_at"].isoformat(),
                          "content": None if m["redacted"] or m["content"].startswith("[") and m["content"].endswith("]")
                          else m["content"]} for m in rows]}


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
    curator = Curator(svc.engine, svc.llm, model=svc.cfg.llm_reconciliation_model or None)
    return curator.run(user_id, datetime.now(timezone.utc))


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

class TaskIn(BaseModel):
    title: str = Field(min_length=1, max_length=240)
    due_on: Optional[date] = None
    today: Optional[date] = None


class TaskEdit(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=240)
    due_on: Optional[date] = None
    status: Optional[Literal["open", "done"]] = None


@router.get("/users/{user_id}/tasks")
def list_tasks(user_id: str, svc: Services = Depends(get_services)) -> list[dict]:
    return svc.repo.list_tasks(user_id, include_done=True)


@router.post("/users/{user_id}/tasks", status_code=201)
def add_task(user_id: str, body: TaskIn, svc: Services = Depends(get_services)) -> dict:
    """Accepts a date inside the title ("Call Ana next Friday") when `due_on` is not given."""
    title, due_on = body.title.strip(), body.due_on
    if due_on is None:
        found = find_date(title, body.today or date.today())
        if found and found.end == len(title.rstrip(" .!")) and found.start > 0:
            title, due_on = title[:found.start].strip(" ,.-"), found.day
    return svc.repo.add_task(user_id, title, due_on=due_on.isoformat() if due_on else None)


@router.patch("/users/{user_id}/tasks/{task_id}")
def edit_task(user_id: str, task_id: str, body: TaskEdit, svc: Services = Depends(get_services)) -> dict:
    changes: dict[str, Any] = {k: v for k in ("title", "status") if (v := getattr(body, k)) is not None}
    if "due_on" in body.model_fields_set:
        changes["due_on"] = body.due_on.isoformat() if body.due_on else None
    return svc.repo.update_task(user_id, task_id, **changes)


@router.delete("/users/{user_id}/tasks/{task_id}")
def delete_task(user_id: str, task_id: str, svc: Services = Depends(get_services)) -> dict:
    if not svc.repo.delete_task(user_id, task_id):
        raise HTTPException(404, "task not found")
    return {"ok": True}


# --- model settings ----------------------------------------------------------

Provider = Literal["local", "gemini", "groq", "openai", "ollama", "openai_compatible"]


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
def current_model(svc: Services = Depends(get_services)) -> dict:
    return svc.describe_model()


@router.post("/settings/model/options")
def model_options(body: ModelIn, svc: Services = Depends(_model_access)) -> dict:
    """List the models a provider offers for this key."""
    base = (body.base_url or DEFAULT_BASE_URLS.get(body.provider, "")).rstrip("/")
    if not base.startswith(("http://", "https://")):
        raise HTTPException(422, "Enter the server address, starting with http:// or https://.")
    key = body.api_key.get_secret_value() or svc.saved_key(body.provider, body.base_url)
    try:
        response = httpx.get(f"{base}/models", timeout=10, headers={"Authorization": f"Bearer {key}"} if key else {})
    except httpx.HTTPError:
        raise HTTPException(502, "Couldn't reach that provider. Check the address and that it's running.") from None
    if response.status_code in (400, 401, 403):
        raise HTTPException(422, "The provider didn't accept that key.")
    try:
        items = response.json()["data"]
        names = sorted({str(item["id"]).removeprefix("models/") for item in items})
    except (ValueError, KeyError, TypeError):
        raise HTTPException(502, "The provider didn't return a list of models. You can type a model name instead.") from None
    return {"models": names[:500]}


@router.post("/settings/model")
def connect_model(body: ModelIn, svc: Services = Depends(_model_access)) -> dict:
    """Switch models after a test call succeeds. The key is held in memory and never written to disk."""
    try:
        svc.connect_model(body.provider, body.model.strip(), body.api_key.get_secret_value(), body.base_url.strip())
    except ModelSettingsError as exc:
        raise HTTPException(422, str(exc)) from None
    return svc.describe_model()
