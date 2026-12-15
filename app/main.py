"""FastAPI application. Every route goes through the same Services instance
(MemoryEngine + Assistant graph), so API and chat share policy and persistence.

Authentication is out of scope: `user_id` is taken from the request. In
production it must come from the authenticated session, never the client body.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import sqlite3
from typing import Optional

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.service import Services, build_services
from app.storage.sqlite_repo import MemoryNotFoundError


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "services", None) is None:
        app.state.services = build_services(settings)
    try:
        yield
    finally:
        svc = getattr(app.state, "services", None)
        if svc is not None:
            svc.close()
            app.state.services = None


router = APIRouter()


async def storage_error(request: Request, exc: sqlite3.Error) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": "Memory storage is temporarily unavailable."})


def services(request: Request) -> Services:
    svc = getattr(request.app.state, "services", None)
    if svc is None:
        svc = request.app.state.services = build_services(settings)
    return svc


class ChatIn(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    thread_id: Optional[str] = Field(default=None, min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=8000)
    guest: bool = False


class ChatOut(BaseModel):
    thread_id: str
    reply: Optional[str]
    status: str
    trace_id: Optional[str] = None
    clarification: Optional[dict] = None
    message_id: str
    guest: bool = False
    saving_enabled: bool = True
    history_retired: bool = False


class ThreadIn(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)


class MemoryOut(BaseModel):
    memory_id: str
    key: str
    value: str
    kind: str
    revision: int
    updated_at: str
    expires_at: Optional[str] = None
    applies_when: str = ""


@router.get("/health")
def health_check() -> dict[str, str]:
    """Basic health check endpoint."""
    return {
        "status": "ok",
        "app": settings.app_name,
        "env": settings.app_env,
    }


@router.post("/threads")
def new_thread(body: ThreadIn, svc: Services = Depends(services)) -> dict:
    """Start a new conversation: no short-term context, long-term memory via retrieval."""
    return {"thread_id": svc.assistant.new_thread(body.user_id)}


@router.get("/config")
def public_config(svc: Services = Depends(services)) -> dict:
    cfg = svc.cfg
    return {"provider": cfg.llm_provider, "mode": cfg.extraction_mode,
            "scripted": cfg.llm_provider == "mock",
            "models": {"response": cfg.llm_response_model or cfg.llm_model,
                       "extraction": cfg.llm_extraction_model or cfg.llm_model,
                       "reconciliation": cfg.llm_reconciliation_model or cfg.llm_extraction_model or cfg.llm_model}}


@router.post("/threads/{thread_id}/memory-opt-out")
def memory_opt_out(thread_id: str, body: ThreadIn, svc: Services = Depends(services)) -> dict:
    if svc.repo.thread_owner(thread_id) != body.user_id or svc.repo.thread_is_guest(body.user_id, thread_id):
        raise HTTPException(404, "thread not found")
    with svc.engine.user_lock(body.user_id):
        removed = svc.repo.set_thread_do_not_store(body.user_id, thread_id)
        svc.assistant.checkpointer.delete_thread(thread_id)
    return {"thread_id": thread_id, "memory_enabled": False, "deleted_count": removed}


@router.post("/chat", response_model=ChatOut)
def chat(body: ChatIn, svc: Services = Depends(services)) -> ChatOut:
    """Send a message. If status == 'clarification_needed', answer by sending the next
    message to the same thread (e.g. "1", "both", "none")."""
    try:
        if body.thread_id is not None and svc.repo.thread_owner(body.thread_id) != body.user_id:
            raise MemoryNotFoundError("thread not found")
        r = svc.assistant.run_turn(body.user_id, body.thread_id, body.message, guest=body.guest)
    except MemoryNotFoundError:
        raise HTTPException(404, "thread not found")
    return ChatOut(thread_id=r.thread_id, reply=r.reply, status=r.status, trace_id=r.trace_id,
                   clarification=r.clarification, message_id=r.message_id,
                   guest=r.guest, saving_enabled=r.saving_enabled, history_retired=r.history_retired)


@router.get("/threads/{thread_id}/clarification")
def pending_clarification(thread_id: str, user_id: str, svc: Services = Depends(services)) -> dict:
    return {"clarification": svc.assistant.pending_clarification(user_id, thread_id)}


@router.get("/users/{user_id}/memories", response_model=list[MemoryOut])
def list_memories(user_id: str, svc: Services = Depends(services)) -> list[MemoryOut]:
    return [
        MemoryOut(memory_id=m.memory_id, key=m.canonical_key, value=m.value, kind=m.category,
                  revision=m.revision, updated_at=m.updated_at.isoformat(),
                  expires_at=m.expires_at.isoformat() if m.expires_at else None,
                  applies_when=str(m.metadata.get("applies_when", "")))
        for m in svc.engine.list_memories(user_id)
    ]


@router.delete("/users/{user_id}/memories/{memory_id}")
def delete_memory(user_id: str, memory_id: str, svc: Services = Depends(services)) -> dict:
    """Returns only after the deletion transaction committed."""
    deleted = svc.engine.delete_memories(user_id, [memory_id])
    if not deleted:
        raise HTTPException(404, "memory not found")
    return {"deleted": deleted}


@router.delete("/users/{user_id}/memories")
def delete_all_memories(user_id: str, svc: Services = Depends(services)) -> dict:
    with svc.engine.user_lock(user_id):
        n = svc.engine.delete_all(user_id)
        svc.assistant.forget_thread_state(user_id)
    return {"deleted_count": n}


@router.get("/users/{user_id}/traces/{trace_id}")
def get_trace(user_id: str, trace_id: str, svc: Services = Depends(services)) -> dict:
    """Developer trace. Memory ids are resolved against CURRENT records: deleted or
    changed memories show as such; the trace itself never stores memory values."""
    tr = svc.repo.get_trace(user_id, trace_id)
    if tr is None:
        raise HTTPException(404, "trace not found")
    current = {r.memory_id: r for r in svc.engine.list_memories(user_id)}
    for item in (tr.get("retrieval") or {}).get("selected", []):
        rec = current.get(item["memory_id"])
        item["current"] = ({"value": rec.value, "revision": rec.revision,
                            "changed_since": rec.revision != item.get("revision")}
                           if rec else {"deleted": True})
    if tr.get("message_id"):
        job = svc.repo.job_for_message(user_id, tr["message_id"])
        if job is not None:
            tr["job"] = _job_view(job)
    return tr


def _job_view(job: dict) -> dict:
    result = job.pop("result_json", None)
    job["result"] = json.loads(result) if result else None
    return job


@router.get("/users/{user_id}/jobs")
def jobs(user_id: str, svc: Services = Depends(services)) -> list[dict]:
    """Extraction job status (ids, status and error class only)."""
    return [_job_view(j) for j in svc.repo.jobs_with_status(
        "pending", "running", "done", "failed", "cancelled", user_id=user_id)]


@router.post("/admin/retry-failed")
def retry_failed(svc: Services = Depends(services)) -> dict:
    """Re-queue extraction jobs that failed on provider errors (max 3 attempts)."""
    return {"requeued": svc.engine.retry_failed_jobs()}


@router.post("/admin/flush")
def flush(svc: Services = Depends(services)) -> dict:
    """Wait for background extraction to finish (demo/evaluation only)."""
    svc.engine.flush()
    return {"ok": True, **svc.engine.stats}


def create_app(svc: Services | None = None) -> FastAPI:
    cfg = svc.cfg if svc is not None else settings
    api = FastAPI(title=cfg.app_name, debug=cfg.debug, lifespan=lifespan)
    api.state.services = svc
    api.add_exception_handler(sqlite3.Error, storage_error)
    api.include_router(router)
    return api


app = create_app()
