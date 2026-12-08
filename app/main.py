"""FastAPI application. Every route goes through the same Services instance
(MemoryEngine + Assistant graph), so API and chat share policy and persistence.

Authentication is out of scope: `user_id` is taken from the request. In
production it must come from the authenticated session, never the client body.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from app.config import settings
from app.service import Services, build_services
from app.storage.sqlite_repo import MemoryNotFoundError


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "services", None) is None:
        app.state.services = build_services(settings)
    yield
    svc = getattr(app.state, "services", None)
    if svc is not None:
        svc.engine.shutdown()


app = FastAPI(title=settings.app_name, debug=settings.debug, lifespan=lifespan)


def services(request: Request) -> Services:
    svc = getattr(request.app.state, "services", None)
    if svc is None:
        svc = request.app.state.services = build_services(settings)
    return svc


class ChatIn(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    thread_id: Optional[str] = None
    message: str = Field(min_length=1, max_length=8000)


class ChatOut(BaseModel):
    thread_id: str
    reply: Optional[str]
    status: str
    trace_id: Optional[str] = None
    clarification: Optional[dict] = None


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


@app.get("/health")
def health_check() -> dict[str, str]:
    """Basic health check endpoint."""
    return {
        "status": "ok",
        "app": settings.app_name,
        "env": settings.app_env,
    }


@app.post("/threads")
def new_thread(body: ThreadIn, svc: Services = Depends(services)) -> dict:
    """Start a new conversation: no short-term context, long-term memory via retrieval."""
    return {"thread_id": svc.assistant.new_thread(body.user_id)}


@app.post("/chat", response_model=ChatOut)
def chat(body: ChatIn, svc: Services = Depends(services)) -> ChatOut:
    """Send a message. If status == 'clarification_needed', answer by sending the next
    message to the same thread (e.g. "1", "both", "none")."""
    try:
        r = svc.assistant.run_turn(body.user_id, body.thread_id, body.message)
    except MemoryNotFoundError:
        raise HTTPException(404, "thread not found")
    return ChatOut(thread_id=r.thread_id, reply=r.reply, status=r.status, trace_id=r.trace_id,
                   clarification=r.clarification)


@app.get("/threads/{thread_id}/clarification")
def pending_clarification(thread_id: str, user_id: str, svc: Services = Depends(services)) -> dict:
    return {"clarification": svc.assistant.pending_clarification(user_id, thread_id)}


@app.get("/users/{user_id}/memories", response_model=list[MemoryOut])
def list_memories(user_id: str, svc: Services = Depends(services)) -> list[MemoryOut]:
    return [
        MemoryOut(memory_id=m.memory_id, key=m.canonical_key, value=m.value, kind=m.category,
                  revision=m.revision, updated_at=m.updated_at.isoformat(),
                  expires_at=m.expires_at.isoformat() if m.expires_at else None,
                  applies_when=str(m.metadata.get("applies_when", "")))
        for m in svc.engine.list_memories(user_id)
    ]


@app.delete("/users/{user_id}/memories/{memory_id}")
def delete_memory(user_id: str, memory_id: str, svc: Services = Depends(services)) -> dict:
    """Returns only after the deletion transaction committed."""
    deleted = svc.engine.delete_memories(user_id, [memory_id])
    if not deleted:
        raise HTTPException(404, "memory not found")
    return {"deleted": deleted}


@app.delete("/users/{user_id}/memories")
def delete_all_memories(user_id: str, svc: Services = Depends(services)) -> dict:
    n = svc.engine.delete_all(user_id)
    svc.assistant.forget_thread_state(user_id)
    return {"deleted_count": n}


@app.get("/users/{user_id}/traces/{trace_id}")
def get_trace(user_id: str, trace_id: str, svc: Services = Depends(services)) -> dict:
    """Developer trace. Memory ids are resolved against CURRENT records: deleted or
    changed memories show as such; the trace itself never stores memory values."""
    tr = svc.repo.get_trace(user_id, trace_id)
    if tr is None:
        raise HTTPException(404, "trace not found")
    for item in (tr.get("retrieval") or {}).get("selected", []):
        rec = svc.repo.get_by_id(user_id, item["memory_id"])
        item["current"] = ({"value": rec.value, "revision": rec.revision,
                            "changed_since": rec.revision != item.get("revision")}
                           if rec else {"deleted": True})
    return tr


@app.get("/users/{user_id}/jobs")
def jobs(user_id: str, svc: Services = Depends(services)) -> list[dict]:
    """Extraction job status (ids, status and error class only)."""
    return [j for j in svc.repo.jobs_with_status("pending", "running", "done", "failed", "cancelled")
            if j["user_id"] == user_id]


@app.post("/admin/retry-failed")
def retry_failed(svc: Services = Depends(services)) -> dict:
    """Re-queue extraction jobs that failed on provider errors (max 3 attempts)."""
    return {"requeued": svc.engine.retry_failed_jobs()}


@app.post("/admin/flush")
def flush(svc: Services = Depends(services)) -> dict:
    """Wait for background extraction to finish (demo/evaluation only)."""
    svc.engine.flush()
    return {"ok": True, **svc.engine.stats}
