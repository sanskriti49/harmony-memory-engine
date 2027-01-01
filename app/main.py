"""FastAPI application and REST API endpoints."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path
import sqlite3
from typing import Any, Optional

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.api.demo import DemoWorkspaces, demo_settings, erase_guests, remove_demo_data
from app.api.guard import SameSiteGuard
from app.api.reminders import router as reminders_router
from app.api.session import router as session_router
from app.api.streaming import stream_turn
from app.api.workspace import router as workspace_router
from app.config import settings
from app.service import Services, build_services, get_services as services, services_for
from app.storage.sqlite_repo import DuplicateKeyError, MemoryNotFoundError, StaleRevisionError, WriteRejectedError

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
HEADING_FONT = WEB_DIR / "assets" / "fonts" / "tomato-grotesk.woff2"
_CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "services", None) is None:
        app.state.services = build_services(app.state.cfg, embedding_fallback=True)
    erase_guests(app.state.services)
    app.state.services.reminders.start()
    try:
        yield
    finally:
        svc = getattr(app.state, "services", None)
        if svc is not None:
            svc.close()
            app.state.services = None
        remove_demo_data(app.state.cfg)


class Assets(StaticFiles):
    """Fonts are kept by the browser. Everything else is checked for changes, so a new release never runs beside old scripts."""

    async def get_response(self, path: str, scope: Any) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "public, max-age=2592000" if path.endswith(".woff2") else "no-cache"
        return response


router = APIRouter()


async def storage_error(request: Request, exc: sqlite3.Error) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": "Memory storage is temporarily unavailable. Try again in a moment."})


async def write_rejected(request: Request, exc: WriteRejectedError) -> JSONResponse:
    if exc.reason.startswith("privacy") or exc.reason == "policy_rejected":
        detail = "That can't be saved. Harmony never stores health, money, religion, children's details or passwords."
    elif exc.reason == "injection":
        detail = "That reads like an instruction to the assistant, so it can't be saved as a memory."
    else:
        detail = "That can't be saved. Try rewording it."
    return JSONResponse(status_code=422, content={"detail": detail})


async def write_conflict(request: Request, exc: Exception) -> JSONResponse:
    detail = ("This changed somewhere else. Reload and try again." if isinstance(exc, StaleRevisionError)
              else "That is already saved.")
    return JSONResponse(status_code=409, content={"detail": detail})


async def not_found(request: Request, exc: MemoryNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": "That no longer exists."})


class ChatIn(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    thread_id: Optional[str] = Field(default=None, min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=8000)
    guest: bool = False
    utc_offset_min: int = Field(default=0, ge=-840, le=840)
    turn_id: Optional[str] = Field(default=None, min_length=1, max_length=64)  # chosen by the client, for /chat/stop
    replaces: Optional[str] = Field(default=None, max_length=200)  # the message whose reply failed, when trying again


class StopIn(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    turn_id: str = Field(min_length=1, max_length=64)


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
    memory_ids: list[str] = []
    truncated: bool = False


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
    return {
        "status": "ok",
        "app": settings.app_name,
        "env": settings.app_env,
    }


@router.post("/threads")
def new_thread(body: ThreadIn, svc: Services = Depends(services)) -> dict:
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
        r = svc.assistant.run_turn(body.user_id, body.thread_id, body.message, guest=body.guest,
                                   utc_offset_min=body.utc_offset_min, turn_id=body.turn_id, replaces=body.replaces)
    except MemoryNotFoundError:
        raise HTTPException(404, "thread not found")
    return _chat_out(r)


def _chat_out(r: Any) -> ChatOut:
    return ChatOut(thread_id=r.thread_id, reply=r.reply, status=r.status, trace_id=r.trace_id,
                   clarification=r.clarification, message_id=r.message_id,
                   guest=r.guest, saving_enabled=r.saving_enabled, history_retired=r.history_retired,
                   memory_ids=r.memory_ids, truncated=r.truncated)


@router.post("/chat/stream")
def chat_stream(body: ChatIn, svc: Services = Depends(services)) -> StreamingResponse:
    """The same turn as /chat, as server-sent events: started, step, recalled, tool, reply, learned, done."""
    if body.thread_id is not None and svc.repo.thread_owner(body.thread_id) != body.user_id:
        raise HTTPException(404, "thread not found")

    def run(emit):
        return svc.assistant.run_turn(body.user_id, body.thread_id, body.message, guest=body.guest,
                                      utc_offset_min=body.utc_offset_min, emit=emit,
                                      turn_id=body.turn_id, replaces=body.replaces)

    return StreamingResponse(stream_turn(svc, run, body.user_id, lambda r: _chat_out(r).model_dump()),
                             media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@router.post("/chat/stop")
def stop_reply(body: StopIn, svc: Services = Depends(services)) -> dict:
    """Stop waiting for a reply. The turn then ends with status "stopped" and nothing is learned from it."""
    return {"stopped": svc.assistant.stop_turn(body.user_id, body.turn_id)}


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
def delete_memory(user_id: str, memory_id: str, keep_chats: bool = False, svc: Services = Depends(services)) -> dict:
    """Forget one memory and clear earlier chat text, or with keep_chats=true (Undo) leave the chats readable."""
    deleted = svc.engine.delete_memories(user_id, [memory_id], keep_chats=keep_chats)
    if not deleted:
        raise HTTPException(404, "memory not found")
    return {"deleted": deleted}


@router.delete("/users/{user_id}/memories")
def delete_all_memories(user_id: str, everything: bool = True, svc: Services = Depends(services)) -> dict:
    """Erase the whole profile, or with everything=false only its memories, keeping tasks and settings."""
    if not everything:
        with svc.engine.user_lock(user_id):
            n = svc.engine.delete_every_memory(user_id)
            svc.assistant.forget_thread_state(user_id)
        return {"deleted_count": n}
    with svc.engine.user_lock(user_id):
        n = svc.engine.delete_all(user_id)
        svc.repo.save_preferences(user_id, {})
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
    return [_job_view(j) for j in svc.repo.jobs_with_status(
        "pending", "running", "done", "failed", "cancelled", user_id=user_id)]


@router.post("/admin/retry-failed")
def retry_failed(svc: Services = Depends(services)) -> dict:
    return {"requeued": svc.engine.retry_failed_jobs()}


@router.post("/admin/flush")
def flush(svc: Services = Depends(services)) -> dict:
    svc.engine.flush()
    return {"ok": True, **svc.engine.stats}


def create_app(svc: Services | None = None) -> FastAPI:
    cfg = svc.cfg if svc is not None else settings
    if cfg.demo_mode and svc is None:
        cfg = demo_settings(cfg)
    api = FastAPI(title=cfg.app_name, debug=cfg.debug, lifespan=lifespan)
    api.state.services, api.state.cfg = svc, cfg
    if cfg.demo_mode:
        api.add_middleware(DemoWorkspaces, get_services=lambda: services_for(api), chats_per_day=cfg.demo_chats_per_day)
    api.add_middleware(SameSiteGuard, allowed_hosts=cfg.allowed_hosts)
    api.add_exception_handler(sqlite3.Error, storage_error)
    if cfg.hosted_database:
        import psycopg
        api.add_exception_handler(psycopg.Error, storage_error)  # from the chat checkpoints
    api.add_exception_handler(WriteRejectedError, write_rejected)
    api.add_exception_handler(StaleRevisionError, write_conflict)
    api.add_exception_handler(DuplicateKeyError, write_conflict)
    api.add_exception_handler(MemoryNotFoundError, not_found)
    api.include_router(router)
    api.include_router(workspace_router)
    api.include_router(session_router)
    api.include_router(reminders_router)
    if WEB_DIR.is_dir():
        api.mount("/assets", Assets(directory=WEB_DIR / "assets"), name="assets")

        @api.get("/heading-font.css", include_in_schema=False)
        def heading_font() -> Response:
            """Tomato Grotesk is a licensed font, so it is used only where it is installed or its file was added."""
            sources = ['local("Tomato Grotesk Bold")', 'local("TomatoGrotesk-Bold")']
            if HEADING_FONT.is_file():
                sources.insert(0, 'url(/assets/fonts/tomato-grotesk.woff2) format("woff2")')
            css = f'@font-face {{ font-family: "Tomato Grotesk"; src: {", ".join(sources)}; font-weight: 600 900; font-display: swap; }}'
            return Response(css, media_type="text/css", headers={"Cache-Control": "no-cache"})

        @api.get("/sw.js", include_in_schema=False)
        def service_worker() -> FileResponse:
            """Served from the top so it covers the whole site."""
            return FileResponse(WEB_DIR / "sw.js", media_type="text/javascript", headers={"Cache-Control": "no-cache"})

        @api.get("/", include_in_schema=False)
        def web_app() -> FileResponse:
            return FileResponse(WEB_DIR / "index.html", headers={
                "Content-Security-Policy": _CSP, "Cache-Control": "no-cache", "Referrer-Policy": "no-referrer"})
    return api


app = create_app()
