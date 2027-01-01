"""Run a chat turn on a worker thread and stream its progress as server-sent events."""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from typing import Any, Callable, Iterator, Optional

from app.service import Services
from app.storage.sqlite_repo import MemoryNotFoundError

log = logging.getLogger("harmony.stream")

LEARNING_TIMEOUT_S = 45.0
HEARTBEAT_S = 10.0
_END = object()


def _event(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def describe_learning(svc: Services, user_id: str, report: Optional[dict]) -> dict[str, Any]:
    """What a turn changed in memory, with values read from the current records."""
    report = report or {}
    changes = []
    for op in report.get("committed", []):
        record = svc.repo.get_by_id(user_id, op["memory_id"])
        if op["op"] == "INVALIDATE":
            changes.append({"op": "removed", "memory_id": op["memory_id"]})
        elif record is not None:
            change = {"op": "added" if op["op"] == "ADD" else "updated", "memory_id": record.memory_id,
                      "value": record.value, "kind": record.category, "revision": record.revision}
            if change["op"] == "updated":
                change["previous"] = next(
                    (v["value"] for v in svc.repo.previous_versions(user_id, record.memory_id)
                     if v["revision"] == op["revision"] - 1), None)
            changes.append(change)
    withheld = sorted({r["reason"].rsplit(":", 1)[-1] for r in report.get("rejected", [])
                       if str(r.get("reason", "")).startswith("privacy")})
    waiting = svc.engine.reviews.waiting(user_id, only=report["waiting"]) if report.get("waiting") else []
    return {"changes": changes, "waiting": waiting, "withheld": withheld, "error": report.get("error")}


def _wait_for_learning(svc: Services, user_id: str, message_id: str, trace_id: Optional[str]) -> Iterator[Optional[dict]]:
    """Yield None while extraction is running, then the finished report."""
    trace = svc.repo.get_trace(user_id, trace_id) if trace_id else None
    write = (trace or {}).get("write") or {}
    if "deferred" not in write:
        yield write
        return
    deadline = time.monotonic() + LEARNING_TIMEOUT_S
    last_beat = time.monotonic()
    while time.monotonic() < deadline:
        job = svc.repo.job_for_message(user_id, message_id)
        if job is None or job["status"] not in ("pending", "running"):
            yield json.loads(job["result_json"]) if job and job["result_json"] else {}
            return
        if time.monotonic() - last_beat > HEARTBEAT_S:
            last_beat = time.monotonic()
            yield None
        time.sleep(0.08)
    yield {"error": "still_working"}


def stream_turn(svc: Services, run: Callable[[Callable[[dict], None]], Any], user_id: str,
                present: Callable[[Any], dict[str, Any]]) -> Iterator[str]:
    events: queue.Queue = queue.Queue()

    def work() -> None:
        try:
            events.put(("result", run(lambda event: events.put(("event", event)))))
        except MemoryNotFoundError:
            events.put(("event", {"type": "error", "message": "That conversation no longer exists."}))
        except Exception:
            log.exception("chat turn failed")
            events.put(("event", {"type": "error", "message": "Something went wrong while answering. Please try again."}))
        finally:
            events.put((_END, None))

    threading.Thread(target=work, name="harmony-turn", daemon=True).start()
    result = None
    while True:
        try:
            kind, payload = events.get(timeout=HEARTBEAT_S)
        except queue.Empty:
            yield ": keep-alive\n\n"
            continue
        if kind is _END:
            break
        if kind == "event":
            yield _event(payload)
        else:
            result = payload
            yield _event({"type": "reply", **present(result)})
    if result is not None and result.trace_id and result.status in ("ok", "degraded", "stopped") and result.saving_enabled:
        for report in _wait_for_learning(svc, user_id, result.message_id, result.trace_id):
            yield ": keep-alive\n\n" if report is None else _event(
                {"type": "learned", **describe_learning(svc, user_id, report)})
    yield _event({"type": "done"})
