"""Devices that get notifications, and answers to a reminder."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.preferences import load_preferences
from app.push import known_service, valid_keys
from app.reminders import LATE, next_reminder, settled, zone_of
from app.service import Services, get_services

router = APIRouter(prefix="/users/{user_id}")

Zone = Annotated[str, Field(max_length=64)]
_HOST = re.compile(r"[A-Za-z0-9.-]{1,253}")


class DeviceKeys(BaseModel):
    p256dh: str = Field(max_length=200)
    auth: str = Field(max_length=100)


class DeviceIn(BaseModel):
    endpoint: str = Field(max_length=2000)
    keys: DeviceKeys
    zone: Zone = ""


class DeviceOut(BaseModel):
    endpoint: str = Field(max_length=2000)


class Reminded(BaseModel):
    zone: Zone = ""
    again_in_min: Optional[int] = Field(default=None, ge=1, le=1440)


def with_reminders(svc: Services, user_id: str, tasks: list[dict[str, Any]], zone: str) -> list[dict[str, Any]]:
    """Each task with the moment of its next reminder, which may have just passed if nobody has answered it."""
    morning, after = load_preferences(svc.repo, user_id).day_reminder, datetime.now(timezone.utc) - LATE
    moments = (next_reminder(task, zone_of(zone), morning, after) for task in tasks)
    return [task | {"remind_at": moment.isoformat() if moment else None} for task, moment in zip(tasks, moments)]


@router.get("/devices")
def notification_key(user_id: str, svc: Services = Depends(get_services)) -> dict:
    """The key a browser needs before it will accept notifications from this server."""
    return {"key": svc.reminders.pusher.public_key}


@router.put("/devices")
def add_device(user_id: str, body: DeviceIn, request: Request, svc: Services = Depends(get_services)) -> dict:
    if not known_service(body.endpoint) or not valid_keys(body.keys.p256dh, body.keys.auth):
        raise HTTPException(422, "This browser's notification service isn't supported.")
    host = request.headers.get("host", "").partition(":")[0]
    workspace = getattr(request.state, "visitor", "")
    svc.repo.save_device(user_id, body.endpoint, p256dh=body.keys.p256dh, auth=body.keys.auth, zone=body.zone,
                         site=host if _HOST.fullmatch(host) else "", workspace=f"demo-{workspace}-" if workspace else "")
    return {"ok": True}


@router.delete("/devices")
def remove_device(user_id: str, body: DeviceOut, svc: Services = Depends(get_services)) -> dict:
    return {"removed": svc.repo.forget_device(user_id, body.endpoint)}


@router.post("/devices/test")
def test_device(user_id: str, body: DeviceOut, svc: Services = Depends(get_services)) -> dict:
    device = next((d for d in svc.repo.devices(user_id) if d["endpoint"] == body.endpoint), None)
    if device is None:
        raise HTTPException(404, "Turn notifications on for this device first.")
    message = {"title": "Notifications are on", "body": "Reminders will look like this.", "tag": "test", "tasks": [], "user": user_id}
    if svc.reminders.send(user_id, [device], message) != ["ok"]:
        raise HTTPException(502, "The notification couldn't be sent. Turn notifications off and on again, then retry.")
    return {"ok": True}


@router.post("/tasks/{task_id}/reminded")
def answer_reminder(user_id: str, task_id: str, body: Reminded, svc: Services = Depends(get_services)) -> dict:
    """The person has seen this reminder, or wants it again in a while."""
    now, task, zone = datetime.now(timezone.utc), svc.repo.get_task(user_id, task_id), zone_of(body.zone)
    moment = next_reminder(task, zone, load_preferences(svc.repo, user_id).day_reminder, now - LATE)
    until = settled(task, moment, zone) if moment and moment <= now else now
    if task["settled_until"]:  # already given by a notification, which also settles the rest of that day
        until = max(until, datetime.fromisoformat(task["settled_until"]))
    again = now + timedelta(minutes=body.again_in_min) if body.again_in_min else None
    return svc.repo.answer_reminder(user_id, task_id, until, again)
