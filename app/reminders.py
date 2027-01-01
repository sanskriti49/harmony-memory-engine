"""Work out when each task's reminder falls, and send it as a notification to the person's devices.

Times are kept as the person's own clock says them ("17:00"), and read in the time zone of the device they used last.
The next reminder is held in memory, so a free database can sleep until there is something to send.
"""

from __future__ import annotations

import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from functools import cached_property, lru_cache
from typing import Any, Optional
from zoneinfo import ZoneInfo

from app.agent.dates import describe, next_due
from app.preferences import Preferences
from app.push import Pusher, new_key

log = logging.getLogger("harmony.reminders")

EVENING = "18:00"  # when to mention something due today that was added, or switched on, after the morning
LATE = timedelta(hours=24)  # a reminder missed while the server slept is still sent for this long
LOOK_AHEAD = timedelta(days=1)
CHECK_S = 30  # the clock can jump, as when a laptop wakes
_WORKSPACE = re.compile(r"^demo-[0-9a-f]{24}-")  # added to user ids on a shared server
DEFAULT_MORNING = Preferences.model_fields["day_reminder"].default


@lru_cache(maxsize=256)
def zone_of(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except (ValueError, OSError, LookupError):
        return ZoneInfo("UTC")


def _at(day: date, clock: str, zone: ZoneInfo) -> datetime:
    return datetime.combine(day, time.fromisoformat(clock), zone).astimezone(timezone.utc)


def _clocks(task: dict[str, Any], morning: str) -> list[str]:
    if task["due_time"]:
        return [task["due_time"]]
    return [morning, EVENING] if morning and morning < EVENING else [morning] if morning else []


def next_reminder(task: dict[str, Any], zone: ZoneInfo, morning: str, after: datetime) -> Optional[datetime]:
    """When to next mention this task, later than `after` and than whatever has already been dealt with."""
    if task["status"] != "open" or not task["due_on"]:
        return None
    if task["snoozed_until"]:
        return datetime.fromisoformat(task["snoozed_until"])
    if task["settled_until"]:
        after = max(after, datetime.fromisoformat(task["settled_until"]))
    day = date.fromisoformat(task["due_on"])
    start = date.fromisoformat(task["repeats_from"]) if task["repeats_from"] else day
    for _ in range(4):  # a repeating task is mentioned each time it comes round, even if the last one wasn't ticked off
        for clock in _clocks(task, morning):
            if (moment := _at(day, clock, zone)) > after:
                return moment
        if not task["repeats"]:
            return None
        day = next_due(task["repeats"], start, day, max(day, after.astimezone(zone).date() - timedelta(days=1)))
    return None


def settled(task: dict[str, Any], moment: datetime, zone: ZoneInfo) -> datetime:
    """Once this reminder has been given, nothing more is said before this. One mention a day is enough without a time."""
    return moment if task["due_time"] else max(moment, _at(moment.astimezone(zone).date(), EVENING, zone))


def when_due(task: dict[str, Any], today: date) -> str:
    return describe(date.fromisoformat(task["due_on"]), today) + (f" at {task['due_time']}" if task["due_time"] else "")


def _message(due: list[tuple[dict[str, Any], datetime]], user_id: str, now: datetime, zone: ZoneInfo) -> dict[str, Any]:
    tasks = [task for task, _ in due]
    first, moment = due[0]
    profile = _WORKSPACE.sub("", user_id)
    if len(due) > 1:
        return {"title": f"{len(due)} reminders", "body": "\n".join(t["title"][:80] for t in tasks[:5]) + ("\n…" if len(due) > 5 else ""),
                "tag": f"many-{moment.isoformat()}", "tasks": [t["task_id"] for t in tasks[:10]], "user": profile}
    day = moment.astimezone(zone).date()
    said = when_due(first | {"due_on": day.isoformat()}, now.astimezone(zone).date())
    late = not first["snoozed_until"] and now - moment > timedelta(minutes=10)
    return {"title": first["title"][:200], "body": f"{'Was due' if late else 'Due'} {said}", "tag": first["task_id"],
            "tasks": [first["task_id"]], "user": profile}


class Reminders:
    def __init__(self, repo: Any, pusher: Optional[Pusher] = None) -> None:
        self.repo = repo
        self._given = pusher
        self._changed, self._stopping = threading.Event(), False
        self._thread: Optional[threading.Thread] = None
        self._waiting: dict[str, tuple[int, datetime]] = {}  # people no push service would take a message for, and when to try again
        repo.reminders_changed = self._changed.set

    @cached_property
    def pusher(self) -> Pusher:
        """Made when first needed, as most servers never send a notification."""
        return self._given or Pusher(self.repo.server_secret("push_key", new_key))

    # --- running in the background ---

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="reminders", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stopping = True
        self._changed.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if "pusher" in self.__dict__:
            self.pusher.close()

    def _run(self) -> None:
        self._changed.set()
        due = datetime.now(timezone.utc)
        while not self._stopping:
            now = datetime.now(timezone.utc)
            if self._changed.is_set() or now >= due:
                self._changed.clear()
                try:
                    due = self.send_due(now)
                except Exception as exc:  # most likely the database didn't answer
                    log.warning("reminders couldn't be checked (%s)", type(exc).__name__)
                    due = now + timedelta(minutes=5)
            self._changed.wait(min(CHECK_S, max(0.0, (due - datetime.now(timezone.utc)).total_seconds())))

    # --- one check ---

    def send_due(self, now: datetime) -> datetime:
        """Send everything that has fallen due, and return when to look again."""
        look_again, outgoing = now + LOOK_AHEAD, []
        for user_id, person in self.repo.people_to_remind((now - 2 * LATE).date(), (now + 2 * LOOK_AHEAD).date()).items():
            if (wait := self._waiting.get(user_id)) and wait[1] > now:
                look_again = min(look_again, wait[1])
                continue
            zone, morning = zone_of(person["devices"][0]["zone"]), person["preferences"].get("day_reminder", DEFAULT_MORNING)
            after = max(now - LATE, min(datetime.fromisoformat(d["created_at"]) for d in person["devices"]))
            due = []
            for task in person["tasks"]:
                moment = next_reminder(task, zone, morning, after)
                if moment is not None and moment <= now:
                    due.append((task, moment))
                elif moment is not None:
                    look_again = min(look_again, moment)
            # Claimed first, so two servers running for a moment during an update don't both send it.
            due = [(t, m) for t, m in due if self.repo.settle_task(t, settled(t, m, zone))]
            if due:
                outgoing.append((user_id, person["devices"], due, now, zone))
                look_again = min(look_again, now)  # a repeating task's next one may be soon
        if outgoing:
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(lambda job: self._deliver(*job), outgoing))
        return look_again

    def _deliver(self, user_id: str, devices: list[dict[str, Any]], due: list[tuple[dict[str, Any], datetime]], now: datetime, zone: ZoneInfo) -> None:
        """If no device could be reached for now, put the reminders back and leave this person for a while."""
        if "ok" in (results := self.send(user_id, devices, _message(due, user_id, now, zone))) or "later" not in results:
            self._waiting.pop(user_id, None)
            return
        for task, moment in due:
            self.repo.unsettle_task(task, settled(task, moment, zone))
        tries = self._waiting.get(user_id, (0, now))[0] + 1
        self._waiting[user_id] = (tries, now + timedelta(minutes=min(2 ** (tries - 1), 30)))

    def send(self, user_id: str, devices: list[dict[str, Any]], message: dict[str, Any]) -> list[str]:
        results = []
        for device in devices:
            results.append(result := self.pusher.send(device, message))
            if result == "gone":
                self.repo.forget_device(user_id, device["endpoint"])
        return results
