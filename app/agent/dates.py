"""Resolve natural-language dates ("next Friday", "in 3 weeks", "4 May") to calendar dates."""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Optional

_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTHS |= {name.lower(): i for i, name in enumerate(calendar.month_abbr) if name}
_MONTHS["sept"] = 9
_WEEKDAY = "|".join(_WEEKDAYS)
_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))
_WORD_NUMBERS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                 "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_COUNT = r"\d{1,3}|" + "|".join(_WORD_NUMBERS)

_PATTERN = re.compile(
    rf"\b(?:(?:on|by|for|before|until|due)\s+)?(?:the\s+)?(?:"
    rf"(?P<iso>\d{{4}}-\d{{2}}-\d{{2}})"
    rf"|(?P<rel>day after tomorrow|today|tonight|tomorrow|end of (?:the )?month|next week|next month|this weekend)"
    rf"|in\s+(?P<count>{_COUNT})\s+(?P<unit>days?|weeks?|months?)"
    rf"|(?P<count2>{_COUNT})\s+(?P<unit2>days?|weeks?|months?)\s+from\s+(?:now|today)"
    rf"|(?P<next>next\s+|this\s+|coming\s+)?(?P<weekday>{_WEEKDAY})"
    rf"|(?P<d1>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<m1>{_MONTH})\b\.?(?:,?\s+(?P<y1>\d{{4}}))?"
    rf"|(?P<m2>{_MONTH})\.?\s+(?P<d2>\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(?P<y2>\d{{4}}))?"
    rf")\b",
    re.I,
)


@dataclass(frozen=True)
class FoundDate:
    day: date
    start: int
    end: int


def _add_months(day: date, months: int) -> date:
    index = day.month - 1 + months
    year, month = day.year + index // 12, index % 12 + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def _calendar_date(day: int, month: int, year: Optional[int], today: date) -> Optional[date]:
    try:
        found = date(year or today.year, month, day)
        return found if year or found >= today else date(today.year + 1, month, day)
    except ValueError:
        return None


def _shift(today: date, count: str, unit: str) -> date:
    n = int(count) if count.isdigit() else _WORD_NUMBERS[count.lower()]
    if unit.lower().startswith("month"):
        return _add_months(today, n)
    return today + timedelta(days=n * (7 if unit.lower().startswith("week") else 1))


def _resolve(m: re.Match, today: date) -> Optional[date]:
    g = m.groupdict()
    if g["iso"]:
        try:
            return date.fromisoformat(g["iso"])
        except ValueError:
            return None
    if g["rel"]:
        rel = g["rel"].lower()
        if rel in ("today", "tonight"):
            return today
        if rel == "tomorrow":
            return today + timedelta(days=1)
        if rel == "day after tomorrow":
            return today + timedelta(days=2)
        if rel == "next week":
            return today + timedelta(days=7 - today.weekday())
        if rel == "next month":
            return _add_months(today.replace(day=1), 1)
        if rel == "this weekend":
            return today + timedelta(days=(5 - today.weekday()) % 7) if today.weekday() != 6 else today
        return today.replace(day=calendar.monthrange(today.year, today.month)[1])
    if g["count"]:
        return _shift(today, g["count"], g["unit"])
    if g["count2"]:
        return _shift(today, g["count2"], g["unit2"])
    if g["weekday"]:
        target = _WEEKDAYS.index(g["weekday"].lower())
        if (g["next"] or "").strip().lower() == "next":
            return today + timedelta(days=7 - today.weekday() + target)
        ahead = (target - today.weekday()) % 7 or 7
        return today + timedelta(days=ahead)
    if g["d1"]:
        return _calendar_date(int(g["d1"]), _MONTHS[g["m1"].lower()], int(g["y1"]) if g["y1"] else None, today)
    return _calendar_date(int(g["d2"]), _MONTHS[g["m2"].lower()], int(g["y2"]) if g["y2"] else None, today)


def find_date(text: str, today: date) -> Optional[FoundDate]:
    """First date mentioned in `text`. Bare weekdays and month days resolve to the next occurrence."""
    for m in _PATTERN.finditer(text):
        day = _resolve(m, today)
        if day is not None:
            return FoundDate(day, m.start(), m.end())
    return None


_TIME = re.compile(
    rf"\b(?:in\s+(?:(?P<half>half\s+an\s+hour)|(?P<count>\d{{1,3}}|{'|'.join(_WORD_NUMBERS)})\s+(?P<unit>hours?|hrs?|minutes?|mins?))"
    rf"|(?P<lead>(?:at|by|around|before|after)\s+)?(?:(?P<word>noon|midday|midnight)"
    rf"|(?P<hour>\d{{1,2}})(?:[:.](?P<minute>[0-5]\d))?\s*(?P<half_day>[ap]\.?m\b\.?)"
    rf"|(?P<hour24>[01]?\d|2[0-3]):(?P<minute24>[0-5]\d))|at\s+(?P<bare>1[0-2]|[1-9])(?=\s*(?:$|[.,!?]|o['’]?clock|today|tonight|tomorrow|on\b|every\b)))(?![\w:])", re.I)


@dataclass(frozen=True)
class FoundTime:
    label: str  # how to write it in a task's title
    day: date
    start: int
    end: int
    relative: bool = False  # "in 2 hours" means nothing later on, so it's rewritten as a clock time


def find_time(text: str, now: datetime) -> Optional[FoundTime]:
    """'at 6pm', '9:30', 'at noon' or 'in 2 hours', with the day it next comes round. `now` is the person's own time."""
    for m in _TIME.finditer(text):
        if m["half"] or m["count"]:
            n = 30 if m["half"] else int(m["count"]) if m["count"].isdigit() else _WORD_NUMBERS[m["count"].lower()]
            moment = now + timedelta(minutes=n if m["half"] or m["unit"].lower().startswith("m") else n * 60)
            return FoundTime(f"at {moment:%H:%M}", moment.date(), m.start(), m.end(), relative=True)
        if m["word"]:
            hour, minute = (0 if m["word"].lower() == "midnight" else 12), 0
        elif m["hour"]:
            if not 1 <= int(m["hour"]) <= 12:
                continue
            hour, minute = int(m["hour"]) % 12 + (12 if m["half_day"].lower().startswith("p") else 0), int(m["minute"] or 0)
        elif m["hour24"]:
            hour, minute = int(m["hour24"]), int(m["minute24"])
        else:  # "at 5" could be either, so it has passed only once the later one has
            hour, minute = int(m["bare"]) % 12 + 12, 0
        passed = (hour, minute) <= (now.hour, now.minute)
        label = m[0].strip()
        return FoundTime(label if m["lead"] or m["bare"] else f"at {label}", now.date() + timedelta(days=passed), m.start(), m.end())
    return None


_REPEAT = re.compile(rf"\b(?:every\s+(?P<other>(?:other|second)\s+)?(?:(?P<weekday>{'|'.join(_WEEKDAYS)})s?|(?P<unit>day|weekday|week|month))"
                     rf"|(?P<fortnight>every\s+(?:2|two)\s+weeks|every\s+fortnight|fortnightly)|(?P<word>daily|weekly|monthly))\b", re.I)
REPEATS = ("daily", "weekdays", "weekly", "fortnightly", "monthly")
OTHER_REPEAT = re.compile(r"\b(?:every\s+(?:\d+|other|second|third|few|two|three|four|five|six|year|hour|morning|evening|night|weekend)\b|yearly\b|annually\b|hourly\b)", re.I)


@dataclass(frozen=True)
class FoundRepeat:
    repeats: str
    first: date
    start: int
    end: int


def find_repeat(text: str, today: date) -> Optional[FoundRepeat]:
    """'every Monday', 'every weekday', 'monthly'... with the first day it falls on."""
    m = next((m for m in _REPEAT.finditer(text) if not m["other"] or m["weekday"] or m["unit"].lower() == "week"), None)
    if m is None:
        return None
    if m["weekday"]:
        first = today + timedelta(days=(_WEEKDAYS.index(m["weekday"].lower()) - today.weekday()) % 7)
        return FoundRepeat("fortnightly" if m["other"] else "weekly", first, m.start(), m.end())
    if m["fortnight"] or m["other"]:
        return FoundRepeat("fortnightly", today, m.start(), m.end())
    repeats = {"day": "daily", "weekday": "weekdays", "week": "weekly", "month": "monthly"}.get((m["unit"] or "").lower()) or m["word"].lower()
    first = today + timedelta(days=max(0, 7 - today.weekday())) if repeats == "weekdays" and today.weekday() > 4 else today
    return FoundRepeat(repeats, first, m.start(), m.end())


def next_due(repeats: str, start: date, due: date, today: date) -> date:
    """The next occurrence after both the last due date and today, counted from `start` so the 31st stays the 31st."""
    step = 0
    while True:
        step += 1
        day = _add_months(start, step) if repeats == "monthly" else due + timedelta(days=step * {"weekly": 7, "fortnightly": 14}.get(repeats, 1))
        if day > max(due, today) and (repeats != "weekdays" or day.weekday() < 5):
            return day


def read_task(text: str, today: date) -> tuple[str, Optional[date], Optional[str]]:
    """Split 'Water the plants every Monday' into title, first due date and repeat."""
    title, repeat = text.strip(), find_repeat(text, today)
    if repeat:
        title = strip_date(text, repeat)
    found = find_date(title, today)
    if found and found.start > 0 and found.end == len(title.rstrip(" .!")):
        return strip_date(title, found), found.day, repeat.repeats if repeat else None
    return (title, repeat.first, repeat.repeats) if repeat else (title, None, None)


def strip_date(text: str, found: Optional[FoundDate | FoundRepeat | FoundTime]) -> str:
    if found is None:
        return text.strip()
    return re.sub(r"\s{2,}", " ", f"{text[:found.start]} {text[found.end:]}").strip(" ,.;:-")


def describe(day: date, today: date) -> str:
    delta = (day - today).days
    if delta == 0:
        return "today"
    if delta == 1:
        return "tomorrow"
    if delta == -1:
        return "yesterday"
    label = f"{day.strftime('%A')}, {day.day} {day.strftime('%B')}"
    return label if day.year == today.year or 0 < delta < 90 else f"{label} {day.year}"
