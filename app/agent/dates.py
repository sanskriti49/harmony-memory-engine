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
    label: str
    clock: str  # "17:00"
    day: date
    start: int
    end: int
    hour: Optional[int] = None  # said without am or pm, as in "at 5"
    lead: str = ""
    sure: bool = True  # "3:16" may be a verse


def _usual_hour(hour: int) -> int:
    return hour if 7 <= hour <= 11 else hour % 12 + 12


def find_time(text: str, now: datetime) -> Optional[FoundTime]:
    """'at 6pm', '9:30', 'at noon' or 'in 2 hours', with the day it next comes round. `now` is the person's own time."""
    for m in _TIME.finditer(text):
        if m["half"] or m["count"]:
            n = 30 if m["half"] else int(m["count"]) if m["count"].isdigit() else _WORD_NUMBERS[m["count"].lower()]
            moment = now + timedelta(minutes=n if m["half"] or m["unit"].lower().startswith("m") else n * 60)
            moment += timedelta(seconds=-moment.second % 60)  # up to the next whole minute, so it's never early
            return FoundTime(f"at {moment:%H:%M}", f"{moment:%H:%M}", moment.date(), m.start(), m.end())
        if m["word"]:
            hour, minute = (0 if m["word"].lower() == "midnight" else 12), 0
        elif m["hour"]:
            if not 1 <= int(m["hour"]) <= 12:
                continue
            hour, minute = int(m["hour"]) % 12 + (12 if m["half_day"].lower().startswith("p") else 0), int(m["minute"] or 0)
        elif m["hour24"]:
            hour, minute = int(m["hour24"]), int(m["minute24"])
        else:  # "at 5" means the afternoon and "at 9" the morning, unless that has passed and the evening hasn't
            hour, minute = _usual_hour(int(m["bare"])), 0
            if hour <= now.hour < hour % 12 + 12:
                hour = hour % 12 + 12
        passed = (hour, minute) <= (now.hour, now.minute)
        label = m[0].strip()
        return FoundTime(label if m["lead"] or m["bare"] else f"at {label}", f"{hour:02}:{minute:02}", now.date() + timedelta(days=passed),
                         m.start(), m.end(), int(m["bare"]) if m["bare"] else None, (m["lead"] or "").strip().lower(),
                         bool(m["lead"] or not m["hour24"] or len(m["hour24"]) == 2))
    return None


# A part of the day is read only beside a day or "this", "in the": "tomorrow evening", never "evening dress".
_PARTS = {"morning": "09:00", "afternoon": "15:00", "evening": "19:00", "night": "20:00"}
_PART = re.compile(rf"\b(?:(?P<tonight>tonight)|(?:(?P<this>this|in\s+the)\s+|(?<=today )|(?<=tomorrow )|(?<=day ))(?P<part>{'|'.join(_PARTS)}))\b", re.I)


_REPEAT = re.compile(rf"\b(?:every\s+(?P<other>(?:other|second)\s+)?(?:(?P<weekday>{'|'.join(_WEEKDAYS)})s?|(?P<unit>day|weekday|week|month|morning|afternoon|evening|night))"
                     rf"|(?P<fortnight>every\s+(?:2|two)\s+weeks|every\s+fortnight|fortnightly)|(?P<word>daily|weekly|monthly))\b", re.I)
REPEATS = ("daily", "weekdays", "weekly", "fortnightly", "monthly")
OTHER_REPEAT = re.compile(r"\b(?:every\s+(?:\d+|other|second|third|few|two|three|four|five|six|year|hour|weekend)\b|yearly\b|annually\b|hourly\b)", re.I)


@dataclass(frozen=True)
class FoundRepeat:
    repeats: str
    first: date
    start: int
    end: int
    part: str = ""  # "every evening"


def find_repeat(text: str, today: date) -> Optional[FoundRepeat]:
    """'every Monday', 'every weekday', 'monthly'... with the first day it falls on."""
    m = next((m for m in _REPEAT.finditer(text) if not m["other"] or m["weekday"] or (m["unit"] or "").lower() == "week"), None)
    if m is None:
        return None
    if m["weekday"]:
        first = today + timedelta(days=(_WEEKDAYS.index(m["weekday"].lower()) - today.weekday()) % 7)
        return FoundRepeat("fortnightly" if m["other"] else "weekly", first, m.start(), m.end())
    if m["fortnight"] or m["other"]:
        return FoundRepeat("fortnightly", today, m.start(), m.end())
    unit = (m["unit"] or "").lower()
    if unit in _PARTS:
        return FoundRepeat("daily", today, m.start(), m.end(), unit)
    repeats = {"day": "daily", "weekday": "weekdays", "week": "weekly", "month": "monthly"}.get(unit) or m["word"].lower()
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


def read_when(words: str, now: datetime, first: Optional[date] = None) -> tuple[Optional[date], Optional[str]]:
    """The day and clock time in words that only say when: 'tomorrow evening', 'Friday at 5' or '2027-01-04T17:00'.

    `first` is the first day a repeating task falls on, used when no day is named.
    """
    words = re.sub(r"(?<=\d)T(?=\d)", " ", words)
    words = re.sub(r"(\d\d:\d\d):\d\d(?:\.\d+)?", r"\1", words)
    today, part = now.date(), _PART.search(words)
    found, time = find_date(words, today), find_time(words, now)
    day = found.day if found else first
    word = ("night" if part["tonight"] else part["part"].lower()) if part else ""
    if time:
        clock = time.clock
        if time.hour and word:
            clock = f"{time.hour % 12 + (0 if word == 'morning' else 12):02}:00"
        elif time.hour and (first or (day and day != today)):
            clock = f"{_usual_hour(time.hour):02}:00"
        elif day is None and not word:
            day = time.day
    elif word:
        clock = _PARTS[word]
        if part["tonight"] and now.hour >= 20:
            clock = f"{min(now.hour + 1, 23)}:00"
    else:
        return day, None
    if day is None:
        day = today + timedelta(days=clock <= f"{now:%H:%M}" and (part["this"] or "").lower().startswith("in"))
    return day, clock


def take_time(title: str, now: datetime) -> tuple[str, str]:
    """Move a clock time out of a title. 'by 5pm' also stays in it, as it says more than the time."""
    time = find_time(title, now)
    if time is None or not time.sure:
        return title, ""
    at_end = not title[time.end:].strip(" .!")
    drop = time.lead in ("", "at") and (at_end or time.lead == "at" or title[time.start:time.start + 2].lower() == "in")
    return (strip_date(title, time) or title) if drop else title, time.label


def split_when(text: str, now: datetime) -> tuple[str, str]:
    """Take the words that say when off the end: 'Call Ana tomorrow at 5pm' gives 'Call Ana' and 'tomorrow at 5pm'."""
    rest, words, kept = text.strip(" .!"), "", ""
    while True:
        ends = [m for pattern in (_PATTERN, _TIME, _PART) for m in pattern.finditer(rest) if m.end() == len(rest) and m.start() > 0]
        m = min((m for m in ends if (m.re is _PATTERN and _resolve(m, now.date())) or m.re is _PART
                 or (m.re is _TIME and (time := find_time(m[0], now)) and time.sure)), key=lambda m: m.start(), default=None)
        if m is None:
            return f"{rest} {kept}".strip(), words
        if m.re is _TIME and (m["lead"] or "").strip().lower() not in ("", "at"):
            kept = m[0]
        words, rest = f"{m[0]} {words}".strip(), rest[:m.start()].rstrip(" ,.;:-")


@dataclass(frozen=True)
class TaskWords:
    title: str
    day: Optional[date] = None
    time: Optional[str] = None
    repeats: Optional[str] = None


def read_task(text: str, now: datetime) -> TaskWords:
    """Split 'Water the plants every Monday at 8am' into a title, first day, time and repeat."""
    repeat = find_repeat(text, now.date())
    title, words = split_when(strip_date(text, repeat), now)
    if repeat and repeat.part:
        words = f"{words} in the {repeat.part}"
    day, time = read_when(words, now, repeat.first if repeat else None)
    if time is None:
        shorter, label = take_time(title, now)
        if label:
            title = shorter
            day, time = read_when(f"{words} {label}", now, repeat.first if repeat else None)
    return TaskWords(title, first_day(day, time, repeat.repeats, now) if repeat and day else day, time, repeat.repeats if repeat else None)


def first_day(day: date, time: Optional[str], repeats: str, now: datetime) -> date:
    """'Every day at 8am', said in the afternoon, starts tomorrow."""
    return next_due(repeats, day, day, day) if time and day == now.date() and time <= f"{now:%H:%M}" else day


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
