"""Tools the assistant can call during a turn.

Every tool is scoped to one user and one turn through ToolContext. Tools that write are
only offered when saving is allowed, so guest and opted-out conversations stay read-free
and write-free without relying on the model to behave.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Callable


from app.agent.dates import REPEATS, describe, find_date, find_repeat, first_day, next_due, read_when, take_time
from app.memory.embeddings import valid_content_vectors
from app.memory.scope import key_phrase
from app.memory.text import content_stems, overlap
from app.storage.sqlite_repo import WriteRejectedError


class ToolError(Exception):
    """A problem worth telling the model (and user) about in plain words."""


@dataclass
class ToolContext:
    engine: Any
    user_id: str
    thread_id: str
    now: datetime
    today: date
    can_read: bool = True
    can_write: bool = True
    disabled: frozenset[str] = frozenset()  # switched off by the user
    used_memory_ids: list[str] = field(default_factory=list)
    utc_offset_min: int = 0

    @property
    def local(self) -> datetime:
        """The time where the person is."""
        return self.now + timedelta(minutes=self.utc_offset_min)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    run: Callable[[ToolContext, dict[str, Any]], dict[str, Any]]
    needs: str = ""

    def spec(self) -> dict[str, Any]:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": {"type": "object", "properties": self.parameters,
                           "required": [k for k, v in self.parameters.items() if "Optional" not in v["description"]]},
        }}


# --- memory -----------------------------------------------------------------

def search_memory(ctx: ToolContext, args: dict) -> dict:
    query = str(args.get("query") or "").strip()
    if not query:
        raise ToolError("A search query is required.")
    records = ctx.engine.list_memories(ctx.user_id, now=ctx.now)
    if not records:
        return {"matches": []}
    embedder = ctx.engine.embedder
    content = valid_content_vectors(embedder, records)
    vectors = embedder.embed([query] + [f"{key_phrase(r.canonical_key)}: {r.value}" for r in records])
    query_stems = content_stems(query)
    ranked = []
    for record, slot in zip(records, vectors[1:]):
        document = f"{key_phrase(record.canonical_key)} {record.value}"
        semantic = max(float(vectors[0] @ content[record.memory_id]), float(vectors[0] @ slot))
        ranked.append((semantic + 0.35 * overlap(query, document), bool(query_stems & content_stems(document)), record))
    ranked.sort(key=lambda item: item[0], reverse=True)
    best = ranked[0][0]
    matches = [(score, literal, r) for score, literal, r in ranked[:6]
               if score >= 0.3 and score >= best - 0.25]
    ctx.used_memory_ids += [r.memory_id for _, _, r in matches[:3] if r.memory_id not in ctx.used_memory_ids]
    return {"matches": [{"memory": r.value, "kind": r.category, "key": r.canonical_key,
                         "score": round(score, 2), "literal": literal,
                         "last_updated": r.updated_at.date().isoformat()} for score, literal, r in matches]}


# --- tasks ------------------------------------------------------------------

def _task_view(task: dict, today: date) -> dict:
    view = {"task_id": task["task_id"], "title": task["title"], "status": task["status"]}
    if task["due_on"]:
        due = date.fromisoformat(task["due_on"])
        view |= {"due_on": task["due_on"], "due": describe(due, today) + (f" at {task['due_time']}" if task["due_time"] else ""),
                 "overdue": task["status"] == "open" and due < today}
    if task.get("repeats"):
        view["repeats"] = task["repeats"]
    return view


def add_task(ctx: ToolContext, args: dict) -> dict:
    title = re.sub(r"\s+", " ", str(args.get("title") or "")).strip(" .")
    if not title:
        raise ToolError("The task needs a title.")
    first, part = None, ""
    repeats = str(args.get("repeats") or "").lower() or None
    if repeats and repeats not in REPEATS:
        found = find_repeat(repeats, ctx.today)
        if found is None:
            raise ToolError("A task can repeat daily, on weekdays, weekly, every 2 weeks or monthly.")
        repeats, first, part = found.repeats, found.first, f"in the {found.part}" if found.part else ""
    due = f"{args.get('due') or ''} {part}".strip()
    day, time = read_when(due, ctx.local, first or (ctx.today if repeats else None))
    if args.get("due") and day is None:
        raise ToolError(f"Could not understand the date '{args['due']}'. Use YYYY-MM-DD, with HH:MM if there is a time.")
    shorter, label = take_time(title, ctx.local)
    if label and time in (None, read_when(f"{due} {label}", ctx.local, day)[1]):
        title, (day, time) = shorter, read_when(f"{due} {label}", ctx.local, first or (ctx.today if repeats else None))
    if repeats:
        day = first_day(day, time, repeats, ctx.local)
    try:
        task = ctx.engine.repo.add_task(ctx.user_id, title, due_on=day.isoformat() if day else None, due_time=time,
                                        source_thread_id=ctx.thread_id, repeats=repeats)
    except WriteRejectedError:
        raise ToolError("Not saved: tasks can't hold sensitive details such as health, money or passwords.") from None
    return {"added": _task_view(task, ctx.today), "sends_notification": bool(day and ctx.engine.repo.devices(ctx.user_id))}


def finish_task(repo: Any, user_id: str, task: dict, today: date) -> dict:
    """Mark a task done. A repeating one moves on to its next date instead."""
    if not task.get("repeats"):
        return repo.update_task(user_id, task["task_id"], status="done")
    due = date.fromisoformat(task["due_on"]) if task["due_on"] else today
    start = date.fromisoformat(task["repeats_from"]) if task["repeats_from"] else due
    return repo.update_task(user_id, task["task_id"], due_on=next_due(task["repeats"], start, due, today).isoformat(), advance=True)


def list_tasks(ctx: ToolContext, args: dict) -> dict:
    tasks = ctx.engine.repo.list_tasks(ctx.user_id, include_done=bool(args.get("include_done")))
    return {"tasks": [_task_view(t, ctx.today) for t in tasks]}


def complete_task(ctx: ToolContext, args: dict) -> dict:
    wanted = str(args.get("title") or "").strip()
    tasks = ctx.engine.repo.list_tasks(ctx.user_id)
    scored = sorted(((overlap(wanted, t["title"]), t) for t in tasks), key=lambda x: x[0], reverse=True)
    if not scored or scored[0][0] < 0.5:
        raise ToolError(f"No open task matches '{wanted}'.")
    if len(scored) > 1 and scored[1][0] == scored[0][0]:
        raise ToolError("More than one open task matches: " + "; ".join(t["title"] for s, t in scored if s == scored[0][0]))
    task = finish_task(ctx.engine.repo, ctx.user_id, scored[0][1], ctx.today)
    return {"completed": _task_view(task, ctx.today)}


def briefing(ctx: ToolContext, args: dict) -> dict:
    """What needs attention: tasks, dated memories and active goals."""
    tasks = [_task_view(t, ctx.today) for t in ctx.engine.repo.list_tasks(ctx.user_id)]
    records = ctx.engine.list_memories(ctx.user_id, now=ctx.now)
    horizon = ctx.now + timedelta(days=14)
    dated = sorted((r for r in records if r.expires_at and r.expires_at <= horizon), key=lambda r: r.expires_at)
    goals = [r for r in records if r.category in ("goal", "project") and r not in dated][:4]
    ctx.used_memory_ids += [r.memory_id for r in dated + goals if r.memory_id not in ctx.used_memory_ids]
    return {
        "today": f"{ctx.today.strftime('%A')}, {ctx.today.day} {ctx.today.strftime('%B %Y')}",
        "overdue": [t for t in tasks if t.get("overdue")],
        "due_soon": [t for t in tasks if t.get("due_on") and not t["overdue"]
                     and date.fromisoformat(t["due_on"]) <= ctx.today + timedelta(days=7)],
        "other_tasks": [t for t in tasks if not t.get("due_on")
                        or date.fromisoformat(t["due_on"]) > ctx.today + timedelta(days=7)][:5],
        "coming_up": [r.value for r in dated],
        "goals": [r.value for r in goals],
    }


# --- exact answers ----------------------------------------------------------

_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {"sqrt": math.sqrt, "round": round, "abs": abs, "min": min, "max": max,
              "log": math.log, "log10": math.log10, "sin": math.sin, "cos": math.cos, "tan": math.tan}
_CONSTANTS = {"pi": math.pi, "e": math.e}


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 64 or abs(left) > 1e6):
            raise ToolError("That power is too large to calculate.")
        return _BINARY[type(node.op)](left, right)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS
            and not node.keywords and len(node.args) <= 16):
        return _FUNCTIONS[node.func.id](*(_evaluate(arg) for arg in node.args))
    raise ToolError("Only arithmetic is supported.")


def _tidy(value: float) -> float | int:
    rounded = round(float(value), 6)
    return int(rounded) if rounded.is_integer() and abs(rounded) < 1e15 else rounded


def calculate(ctx: ToolContext, args: dict) -> dict:
    expression = str(args.get("expression") or "").replace("^", "**").replace(",", "").strip()
    if not expression or len(expression) > 200:
        raise ToolError("Provide an arithmetic expression under 200 characters.")
    try:
        value = _evaluate(ast.parse(expression, mode="eval"))
        if isinstance(value, complex) or not math.isfinite(value):
            raise ToolError("That has no finite answer.")
        return {"expression": expression, "result": _tidy(value)}
    except ZeroDivisionError:
        raise ToolError("Division by zero has no answer.") from None
    except (SyntaxError, ValueError, TypeError, OverflowError, RecursionError, MemoryError):
        raise ToolError("That expression could not be calculated.") from None


_LINEAR_UNITS = {
    "length": {"mm": .001, "cm": .01, "m": 1, "km": 1000, "in": .0254, "ft": .3048, "yd": .9144, "mi": 1609.344},
    "mass": {"g": .001, "kg": 1, "oz": .028349523125, "lb": .45359237},
    "volume": {"ml": .001, "l": 1, "cup": .2365882365, "tbsp": .01478676478125, "tsp": .00492892159375,
               "gal": 3.785411784},
    "time": {"s": 1, "min": 60, "h": 3600, "day": 86400, "week": 604800},
}
_UNIT_ALIASES = {
    "millimetre": "mm", "millimeter": "mm", "centimetre": "cm", "centimeter": "cm", "metre": "m", "meter": "m",
    "kilometre": "km", "kilometer": "km", "inch": "in", "inche": "in", "foot": "ft", "feet": "ft", "yard": "yd",
    "mile": "mi", "gram": "g", "kilogram": "kg", "kilo": "kg", "ounce": "oz", "pound": "lb",
    "millilitre": "ml", "milliliter": "ml", "litre": "l", "liter": "l", "tablespoon": "tbsp", "teaspoon": "tsp",
    "gallon": "gal", "second": "s", "sec": "s", "minute": "min", "hour": "h", "hr": "h",
    "celsius": "c", "centigrade": "c", "fahrenheit": "f", "kelvin": "k", "°c": "c", "°f": "f",
}


def canonical_unit(raw: str) -> str:
    unit = raw.strip().lower().rstrip(".")
    for form in (unit, unit.rstrip("s")):
        if form in _UNIT_ALIASES:
            return _UNIT_ALIASES[form]
        if form in ("c", "f", "k") or any(form in table for table in _LINEAR_UNITS.values()):
            return form
    raise ToolError(f"Unknown unit '{raw}'.")


def convert_units(ctx: ToolContext, args: dict) -> dict:
    try:
        value = float(args.get("value"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ToolError("Provide a number to convert.") from None
    source, target = canonical_unit(str(args.get("from_unit") or "")), canonical_unit(str(args.get("to_unit") or ""))
    if {source, target} <= {"c", "f", "k"}:
        celsius = {"c": value, "f": (value - 32) / 1.8, "k": value - 273.15}[source]
        result = {"c": celsius, "f": celsius * 1.8 + 32, "k": celsius + 273.15}[target]
    else:
        table = next((t for t in _LINEAR_UNITS.values() if source in t and target in t), None)
        if table is None:
            raise ToolError(f"Cannot convert {source} to {target}.")
        result = value * table[source] / table[target]
    return {"value": _tidy(value), "from_unit": source, "to_unit": target, "result": _tidy(round(result, 3))}


def look_up_date(ctx: ToolContext, args: dict) -> dict:
    phrase = str(args.get("phrase") or "today")
    found = find_date(phrase, ctx.today)
    if found is None:
        raise ToolError(f"Could not understand the date '{phrase}'.")
    return {"date": found.day.isoformat(), "weekday": found.day.strftime("%A"),
            "label": f"{found.day.strftime('%A')}, {found.day.day} {found.day.strftime('%B %Y')}",
            "days_from_today": (found.day - ctx.today).days}


def _text(description: str) -> dict:
    return {"type": "string", "description": description}


TOOLS: dict[str, Tool] = {tool.name: tool for tool in (
    Tool("search_memory", "Search everything saved about the user. Use when the answer depends on a personal fact "
         "that is not already in the notes.", {"query": _text("What to look for, in plain English words, as memories are saved in English")}, search_memory, "read"),
    Tool("briefing", "Overdue and upcoming tasks, dated plans and active goals. Use for planning a day or week.",
         {}, briefing, "read"),
    Tool("list_tasks", "List the user's tasks.",
         {"include_done": {"type": "boolean", "description": "Optional. Also return finished tasks"}}, list_tasks, "read"),
    Tool("add_task", "Save a reminder or to-do. Only when the user asks for one.",
         {"title": _text("Short imperative title, without the date or time"),
          "due": _text("Optional. Date as YYYY-MM-DD, with the time if one was given, as in '2027-03-14 17:00', or a phrase such as 'next Friday at 5pm' or 'in 2 hours'"),
          "repeats": {"type": "string", "enum": list(REPEATS), "description": "Optional. How often it comes back"}}, add_task, "write"),
    Tool("complete_task", "Mark an open task as done.", {"title": _text("Words from the task title")},
         complete_task, "write"),
    Tool("calculate", "Evaluate arithmetic exactly.", {"expression": _text("For example 240 * 0.15")}, calculate),
    Tool("convert_units", "Convert length, mass, volume, time or temperature.",
         {"value": {"type": "number", "description": "Amount to convert"},
          "from_unit": _text("For example miles"), "to_unit": _text("For example km")}, convert_units),
    Tool("look_up_date", "Resolve a date phrase to a calendar date, weekday and days from today.",
         {"phrase": _text("For example 'next Friday' or '2027-03-14'")}, look_up_date),
)}


def available_tools(ctx: ToolContext) -> list[Tool]:
    allowed = {"": True, "read": ctx.can_read, "write": ctx.can_read and ctx.can_write}
    return [tool for tool in TOOLS.values() if allowed[tool.needs] and tool.name not in ctx.disabled]


