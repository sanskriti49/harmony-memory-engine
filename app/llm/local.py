"""Built-in engine: runs Harmony with no API key, no network and no generative model.

It extracts facts with patterns, chooses tools with rules, and answers from tool results and
saved memories. When a request needs open-ended writing it says so instead of inventing text.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import date, datetime
from typing import Any, Optional

from app.agent.dates import OTHER_REPEAT, find_date, find_repeat, read_when, split_when, strip_date, take_time
from app.agent.tools import ToolError, canonical_unit
from app.llm.base import LLMUsage, ToolTurn
from app.llm.local_extract import extract_facts, retracts
from app.memory.languages import EN, say, spoken
from app.memory.privacy import lexicon_categories
from app.memory.text import content_stems, is_trivial_ack

_ALIAS_LINE = re.compile(r"^([EF]\d+):?\s+\[([^\]]+)\]\s+(.+)$")
_NUMBER = r"-?\d[\d,]*(?:\.\d+)?"
_UNIT = (r"(?:kilomet(?:re|er)s?|kms?|miles?|mi|met(?:re|er)s?|centimet(?:re|er)s?|cm|mm|inch(?:es)?|feet|foot|ft|yards?|"
         r"kilograms?|kilos?|kgs?|grams?|pounds?|lbs?|ounces?|oz|lit(?:re|er)s?|ml|millilit(?:re|er)s?|cups?|gallons?|"
         r"tablespoons?|tbsp|teaspoons?|tsp|hours?|minutes?|seconds?|days?|weeks?|"
         r"(?:degrees?\s+)?(?:celsius|fahrenheit|kelvin)|°\s?[CF])")
_CONVERT = re.compile(rf"({_NUMBER})[\s-]*({_UNIT})(?!\w)(?:\s+\w+){{0,2}}?\s+(?:in|to|into|as)\s+({_UNIT})(?!\w)", re.I)
_HOW_MANY = re.compile(rf"\bhow many ({_UNIT}) (?:is|are|in|make)(?: there in)?\s+({_NUMBER})\s*({_UNIT})(?!\w)", re.I)
_MEASURE = re.compile(rf"\bhow (?:far|long|hot|cold|warm|heavy|much) is (?:an?\s+|the\s+)?({_NUMBER})[\s-]*({_UNIT})(?!\w)", re.I)
_ADD_TASK = re.compile(
    r"\b(?:remind me(?: again)? (?:to|about|that)|(?:please\s+)?remember to|(?:don['’]?t|do not) (?:let me )?forget to|"
    r"add (?:a )?(?:task|to-?do|reminder)(?: to|:)?|(?:task|to-?do|reminder)\s*:)\s+(?P<x>.+)", re.I | re.S)
_ADD_TASK_LIST = re.compile(r"\b(?:add|put)\s+(?P<x>.+?)\s+(?:to|on)\s+(?:my|the)\s+(?:to-?do(?: list)?|task list|tasks|list)\b(?P<rest>[^.!?]*)", re.I)
_REMIND_WHEN = re.compile(r"\bremind me (?P<when>.{3,30}?) to (?P<x>.+)", re.I)
_REMINDER = re.compile(r"\bremind me\b(?!\s+(?:what|who|where|when|which|why|how|of)\b)", re.I)
_DONE = re.compile(r"\b(?:mark|tick off|check off|complete)\s+(?:the\s+)?(?:task\s+)?(?P<x>.+?)(?:\s+(?:as\s+)?(?:done|complete[d]?|finished))?\s*[.!]*$", re.I)
_LIST_TASKS = re.compile(r"\b(?:my|open|the) (?:tasks?|to-?dos?|to-?do list|reminders?|list)\b|\bwhat do i (?:need|have) to do\b", re.I)
_BRIEFING = re.compile(r"\b(?:brief me|briefing|plan my (?:day|week)|my (?:day|week)\b|catch me up|what['’]?s (?:coming up|next|on today)|"
                       r"what should i (?:focus on|do (?:today|next|first)))", re.I)
_DATE_QUESTION = re.compile(r"\b(?:how (?:many days|long) (?:until|till|to|before)|what (?:day|date) (?:is|will)|when is|"
                            r"what['’]?s (?:the|today['’]?s) (?:date|day))\b", re.I)
_OPEN_ENDED = re.compile(r"\b(?:should|could|would|can|how to|how do i (?!like|prefer|take)|help|ideas?|suggest\w*|recommend\w*)\b", re.I)
_PERSONAL = re.compile(r"\b(?:my|me|i|i['’]m|mine|our|we)\b", re.I)
_GREETING = re.compile(r"^\s*(?:hi|hello|hey|yo|good (?:morning|afternoon|evening)|namaste)\b[\s!,.]*(?:harmony|there)?[\s!.]*$", re.I)
_ABOUT_APP = re.compile(r"\b(?:who are you|what (?:can|do) you do|help me get started|how do(?:es)? (?:you|this) work)\b", re.I)
_REQUEST = re.compile(r"\?|^(?:(?:please|can you|could you|hey|ok(?:ay)?)[,\s]+)*(?:write|suggest|recommend|give|tell|explain|help|find|show|list|"
                      r"draft|create|make|compare|summari[sz]e|translate|plan|describe|design|teach|generate|choose|pick)\b", re.I)
_PRIVATE_NAMES = {"health": "health", "financial": "money", "religion": "religious", "children": "children's", "credentials": "password"}
_REFERENTS = {"where do i live": "residence city lives", "where am i from": "hometown originally", "my name": "identity name",
              "do for work": "work role works", "do for a living": "work role works", "my job": "work role employer",
              "where do i work": "work employer", "training for": "goal preparing for", "working towards": "goal",
              "working toward": "goal", "saving for": "goal saving"}
_VERBS = frozenset("""lives works prefers likes dislikes loves hates enjoys avoids follows speaks studies uses wants needs owns
drives plays runs walks cycles swims reads writes teaches manages leads waters cooks bakes drinks eats collects builds makes
practises practices trains volunteers commutes travels visits watches listens wakes sleeps starts finishes keeps takes goes
sings dances paints plans hopes aims learns codes designs develops leaves gets calls meets supports knows thinks""".split())
_PLAIN_VERBS = {"goes": "go", "is": "are", "has": "have", "does": "do", "was": "were"}


def second_person(value: str) -> str:
    """'Lives in Pune' / 'The user lives in Pune' -> 'You live in Pune'."""
    text = re.sub(r"^the user(?:['’]s)?\s+", "", value.strip(), flags=re.I).rstrip(".")
    text = re.sub(r"\btheir\b", "your", text)
    if not text:
        return value
    first, _, rest = text.partition(" ")
    low = first.lower()
    if low in ("name", "birthday", "favourite", "favorite"):
        return f"Your {low}{' ' + rest if rest else ''}"
    if low in _PLAIN_VERBS:
        return f"You {_PLAIN_VERBS[low]} {rest}"
    if low in _VERBS and rest:
        if low.endswith("ies") and len(low) > 4:
            verb = low[:-3] + "y"
        elif re.search(r"(?:sh|ch)es$", low):
            verb = low[:-2]
        else:
            verb = low[:-1]
        return f"You {verb} {rest}"
    return text[0].upper() + text[1:]


def _lower_first(text: str) -> str:
    return text[:1].lower() + text[1:]


def _sentence_list(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


class LocalBrain:
    name = "local"
    model = "built-in"
    generative = False

    def __init__(self, demo: bool = False) -> None:
        self.usage = LLMUsage()
        self.demo = demo
        self.next_step = ("Try \"Plan my day\", \"What do you remember about me?\" or \"Remind me to call Ana tomorrow\"." if demo
                          else "Connect a language model in Settings and I'll answer this using what I know about you.")

    def complete(self, messages: list[dict[str, Any]], *, purpose: str, json_mode: bool = False,
                 max_tokens: int = 800, temperature: float = 0.0, model: str | None = None) -> str:
        self.usage.record(purpose, 0, 0, 0.0)
        prompt = messages[-1]["content"]
        if purpose == "extraction":
            return json.dumps({"memories": self._extract(prompt)})
        if purpose == "reconcile":
            new = next((line[5:].strip() for line in prompt.splitlines() if line.startswith("NEW: ")), "")
            return json.dumps({"decision": "update", "merged_value": new, "qualifier": ""})
        if purpose == "forget_resolve":
            return json.dumps(self._resolve_forget(prompt))
        return self._reply(messages, [])

    # --- memory writing -----------------------------------------------------

    @staticmethod
    def _aliases(prompt: str) -> list[tuple[str, str, str]]:
        found = []
        for line in prompt.splitlines():
            m = _ALIAS_LINE.match(line.strip())
            if m:
                value = m[3]
                try:
                    value = json.loads(value)
                except ValueError:
                    pass
                found.append((m[1], m[2], str(value)))
        return found

    def _extract(self, prompt: str) -> list[dict[str, Any]]:
        head, _, raw = prompt.partition("NEW USER MESSAGE(S):\n")
        try:
            texts = [str(t) for t in json.loads(raw)]
        except ValueError:
            return []
        m = re.search(r"^TODAY: (\S+)", head, re.M)
        today = date.fromisoformat(m[1]) if m else date.today()
        return extract_facts("\n".join(texts), self._aliases(head), today)

    def _resolve_forget(self, prompt: str) -> dict[str, Any]:
        """Name one memory only when the request matches it better than every other candidate."""
        request = re.search(r"^REQUEST: (.*)$", prompt, re.M)
        wanted = content_stems(re.sub(r"\b(?:forget|delete|erase|remove|please|about|that|memory)\b", " ",
                                      request[1] if request else "", flags=re.I))
        scored = sorted(((len(wanted & content_stems(f"{re.sub(r'[._]', ' ', key)} {value}")), alias)
                         for alias, key, value in self._aliases(prompt)), reverse=True)
        if wanted and scored and scored[0][0] and (len(scored) == 1 or scored[0][0] > scored[1][0]):
            return {"scope": "specific", "targets": [scored[0][1]]}
        return {"scope": "ambiguous", "targets": []}

    # --- tool choice --------------------------------------------------------

    def tool_turn(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]], purpose: str,
                  max_tokens: int = 900, temperature: float = 0.3, model: str | None = None) -> ToolTurn:
        self.usage.record(purpose, 0, 0, 0.0)
        results = []
        for message in reversed(messages):
            if message["role"] != "tool":
                break
            results.insert(0, (message["name"], json.loads(message["content"])))
        if results:
            return ToolTurn(self._reply(messages, results))
        offered = {tool["function"]["name"] for tool in tools}
        choice = self._choose(messages[-1]["content"], messages[0]["content"])
        if choice and choice[0] in offered:
            return ToolTurn(tool_calls=[{"id": f"call_{uuid.uuid4().hex[:8]}", "type": "function", "function": {
                "name": choice[0], "arguments": json.dumps(choice[1])}}])
        if choice and re.search(rf"abilities off in Settings: [^.]*\b{choice[0]}\b", messages[0]["content"]):
            return ToolTurn("You've turned that ability off. You can switch it back on in Settings, under Abilities.")
        if choice:
            return ToolTurn("Saving is off in this conversation, so I can't change your tasks here." if "search_memory" in offered
                            else "This conversation is private, so I can't use your saved memories or tasks here.")
        return ToolTurn(self._reply(messages, []))

    def _choose(self, text: str, system: str) -> Optional[tuple[str, dict[str, Any]]]:
        text = text.strip()
        m = _CONVERT.search(text)
        if m:
            return "convert_units", {"value": float(m[1].replace(",", "")), "from_unit": self._unit(m[2]), "to_unit": self._unit(m[3])}
        m = _HOW_MANY.search(text)
        if m:
            return "convert_units", {"value": float(m[2].replace(",", "")), "from_unit": self._unit(m[3]), "to_unit": self._unit(m[1])}
        m = _MEASURE.search(text)
        if m:
            target = self._preferred_unit(m[2], system)
            if target:
                return "convert_units", {"value": float(m[1].replace(",", "")), "from_unit": self._unit(m[2]), "to_unit": target}
        task = self._task(text)
        if task:
            return "add_task", task
        m = _DONE.search(text)
        if m and not text.endswith("?"):
            return "complete_task", {"title": m["x"]}
        if _BRIEFING.search(text):
            return "briefing", {}
        if _LIST_TASKS.search(text):
            return "list_tasks", {}
        expression = self._arithmetic(text)
        if expression:
            return "calculate", {"expression": expression}
        if _DATE_QUESTION.search(text):
            today = self._today(system)
            if find_date(text, today):
                return "look_up_date", {"phrase": text[-160:]}
            if re.search(r"\b(?:the|today['’]?s) (?:date|day)\b|what day is it", text, re.I):
                return "look_up_date", {"phrase": "today"}
        if text.endswith("?") and _PERSONAL.search(text) and not _OPEN_ENDED.search(text):
            low = text.lower()
            hint = next((words for phrase, words in _REFERENTS.items() if phrase in low), "")
            return "search_memory", {"query": f"{text} {hint}".strip()}
        return None

    @staticmethod
    def _today(system: str) -> date:
        m = re.search(r"Today is \w+, (\d{4}-\d{2}-\d{2})", system)
        return date.fromisoformat(m[1]) if m else date.today()

    @staticmethod
    def _unit(raw: str) -> str:
        return re.sub(r"degrees?\s+|°\s?", "", raw, flags=re.I).strip()

    def _preferred_unit(self, raw: str, system: str) -> Optional[str]:
        notes = " ".join(self._notes(system)).lower()
        try:
            source = canonical_unit(self._unit(raw))
        except ToolError:
            return None
        for options in (("km", "kilomet"), ("mi", "miles")), (("c", "celsius"), ("f", "fahrenheit")), (("kg", "kilogram"), ("lb", "pounds")):
            if source in [unit for unit, _ in options]:
                return next((unit for unit, word in options if unit != source and word in notes), None)
        return None

    @staticmethod
    def _task(text: str) -> Optional[dict[str, Any]]:
        when = ""
        repeat = find_repeat(text, date.today())
        if repeat:
            text = strip_date(text, repeat)
        m = _REMIND_WHEN.search(text)
        if m and read_when(m["when"], datetime.now()) != (None, None):
            when, body = m["when"], m["x"]
        elif m := _ADD_TASK.search(text):
            body = m["x"]
        elif m := _ADD_TASK_LIST.search(text):
            body, when = m["x"], m["rest"]
        else:
            return None
        body = re.split(r"(?<=[.!?])\s+|\n", body.strip())[0].strip(" .!?\"'")
        body = re.sub(r"\s+(?:please|thanks)$", "", body, flags=re.I)
        body, said = split_when(body, datetime.now())
        when = f"{when} {said}".strip()
        if (found := find_date(body, date.today())) and not find_date(when, date.today()):
            when, body = f"{body[found.start:found.end]} {when}".strip(), strip_date(body, found) or body
        shorter, label = take_time(body, datetime.now())
        if label and read_when(when, datetime.now())[1] is None:
            when, body = f"{when} {label}".strip(), shorter
        if not body:
            return None
        task = {"title": body[:1].upper() + body[1:]}
        if read_when(when, datetime.now()) != (None, None):
            task["due"] = when
        if repeat:
            part = f" in the {repeat.part}" if repeat.part else ""
            first = "" if find_date(when, date.today()) else f"{repeat.first.isoformat()} "
            task |= {"due": f"{first}{task.get('due', '')}{part}".strip(), "repeats": repeat.repeats}
        return task

    @staticmethod
    def _arithmetic(text: str) -> Optional[str]:
        low = text.lower().replace("×", "*").replace("÷", "/").replace("−", "-")
        low = re.sub(r"(?<=\d),(?=\d{3}\b)", "", low)
        low = re.sub(rf"\bsplit\s+[$€£₹]?({_NUMBER})\s+(?:between|by|among|into)\s+(\d+)", r"\1 / \2", low)
        low = re.sub(rf"({_NUMBER})\s*(?:%|percent)\s+(?:of|tip on)\s+[$€£₹]?({_NUMBER})", r"\2 * \1 / 100", low)
        low = re.sub(r"\bsquare root of\s+(\d+(?:\.\d+)?)", r"sqrt(\1)", low)
        for word, symbol in (("divided by", "/"), ("multiplied by", "*"), ("times", "*"), ("plus", "+"), ("minus", "-")):
            low = re.sub(rf"\b{word}\b", symbol, low)
        low = re.sub(r"(?<=\d)\s*x\s*(?=\d)", " * ", low)
        m = re.search(r"(?:sqrt\([\d.]+\)|[\d(][\d\s.+*/^()-]*[\d)])", low)
        if not m or re.fullmatch(r"\d{4}-\d{2}-\d{2}", m[0].strip()):
            return None
        expression = m[0].strip()
        return expression if re.search(r"sqrt|\d\s*[-+*/^]\s*[\d(]|\)\s*[-+*/^]", expression) else None

    # --- replying -----------------------------------------------------------

    @staticmethod
    def _notes(system: str) -> list[str]:
        if "<notes>" not in system:
            return []
        block = system.split("<notes>", 1)[1].split("</notes>", 1)[0]
        return [line.lstrip("- ").strip() for line in block.splitlines() if line.strip()]

    def _reply(self, messages: list[dict[str, Any]], results: list[tuple[str, dict]]) -> str:
        system = messages[0]["content"]
        text = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        if results:
            return "\n\n".join(self._describe(name, data, text) for name, data in results)
        update = re.search(r"^MEMORY UPDATE: (.*)$", system, re.M)
        lang = spoken(text)
        not_understood = "" if lang == EN else say(lang, "busy" if self.demo else "english_only")
        if update and not_understood and "nothing was deleted" in update[1]:
            return say(lang, "unmatched")
        if update and "nothing was deleted" in update[1]:
            update = None
        if update and not_understood and update[1].startswith("0 item") and "sensitive" not in update[1]:
            return not_understood
        if update:
            return self._describe_update(update[1])
        if "Memory is off for this conversation" in system:
            return "Memory is off for this conversation, so nothing here will be saved."
        if _GREETING.match(text):
            name = re.match(r"You are ([^,]+),", system)
            hello = f"Hi! I'm {name[1]}." if name and name[1] != "Harmony" else "Hi!"
            return f"{hello} Tell me something about yourself, ask what I remember, or say \"plan my day\"."
        if is_trivial_ack(text):
            return "Anytime."
        if _ABOUT_APP.search(text):
            return ("I remember what matters to you and use it later. Right now I can:\n"
                    "- learn facts, preferences, goals and dates as you chat\n"
                    "- answer questions about anything you've told me\n"
                    "- keep tasks, do maths, convert units and work out dates\n"
                    "- forget anything when you say \"forget that\"")
        if _REMINDER.search(text) and not _REQUEST.search(text):
            return ("I couldn't work out that reminder, so nothing was saved. Say what to do and when, "
                    "such as \"Remind me to call Ana tomorrow\".")
        private = lexicon_categories(text)
        if private and lang != EN:
            return say(lang, "sensitive")
        if private and not _REQUEST.search(text):
            return (f"Thanks for telling me. I never save {_PRIVATE_NAMES[private[0]]} details, "
                    "so that stays in this conversation only.")
        if retracts(text):
            return "Understood. I'll stop going by that."
        facts = extract_facts(text, [], self._today(system))
        if facts and "LEARNING: you save something only" in system:
            return "Noted for this chat. Say \"remember that\" followed by the detail if you'd like me to keep it."
        if facts:
            return self._acknowledge(facts)
        if not_understood:
            return not_understood
        if not _REQUEST.search(text):
            return "Okay. If there's something in that you'd like me to keep, say \"remember that\" followed by the detail."
        notes = [re.sub(r"\s*\(when: [^)]*\)$", "", n) for n in self._notes(system)]
        notes = [n for n in notes if not re.match(r"(?:the user )?prefers .*(?:answers?|repl|respon|language)", n, re.I)]
        limit = ("I'm running on the built-in engine, which can't write open-ended answers. "
                 + self.next_step)
        if notes:
            return f"{limit}\n\nFrom your memory, I'd take into account:\n{_sentence_list([second_person(n) for n in notes])}"
        return limit

    @staticmethod
    def _acknowledge(facts: list[dict[str, Any]]) -> str:
        if len(facts) > 1:
            return "Thanks, that helps me get to know you."
        return f"Got it: {_lower_first(second_person(facts[0]['value']))}."

    @staticmethod
    def _describe_update(note: str) -> str:
        saved = re.match(r"(\d+) item", note)
        parts = []
        if saved and int(saved[1]):
            parts.append("Saved. I'll use that from now on.")
        if "sensitive" in note:
            kinds = re.search(r"excludes sensitive (.*?) information", note)
            parts.append(f"I didn't save that, because long-term memory leaves out {kinds[1] if kinds else 'sensitive'} details. "
                         "I can still use it in this conversation.")
        if "instruction asking you" in note:
            parts.append("I won't save an instruction like that. I'll still point out problems when I see them.")
        if "technical error" in note:
            parts.append("Something went wrong and nothing was saved. Please try again.")
        if "asked you not to remember" in note:
            parts.append("Okay, I won't keep that.")
        return " ".join(parts) or "There was nothing new to save there."

    def _describe(self, name: str, data: dict, question: str) -> str:
        if "error" in data:
            return data["error"]
        if name == "calculate":
            return f"{data['expression'].replace('**', '^')} = **{data['result']:,}**"
        if name == "convert_units":
            units = {"c": "°C", "f": "°F", "k": "K", "mi": "miles", "h": "hours", "s": "seconds", "min": "minutes",
                     "day": "days", "week": "weeks", "lb": "lb"}
            return (f"{data['value']:,} {units.get(data['from_unit'], data['from_unit'])} is "
                    f"**{round(data['result'], 2):,} {units.get(data['to_unit'], data['to_unit'])}**.")
        if name == "look_up_date":
            days = data["days_from_today"]
            away = "today" if days == 0 else f"{abs(days)} day{'s' if abs(days) != 1 else ''} {'away' if days > 0 else 'ago'}"
            return f"{data['label']}." if days == 0 else f"{data['label']} is **{away}**."
        if name == "add_task":
            task = data["added"]
            return f"Added to your tasks: **{task['title']}**" + (f", due {task['due']}" if task.get("due") else "") + self._repeating(task) + "." + (
                "" if task.get("repeats") or not OTHER_REPEAT.search(task["title"])
                else " It won't come back by itself: I can repeat things daily, on weekdays, weekly, every 2 weeks or monthly.")
        if name == "complete_task":
            task = data["completed"]
            if task["status"] == "open":
                return f"Done: **{task['title']}**. The next one is due {task['due']}."
            return f"Done: **{task['title']}** is ticked off."
        if name == "list_tasks":
            tasks = data["tasks"]
            return f"You have {len(tasks)} open task{'s' if len(tasks) != 1 else ''}:\n{self._tasks(tasks)}" if tasks else "Your task list is clear."
        if name == "briefing":
            return self._describe_briefing(data)
        if name == "search_memory":
            return self._answer_from_memory(data["matches"], question)
        return json.dumps(data)

    @staticmethod
    def _repeating(task: dict) -> str:
        return {"daily": ", then every day", "weekdays": ", then every weekday", "weekly": ", then every week",
                "fortnightly": ", then every 2 weeks",
                "monthly": ", then every month"}.get(task.get("repeats", ""), "")

    @staticmethod
    def _tasks(tasks: list[dict]) -> str:
        return _sentence_list([t["title"] + (f" ({'overdue, ' if t.get('overdue') else 'due '}{t['due']})" if t.get("due") else "") for t in tasks])

    def _describe_briefing(self, data: dict) -> str:
        sections = [f"**{data['today']}**"]
        for key, title in (("overdue", "Overdue"), ("due_soon", "Due this week"), ("other_tasks", "Also on your list")):
            if data[key]:
                sections.append(f"{title}:\n{self._tasks(data[key])}")
        if data["coming_up"]:
            sections.append("Coming up:\n" + _sentence_list(data["coming_up"]))
        if data["goals"]:
            sections.append("Keep moving on:\n" + _sentence_list([second_person(g) for g in data["goals"]]))
        if len(sections) == 1:
            sections.append("Nothing is scheduled. Tell me about a goal or say \"remind me to…\" and I'll track it.")
        return "\n\n".join(sections)

    @staticmethod
    def _answer_from_memory(matches: list[dict], question: str) -> str:
        if not matches:
            return "I don't know that yet. Tell me and I'll remember it."
        best = matches[0]
        subject = content_stems(re.sub(r"\b(?:what|where|who|when|which|name|live|lives|called|favou?rite)\b", " ", question, flags=re.I))
        about = subject & content_stems(f"{re.sub(r'[._]', ' ', best['key'])} {best['memory']}")
        if subject and not about and best["score"] < 0.6:
            return ("I don't have that saved. The closest thing I know is that "
                    f"{_lower_first(second_person(best['memory']))}.")
        plural = re.search(r"\b(?:do i (?:like|love|enjoy|hate|dislike|prefer|use)|my (?:goals|projects|preferences|hobbies|friends|pets|plans))\b", question, re.I)
        same = [m for m in matches if m["key"].split(".")[:2] == best["key"].split(".")[:2]]
        if plural and len(same) > 1:
            return "From what you've told me:\n" + _sentence_list([second_person(m["memory"]) for m in same[:5]])
        return second_person(best["memory"]) + "."
