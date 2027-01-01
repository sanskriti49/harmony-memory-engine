"""How one person has set Harmony up: its voice, abilities, learning rules, look and layout."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from app.memory.privacy import check_persistable
from app.storage.sqlite_repo import WriteRejectedError

View = Literal["chat", "memory", "tasks", "tune"]
Kind = Literal["fact", "preference", "communication_preference", "project", "goal", "event", "relationship", "other"]
ToolName = Literal["search_memory", "briefing", "list_tasks", "add_task", "complete_task", "calculate", "convert_units", "look_up_date"]
VIEWS: tuple[str, ...] = View.__args__  # type: ignore[attr-defined]
KINDS: tuple[str, ...] = Kind.__args__  # type: ignore[attr-defined]

_TONES = {
    "warm": "Sound warm and encouraging.",
    "direct": "Be direct and plain-spoken. Skip pleasantries.",
    "playful": "Be light and playful, without getting in the way of the answer.",
    "formal": "Use a formal, professional register.",
}
_LENGTHS = {
    "short": "Keep replies to a few sentences unless asked for more.",
    "detailed": "Give thorough replies with reasoning and examples.",
}


class Shortcut(BaseModel):
    """A saved prompt. Words in {braces} are blanks to fill in before sending."""

    label: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)]
    prompt: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class Preferences(BaseModel):
    model_config = ConfigDict(extra="forbid")

    assistant_name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=24, pattern=r"^[^\r\n<>]+$")] = "Harmony"
    tone: Literal["balanced", "warm", "direct", "playful", "formal"] = "balanced"
    length: Literal["short", "balanced", "detailed"] = "balanced"
    instructions: Annotated[str, StringConstraints(strip_whitespace=True, max_length=1000)] = ""

    learning: Literal["auto", "ask", "explicit"] = "auto"
    learn_kinds: list[Kind] = Field(default_factory=lambda: list(KINDS))
    disabled_tools: list[ToolName] = []
    day_reminder: Annotated[str, StringConstraints(pattern=r"^(?:(?:[01]\d|2[0-3]):[0-5]\d)?$")] = "09:00"  # for tasks without a time. Blank for none.
    save_chats: bool = False  # keep chat text in the database, so it outlasts a restart

    accent: Literal["ink", "blue", "violet", "green", "rose", "orange"] = "ink"
    text_size: Literal["small", "medium", "large"] = "medium"
    density: Literal["comfortable", "compact"] = "comfortable"

    start_view: View = "chat"
    nav_order: list[View] = Field(default_factory=lambda: list(VIEWS))
    nav_hidden: list[View] = []
    show_up_next: bool = True
    show_chats: bool = True
    shortcuts: list[Shortcut] = Field(default=[], max_length=24)

    @field_validator("nav_order")
    @classmethod
    def every_view_once(cls, order: list[str]) -> list[str]:
        """Drop repeats and append anything missing, so a page can be hidden but never lost."""
        return list(dict.fromkeys([*order, *VIEWS]))

    def voice(self, *, private: bool = False) -> str:
        """Prompt lines for the chosen style. Private chats leave out the free-text instructions."""
        lines = [line for line in (_TONES.get(self.tone), _LENGTHS.get(self.length)) if line]
        text = "\n".join(f"- {line}" for line in lines)
        if self.instructions and not private:
            text += f"\nThe user's standing instructions for how you reply:\n{self.instructions}"
        return text.strip()


def load_preferences(repo: Any, user_id: str) -> Preferences:
    """Saved settings over the defaults. A value this version does not understand falls back to its default."""
    saved = repo.get_preferences(user_id)
    known: dict[str, Any] = {}
    for name, value in saved.items():
        try:
            Preferences(**{name: value})
            known[name] = value
        except ValueError:
            continue
    return Preferences(**known)


def save_preferences(repo: Any, user_id: str, changes: dict[str, Any]) -> Preferences:
    updated = Preferences(**{**load_preferences(repo, user_id).model_dump(), **changes})
    written = [updated.assistant_name, updated.instructions, *(f"{s.label}: {s.prompt}" for s in updated.shortcuts)]
    for text in filter(None, written):
        decision = check_persistable([text])
        if not decision.allowed:
            raise WriteRejectedError(decision.reason)
    repo.save_preferences(user_id, updated.model_dump(exclude_defaults=True))
    return updated
