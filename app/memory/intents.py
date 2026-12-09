"""Deterministic, conservative detection of memory-management commands.

Only imperative forms trigger commands ("forget my address", "can you delete
that"); descriptive uses ("I always forget my keys") do not. Everything else is
ordinary chat. Kept rule-based on purpose: zero latency, zero cost, auditable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Optional

Intent = Literal["inspect", "forget", "forget_all", "decline_store", "thread_no_store", "remember", "chat"]

_LEAD = r"(?:^|[.!?;,]\s*|\b(?:and|also|ok(?:ay)?|so|hey|hi|please|now|just)\s+)"
_ASK = r"(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?|please\s+|(?:i\s+(?:want|need|would like)|i['’]d like)\s+you\s+to\s+)?"
_FORGET_VERB = r"(?:forget|delete|erase|remove|wipe|clear)"

INSPECT = re.compile(
    r"what\s+(?:do|did)\s+you\s+(?:remember|know|recall|have\s+(?:saved|stored))\s+about\s+me"
    r"|what\s+have\s+you\s+(?:remembered|saved|stored|learned)"
    r"|(?:show|list|see|view)\s+(?:me\s+)?(?:all\s+)?(?:my|your|the)\s+(?:saved\s+)?memor(?:y|ies)"
    r"|what(?:'s| is)\s+in\s+your\s+memory",
    re.I,
)
FORGET_ALL = re.compile(
    _LEAD + _ASK + _FORGET_VERB + r"\s+(?:everything|all)\s*(?:(?:you\s+know|you\s+remember|you've\s+saved)?\s*about\s+me|of\s+(?:it|my\s+data))?\s*(?:[.!?]|$)"
    r"|" + _LEAD + _ASK + _FORGET_VERB + r"\s+all\s+(?:of\s+)?(?:my|your)\s+memor(?:y|ies)"
    r"|" + _LEAD + _ASK + r"(?:wipe|clear|reset)\s+(?:your|my)\s+memory",
    re.I,
)
THREAD_NO_STORE = re.compile(
    r"(?:don'?t|do\s+not|never)\s+(?:save|store|remember|keep|record)\s+anything\s+(?:from|in|about)\s+this\s+(?:chat|conversation|thread|session)"
    r"|(?:this|the)\s+(?:chat|conversation)\s+is\s+off\s+the\s+record",
    re.I,
)
DECLINE = re.compile(
    r"(?:don'?t|do\s+not|never)\s+(?:remember|save|store|keep|record)\s+(?:this|that|it)\b"
    r"|(?:i\s+)?don'?t\s+want\s+(?:you\s+to\s+(?:remember|store|save|keep)\s+)?(?:this|that|it)\s+(?:stored|saved|remembered|kept)",
    re.I,
)
FORGET = re.compile(
    _LEAD + _ASK + _FORGET_VERB + r"\s+(?P<target>(?:that|this|it|what|everything|all|about|my|the|i|me|where|how|which|those|these)\b.*)",
    re.I,
)
FORGET_NAMED = re.compile(
    _LEAD + _ASK + r"forget\s+(?!to\b|about (?:it|that)\b)(?P<target>[^.!?;\n]+)", re.I,
)
REMEMBER = re.compile(
    _LEAD + _ASK + r"(?:remember|note|keep\s+in\s+mind|make\s+a\s+note)\b",
    re.I,
)
NEGATED_REMEMBER = re.compile(r"(?:don'?t|do\s+not|never)\s+remember", re.I)


@dataclass
class TurnIntent:
    intent: Intent
    target: str = ""          # forget target phrase ("" / "that" = anaphoric)
    also_thread_no_store: bool = False
    has_other_content: bool = False


def _strip_command(text: str, m: re.Match) -> str:
    rest = (text[: m.start()] + " " + text[m.end():]).strip(" .,!?;")
    return rest


def classify(text: str) -> TurnIntent:
    t = text.strip()
    no_store = bool(THREAD_NO_STORE.search(t))
    if INSPECT.search(t):
        return TurnIntent("inspect", also_thread_no_store=no_store)
    if FORGET_ALL.search(t):
        return TurnIntent("forget_all", also_thread_no_store=no_store)
    if no_store:
        m = THREAD_NO_STORE.search(t)
        return TurnIntent("thread_no_store", has_other_content=len(_strip_command(t, m)) > 15)  # type: ignore[arg-type]
    m = FORGET.search(t) or FORGET_NAMED.search(t)
    if m:
        target = m.group("target").strip()
        # stop at a sentence boundary so trailing chat isn't part of the target
        if re.match(r"it\s*[,.]?\s*(?:let'?s|never\s*mind|doesn'?t matter|no worries)", target, re.I):
            return TurnIntent("chat")  # idiom: "forget it, let's move on"
        target = re.split(r"[.!?;]\s|,\s*(?=i\b|i'm\b|also\b|and\b|but\b)", target + " ", maxsplit=1,
                          flags=re.I)[0].strip(" .,!?")
        return TurnIntent("forget", target=target)
    d = DECLINE.search(t)
    if d:
        return TurnIntent("decline_store", target="that", has_other_content=len(_strip_command(t, d)) > 15)
    if REMEMBER.search(t) and not NEGATED_REMEMBER.search(t):
        return TurnIntent("remember")
    return TurnIntent("chat")


_ANAPHORA = re.compile(r"^(?:that|this|it|what i (?:just )?(?:said|told you)|the last (?:thing|one)|those|these)$", re.I)
_TARGET_PREFIX = re.compile(
    r"^(?:(?:about|everything about|all about|everything|all|what\s+i\s+(?:told|said\s+to)\s+you\s+about|what\s+you\s+know\s+about|that)\s+)+",
    re.I,
)


def parse_target(target: str) -> tuple[str, bool, bool]:
    """Return (phrase, is_anaphoric, is_group)."""
    raw = target.strip(" .,!?")
    group = bool(re.match(r"^(?:everything|all)\b", raw, re.I)) or bool(re.search(r"\beverything\b", raw, re.I))
    if not raw or _ANAPHORA.match(raw):
        return "", True, False
    phrase = _TARGET_PREFIX.sub("", raw).strip()
    if not phrase or _ANAPHORA.match(phrase):
        return "", True, group
    return phrase, False, group


def parse_choice(reply: str, n_options: int) -> Optional[list[int]]:
    """Map a clarification reply to option indexes; [] = cancel; None = not understood."""
    r = reply.strip().lower()
    r = r.strip(" .!?")
    if re.fullmatch(r"(?:none|neither|cancel|never\s*mind|nevermind|nothing|keep (?:them|it|both)|no)(?:,? thanks)?", r):
        return []
    if re.fullmatch(r"(?:(?:forget|delete)\s+)?(?:both|all(?:\s+of\s+them)?|every\s*one|everything)(?:,? please)?", r):
        return list(range(n_options))
    if not re.fullmatch(r"(?:(?:forget|delete)\s+)?(?:the |option )?"
                        r"(?:first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|last|\d)"
                        r"(?:\s*(?:,|and)\s*(?:\d|first|second|third|fourth|fifth|last))*"
                        r"(?: (?:one|option))?(?:,? please)?", r):
        return None
    ords = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3,
            "fifth": 4, "5th": 4, "last": n_options - 1}
    picks = [ords[w] for w in re.findall(r"\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|last)\b", r)]
    picks += [int(d) - 1 for d in re.findall(r"\b([1-9])\b", r)]
    picks = sorted({p for p in picks if 0 <= p < n_options})
    return picks or None
