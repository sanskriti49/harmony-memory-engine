"""Shared applicability and measurement semantics."""

from __future__ import annotations

import re

from app.memory.privacy import check_persistable
from app.memory.text import content_stems, normalize

_ALWAYS = frozenset({"always", "all replies", "every reply"})
_UNCONDITIONAL = re.compile(
    r"^(?:always(?:\s+(?:useful|relevant|applicable))?|all\s+(?:replies|responses|conversations?|contexts?|topics?|queries?|questions?)"
    r"|every\s+(?:reply|response|conversation|context|time)|any\s+(?:conversation|chat|context|topic|query|question)"
    r"|general\s+(?:conversation|chat|context|queries?)|in\s+general|everything)\.?$",
    re.I,
)
_SEPARATORS = re.compile(r"[._]+")
_UNIT_SLOT = re.compile(r"\b(?:units?|measurements?)\b", re.I)
_UNIT_ASSERTION = re.compile(r"\b(?:prefers?|measures?|weighs?|thinks? in|uses?)\b", re.I)

# Bounded measurement dimensions, shared by retrieval and mutation validation.
_UNITS = {
    "mass": r"grams?|kilograms?|kg|ounces?|pounds?|lbs",
    "temperature": r"celsius|fahrenheit|kelvin",
    "length": r"kilomet(?:re|er)s?|km|miles?|yards?|met(?:re|er)s?",
    "volume": r"lit(?:re|er)s?|millilit(?:re|er)s?|mL|cups?|tablespoons?|teaspoons?|fluid ounces?",
}
_DIMENSION_WORDS = {
    "mass": r"mass|weight|weigh(?:ing|s)?",
    "temperature": r"temperature|how (?:hot|cold)|weather|forecast for (?:tonight|today|tomorrow|the weekend)",
    "length": r"distance|how far|how long in distance|length",
    "volume": r"volume|capacity",
}
_MEASUREMENT = {
    dimension: re.compile(rf"\b(?:{units}|{_DIMENSION_WORDS[dimension]})\b", re.I)
    for dimension, units in _UNITS.items()
}
_EXPLICIT_UNIT = {
    dimension: re.compile(rf"\b(?:in|using|expressed as|converted to)\s+({units})\b", re.I)
    for dimension, units in _UNITS.items()
}


def key_phrase(key: str) -> str:
    return _SEPARATORS.sub(" ", key)


def is_global_scope(raw: object) -> bool:
    return str(raw or "").strip().lower() in _ALWAYS


def is_unconditional_scope(raw: object) -> bool:
    text = re.sub(r"\s+", " ", str(raw or "").strip())
    return bool(text) and (is_global_scope(text) or bool(_UNCONDITIONAL.fullmatch(text)))


def validate_applies_when(
    raw_scope: object,
    *,
    kind: str,
    value: str,
    evidence: str = "",
) -> tuple[str, str]:
    """Validate and normalize an applies_when declaration with privacy checks."""
    text = re.sub(r"\s+", " ", str(raw_scope or "").strip())
    if not text:
        return "", "missing"
    if len(text) > 240:
        return "", "scope_too_long"
    privacy = check_persistable([text])
    if not privacy.allowed:
        return "", privacy.reason
    if kind == "communication_preference":
        if is_unconditional_scope(text) and not is_global_scope(text):
            return "always", "normalized_global"
        return text, "explicit"
    if is_unconditional_scope(text):
        return "", "invalid_unconditional_scope"
    # Strip conversational meta-chatter prefixes that dilute scope embeddings without adding conditionality.
    text = re.sub(
        r"^(?:when\s+)?(?:discussing|talking\s+about|asking\s+about)\s+(?:the\s+)?",
        "",
        text,
        flags=re.I,
    ).strip()
    if not text:
        return "", "degenerate_scope"
    norm_s = normalize(text)
    if not content_stems(text) or norm_s in (normalize(value), normalize(evidence)):
        return "", "degenerate_scope"
    return text, "explicit"


def scope_text(raw: object) -> str:
    return "" if is_global_scope(raw) else str(raw or "").strip()


def scope_embedding_text(key: str, scope: str) -> str:
    return f"{scope}. {key_phrase(key)}"


def measurement_dimensions(key: str, value: str) -> set[str]:
    phrase = key_phrase(key)
    if not (_UNIT_SLOT.search(phrase) or _UNIT_ASSERTION.search(value)):
        return set()
    return query_dimensions(f"{phrase} {value}")


def query_dimensions(query: str) -> set[str]:
    return {dimension for dimension, pattern in _MEASUREMENT.items() if pattern.search(query)}


def explicit_units(query: str) -> dict[str, set[str]]:
    return {dimension: content_stems(" ".join(matches))
            for dimension, pattern in _EXPLICIT_UNIT.items() if (matches := pattern.findall(query))}
