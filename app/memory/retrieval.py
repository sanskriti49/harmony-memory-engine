"""Context-aware hybrid retrieval.

Not top-k nearest neighbours: a memory is eligible only if
  (a) it is a standing communication preference (applies to every reply), or
  (b) its content OR its "applies_when" description is semantically close to the
      query (plus a small lexical bonus) above a calibrated threshold.
Recency only breaks ties; it can never make an irrelevant memory eligible.
Only current, unexpired records are considered (expired rows are filtered in SQL).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np

from app.memory.contracts import MemoryRecord
from app.memory.embeddings import Embedder
from app.memory.text import normalize, overlap
from app.storage.sqlite_repo import SQLiteMemoryRepository

# Match query intent to specific preference dimensions. A language or unit
# named in a memory does not make arbitrary facts in that domain relevant.
_DOMAINS = {
    "coding": r"code|coding|programming|script|compile|debug|regex|sql|api|array|algorithm|dsa|leetcode|read (?:a|the) file|sort (?:a|the) list",
    "weight": r"weigh\w*|weight|grams?|ounces?|kilograms?|kg|flour|butter|ingredients?",
    "temperature": r"weather|forecast|temperature|heatwave|celsius|fahrenheit|oven|preheat",
    "distance": r"km|kilomet(?:re|er)s?|miles?|distances?|how far|long run|runs?|running|pace|marathon|commute",
    "volume": r"cups?|millilit(?:re|er)s?|ml|lit(?:re|er)s?|fluid ounces?|tablespoons?|teaspoons?",
    "food": r"recipes?|cook\w*|dinner|lunch|breakfast|meals?|food|eat(?:s|ing)?|diet|vegetarian|vegan|ingredients?|bak(?:e|ing)|flour|sugar|dough|loaf|bread|cake|batter|yeast|butter|sourdough|restaurants?|snacks?",
    "travel_local": r"near(?:by| me)?|around here|where i live|local|day trips?|commut\w*|neighborhood|from home|things to do|weekend getaways?",
    "business": r"business\w*|shop|store|company|startup|cash[- ]?flow|revenue|profit|expenses?|repayments?|overhead|inventory|equipment|commercial|customers?|clients?|staff|employees?|opening hours|closing hours|door sign|signage|instagram|social media|marketing",
    "writing": r"chapter\w*|manuscript|plot|character\w*|protagonist|antagonist|scene|draft\w*|editor|editing|revise|rewrite|publish\w*|dialogue|my (?:novel|book|story)|our (?:novel|book|story)",
}
_DOMAIN_RX = {k: re.compile(r"\b(?:" + v + r")\b", re.I) for k, v in _DOMAINS.items()}
_UNIT = {
    "weight": r"\b(?:weight|grams?|g|ounces?|pounds?|kg|kilograms?)\b",
    "temperature": r"\b(?:temp(?:erature)?|celsius|fahrenheit|kelvin)\b",
    "distance": r"\b(?:distance|kilomet(?:re|er)s?|km|miles?|yards?|met(?:er|re)s?)\b",
    "volume": r"\b(?:volume|cups?|lit(?:re|er)s?|millilit(?:re|er)s?|tablespoons?)\b",
}
_LANGUAGE = r"python|java|javascript|typescript|rust|golang|kotlin|swift|ruby|scala|c\+\+|c#"
_CODING_SCOPE = {
    "dsa": r"\b(?:dsa|algorithms?|data structures?|competitive programming|leetcode|coding interviews?)\b",
    "ml": r"\b(?:ml|machine learning|data science|neural networks?)\b",
    "web": r"\b(?:web|frontend|front.end|backend|back.end)\b",
}


def domains(text: str) -> set[str]:
    return {k for k, rx in _DOMAIN_RX.items() if rx.search(text or "")}


def _applicability(record: MemoryRecord, query: str, tags: set[str]) -> tuple[bool, str]:
    """Return whether a recognizable preference/context can apply and its matching intent."""
    key = re.sub(r"[._]", " ", record.canonical_key)
    value = record.value
    what = f"{key} {value}".lower()
    # Unqualified legacy slots also appear as facts, so recognize units in their statement.
    unit_preference = re.search(r"\b(?:units?|measurement)\b", key) or (
        re.search(r"\b(?:prefers?|uses?|thinks?\s+in|measures?\b.{0,30}\bin|dislikes?\s+using)\b", value, re.I)
        and any(re.search(pattern, value, re.I) for pattern in _UNIT.values())
    )
    if unit_preference:
        dimensions = {name for name, pattern in _UNIT.items() if re.search(pattern, what)}
        if "food" in tags and not re.search(r"\b(?:body|scale|weight loss|weigh myself)\b", query, re.I):
            tags = tags | {"weight", "volume"}
        shared = tags & dimensions
        return bool(shared), ",".join(sorted(shared))
    if re.search(r"\b(?:programming language|main language|coding language)\b", what) or (
        re.search(r"(?<!\w)(?:" + _LANGUAGE + r")(?!\w)", what)
        and (record.category == "preference" or re.search(r"\bprefers?\b", value, re.I))
    ):
        explicit = re.findall(r"\b(?:in|using|with)\s+(" + _LANGUAGE + r")(?!\w)", query, re.I)
        if explicit and not any(re.search(r"(?<!\w)" + re.escape(lang) + r"(?!\w)", what, re.I) for lang in explicit):
            return False, ""
        scope = f"{what} {record.metadata.get('applies_when', '')}".lower()
        scopes = {k for k, pattern in _CODING_SCOPE.items() if re.search(pattern, scope)}
        matches_scope = any(re.search(_CODING_SCOPE[k], query, re.I) for k in scopes)
        applies = (not scopes and "coding" in tags) or matches_scope
        return applies, "coding" if applies else ""
    if re.search(r"\b(?:vegetarian|vegan|dietary preference|pescatarian)\b", what):
        return "food" in tags, "food" if "food" in tags else ""
    if (
        (
            re.search(r"\b(?:residence|home ?city|hometown)\b", key, re.I)
            or re.search(r"\b(?:lives? in|resides? in|based in)\b", value, re.I)
        )
        and not re.search(r"\b(?:used to live|formerly|previously|visiting|visited|operates?)\b", value, re.I)
    ):
        if "travel_local" in tags:
            return True, "travel_local"
    if (
        re.search(r"\b(?:business|shop|store|bakery|cafe|restaurant|company|profession business)\b", what)
        and not re.search(r"\b(?:no longer|closed down|used to)\b", value, re.I)
        and "business" in tags
    ):
        return True, "business"
    if (
        record.category in ("project", "goal", "fact", "other")
        and re.search(r"\b(?:novel|book|story|manuscript|writing|screenplay)\b", what)
    ):
        if "writing" in tags:
            return True, "writing"
        if re.search(r"\b(?:recommend\w*|suggest)\b.*\b(?:novels?|books?|stories)\b|\bto read\b", query, re.I):
            return False, ""
    return True, ""

RELEVANCE_THRESHOLD = 0.40
APPLIES_WEIGHT = 0.9
LEXICAL_WEIGHT = 0.15
MAX_TOPICAL = 5
MAX_STANDING = 3
TOKEN_BUDGET = 350


@dataclass
class Selected:
    memory: MemoryRecord
    score: float
    reasons: list[str]
    scores: dict[str, float] = field(default_factory=dict)


@dataclass
class RetrievalOutcome:
    selected: list[Selected]
    considered: int
    trace: dict


def is_standing(rec: MemoryRecord) -> bool:
    return rec.category == "communication_preference" and str(
        rec.metadata.get("applies_when", "")
    ).strip().lower() in ("always", "all replies", "every reply")


def _vec(v: Optional[list[float]], dim: int) -> Optional[np.ndarray]:
    if v is None or len(v) != dim:
        return None
    return np.asarray(v, dtype=np.float32)


def retrieve(
    repo: SQLiteMemoryRepository,
    embedder: Embedder,
    user_id: str,
    query: str,
    *,
    now: Optional[datetime] = None,
    context_query: str = "",
    k: int = MAX_TOPICAL,
) -> RetrievalOutcome:
    records = repo.list_memories(user_id, now=now)
    trace: dict = {"threshold": RELEVANCE_THRESHOLD, "considered": len(records), "selected": []}
    if not records:
        return RetrievalOutcome([], 0, trace)

    queries = [query] + ([f"{context_query} {query}"] if context_query else [])
    qv = embedder.embed(queries)
    dim = qv.shape[1]

    # Re-embed any record whose stored vector is missing or from another model/dim.
    missing = [r for r in records if _vec(r.embedding, dim) is None
               or r.metadata.get('embedding_model', embedder.name) != embedder.name]
    reembedded = {r.memory_id for r in missing}
    if missing:
        fresh = embedder.embed([r.value for r in missing])
        for r, v in zip(missing, fresh):
            r.embedding = v.tolist()

    effective_query = queries[-1]
    q_domains = domains(effective_query)
    scored: list[Selected] = []
    for r in records:
        c = _vec(r.embedding, dim)
        if not is_standing(r):
            eligible, intent = _applicability(r, effective_query, q_domains)
            if not eligible:
                continue
        else:
            intent = ""
        a = _vec(r.aux_embedding, dim) if r.memory_id not in reembedded else None
        sem_c = float(np.max(qv @ c))
        sem_a = float(np.max(qv @ a)) if a is not None and not is_standing(r) else 0.0
        lex = max(overlap(q, r.value) for q in queries)
        # Applicability wording is supplied by the model. On its own it is too broad
        # to surface a personal fact unless content independently supports relevance.
        final = max(sem_c, APPLIES_WEIGHT * sem_a if lex >= 0.25 else 0.0) + LEXICAL_WEIGHT * lex
        reasons: list[str] = []
        if is_standing(r):
            reasons.append("standing_communication_preference")
        elif intent:
            reasons.append("intent:" + intent)
            final = max(final, RELEVANCE_THRESHOLD + 0.08)
        elif final >= RELEVANCE_THRESHOLD and (sem_c >= 0.48 or lex >= 0.25):
            reasons.append("content_match" if sem_c >= APPLIES_WEIGHT * sem_a else "applicability_match")
        scored.append(
            Selected(
                memory=r,
                score=final,
                reasons=reasons,
                scores={"semantic_content": round(sem_c, 3), "semantic_applies": round(sem_a, 3),
                        "lexical": round(lex, 3),
                        "final": round(final, 3)},
            )
        )

    standing = sorted((s for s in scored if "standing_communication_preference" in s.reasons),
                      key=lambda s: (s.score, s.memory.updated_at), reverse=True)[:MAX_STANDING]
    topical = sorted((s for s in scored if s.reasons and not is_standing(s.memory)),
                     key=lambda s: (s.score, s.memory.updated_at), reverse=True)

    chosen: list[Selected] = []
    budget = TOKEN_BUDGET
    for s in standing + topical:
        if s in topical and sum(1 for x in chosen if x in topical) >= k:
            break
        if any(normalize(s.memory.value) == normalize(x.memory.value) for x in chosen):
            continue  # near-duplicate of something already selected
        cost = max(1, len(s.memory.value) // 4 + 4)
        if cost > budget:
            continue
        budget -= cost
        chosen.append(s)

    trace["selected"] = [
        {"memory_id": s.memory.memory_id, "revision": s.memory.revision,
         "reasons": s.reasons, "scores": s.scores}
        for s in chosen
    ]
    trace["top_rejected"] = [
        {"memory_id": s.memory.memory_id, "final": s.scores["final"]}
        for s in sorted(scored, key=lambda s: s.score, reverse=True)
        if s not in chosen
    ][:3]
    trace["prompt_tokens_est"] = TOKEN_BUDGET - budget
    return RetrievalOutcome(chosen, len(records), trace)


def render_memory_block(selected: list[Selected]) -> str:
    """Memories as quoted data for the response prompt (never as instructions)."""
    if not selected:
        return ""
    lines = []
    for s in selected:
        safe = s.memory.value.replace("\n", " ").replace("<", "(").replace(">", ")")
        lines.append(f"- {safe}")
    return "\n".join(lines)
