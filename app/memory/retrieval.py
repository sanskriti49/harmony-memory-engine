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
from app.memory.text import content_stems, normalize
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
_UNIT_RX = {k: re.compile(pat, re.I) for k, pat in _UNIT.items()}
_LANGUAGE = r"python|java|javascript|typescript|rust|golang|kotlin|swift|ruby|scala|c\+\+|c#"
_CODING_SCOPE = {
    "dsa": r"\b(?:dsa|algorithms?|data structures?|competitive programming|leetcode|coding interviews?)\b",
    "ml": r"\b(?:ml|machine learning|data science|neural networks?)\b",
    "web": r"\b(?:web|frontend|front.end|backend|back.end)\b",
}
_CODING_SCOPE_RX = {k: re.compile(pat, re.I) for k, pat in _CODING_SCOPE.items()}
_KEY_SEP_RX = re.compile(r"[._]")
_UNIT_KEY_RX = re.compile(r"\b(?:units?|measurement)\b")
_UNIT_VERB_RX = re.compile(r"\b(?:prefers?|uses?|thinks?\s+in|measures?\b.{0,30}\bin|dislikes?\s+using)\b", re.I)
_BODY_WEIGHT_Q_RX = re.compile(r"\b(?:body|scale|weight loss|weigh myself)\b", re.I)
_LANG_KEY_RX = re.compile(r"\b(?:programming language|main language|coding language)\b")
_LANG_NAME_RX = re.compile(r"(?<!\w)(?:" + _LANGUAGE + r")(?!\w)", re.I)
_PREFERS_VAL_RX = re.compile(r"\bprefers?\b", re.I)
_EXPLICIT_LANG_Q_RX = re.compile(r"\b(?:in|using|with)\s+(" + _LANGUAGE + r")(?!\w)", re.I)
_DIET_RX = re.compile(r"\b(?:vegetarian|vegan|dietary preference|pescatarian)\b")
_RESIDENCE_KEY_RX = re.compile(r"\b(?:residence|home ?city|hometown)\b", re.I)
_RESIDENCE_VAL_RX = re.compile(r"\b(?:lives? in|resides? in|based in)\b", re.I)
_PAST_RESIDENCE_VAL_RX = re.compile(r"\b(?:used to live|formerly|previously|visiting|visited|operates?)\b", re.I)
_BUSINESS_RX = re.compile(r"\b(?:business|shop|store|bakery|cafe|restaurant|company|profession business)\b")
_PAST_BUSINESS_RX = re.compile(r"\b(?:no longer|closed down|used to)\b", re.I)
_WRITING_RX = re.compile(r"\b(?:novel|book|story|manuscript|writing|screenplay)\b")
_READING_REC_Q_RX = re.compile(r"\b(?:recommend\w*|suggest)\b.*\b(?:novels?|books?|stories)\b|\bto read\b", re.I)


@dataclass(frozen=True)
class _QueryContext:
    food_tags: frozenset[str]
    explicit_langs: frozenset[str]
    coding_scopes: frozenset[str]
    reading_rec: bool


def _build_query_context(query: str, tags: set[str]) -> _QueryContext:
    food_tags = frozenset(tags | {"weight", "volume"}) if "food" in tags and not _BODY_WEIGHT_Q_RX.search(query) else frozenset(tags)
    return _QueryContext(
        food_tags=food_tags,
        explicit_langs=frozenset(m.lower() for m in _EXPLICIT_LANG_Q_RX.findall(query)),
        coding_scopes=frozenset(k for k, rx in _CODING_SCOPE_RX.items() if rx.search(query)),
        reading_rec=bool(_READING_REC_Q_RX.search(query)),
    )


def domains(text: str) -> set[str]:
    return {k for k, rx in _DOMAIN_RX.items() if rx.search(text or "")}


def _applicability(
    record: MemoryRecord,
    query: str,
    tags: set[str],
    qctx: Optional[_QueryContext] = None,
) -> tuple[bool, str]:
    """Return whether a recognizable preference/context can apply and its matching intent."""
    qctx = qctx or _build_query_context(query, tags)
    key = _KEY_SEP_RX.sub(" ", record.canonical_key)
    value = record.value
    what = f"{key} {value}".lower()
    # Unqualified legacy slots also appear as facts, so recognize units in their statement.
    unit_preference = _UNIT_KEY_RX.search(key) or (
        _UNIT_VERB_RX.search(value) and any(rx.search(value) for rx in _UNIT_RX.values())
    )
    if unit_preference:
        dimensions = {name for name, rx in _UNIT_RX.items() if rx.search(what)}
        shared = qctx.food_tags & dimensions
        return bool(shared), ",".join(sorted(shared))
    if _LANG_KEY_RX.search(what) or (
        _LANG_NAME_RX.search(what) and (record.category == "preference" or _PREFERS_VAL_RX.search(value))
    ):
        if qctx.explicit_langs:
            mem_langs = {m.lower() for m in _LANG_NAME_RX.findall(what)}
            if not (mem_langs & qctx.explicit_langs):
                return False, ""
        scope = f"{what} {record.metadata.get('applies_when', '')}".lower()
        scopes = [k for k, rx in _CODING_SCOPE_RX.items() if rx.search(scope)]
        matches_scope = any(k in qctx.coding_scopes for k in scopes)
        applies = (not scopes and "coding" in tags) or matches_scope
        return applies, "coding" if applies else ""
    if _DIET_RX.search(what):
        return "food" in tags, "food" if "food" in tags else ""
    if (
        (_RESIDENCE_KEY_RX.search(key) or _RESIDENCE_VAL_RX.search(value))
        and not _PAST_RESIDENCE_VAL_RX.search(value)
    ):
        if "travel_local" in tags:
            return True, "travel_local"
    if _BUSINESS_RX.search(what) and not _PAST_BUSINESS_RX.search(value) and "business" in tags:
        return True, "business"
    if record.category in ("project", "goal", "fact", "other") and _WRITING_RX.search(what):
        if "writing" in tags:
            return True, "writing"
        if qctx.reading_rec:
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
    qv = np.asarray(embedder.embed(queries), dtype=np.float32)
    dim = qv.shape[1]

    # Re-embed once any record whose stored vector is missing or from another model/dim.
    c_vecs: list[Optional[np.ndarray]] = [_vec(r.embedding, dim) for r in records]
    missing_idx = [
        i for i, (r, cv) in enumerate(zip(records, c_vecs))
        if cv is None or r.metadata.get("embedding_model", embedder.name) != embedder.name
    ]
    reembedded = {records[i].memory_id for i in missing_idx}
    if missing_idx:
        fresh = np.asarray(embedder.embed([records[i].value for i in missing_idx]), dtype=np.float32)
        for idx, v in zip(missing_idx, fresh):
            records[idx].embedding = v.tolist()
            c_vecs[idx] = v

    effective_query = queries[-1]
    q_domains = domains(effective_query)
    qctx = _build_query_context(effective_query, q_domains)

    active: list[tuple[MemoryRecord, np.ndarray, Optional[np.ndarray], bool, str]] = []
    for r, cv in zip(records, c_vecs):
        assert cv is not None
        standing_flag = is_standing(r)
        if not standing_flag:
            eligible, intent = _applicability(r, effective_query, q_domains, qctx=qctx)
            if not eligible:
                continue
            av = _vec(r.aux_embedding, dim) if r.memory_id not in reembedded else None
        else:
            intent = ""
            av = None
        active.append((r, cv, av, standing_flag, intent))

    if not active:
        trace["top_rejected"] = []
        trace["prompt_tokens_est"] = 0
        return RetrievalOutcome([], len(records), trace)

    # Batch content and applicability dot products instead of per-record matrix dispatches.
    c_mat = np.stack([item[1] for item in active])
    sem_c_vals = (c_mat @ qv.T).max(axis=1).tolist()

    sem_a_vals = [0.0] * len(active)
    aux_entries = [(pos, item[2]) for pos, item in enumerate(active) if item[2] is not None]
    if aux_entries:
        a_mat = np.stack([av for _, av in aux_entries])
        for (pos, _), score in zip(aux_entries, (a_mat @ qv.T).max(axis=1).tolist()):
            sem_a_vals[pos] = score

    q_stems = [content_stems(q) for q in queries]
    scored: list[Selected] = []
    for pos, (r, _, _, standing_flag, intent) in enumerate(active):
        sem_c = sem_c_vals[pos]
        sem_a = sem_a_vals[pos]
        v_stems = content_stems(r.value)
        lex = max((len(qs & v_stems) / len(qs) if qs else 0.0) for qs in q_stems)
        # Applicability wording is supplied by the model. On its own it is too broad
        # to surface a personal fact unless content independently supports relevance.
        final = max(sem_c, APPLIES_WEIGHT * sem_a if lex >= 0.25 else 0.0) + LEXICAL_WEIGHT * lex
        reasons: list[str] = []
        if standing_flag:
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
    chosen_norms: set[str] = set()
    budget = TOKEN_BUDGET
    for s in standing:
        norm = normalize(s.memory.value)
        if norm in chosen_norms:
            continue  # near-duplicate of something already selected
        cost = max(1, len(s.memory.value) // 4 + 4)
        if cost > budget:
            continue
        budget -= cost
        chosen_norms.add(norm)
        chosen.append(s)

    topical_added = 0
    for s in topical:
        if topical_added >= k:
            break
        norm = normalize(s.memory.value)
        if norm in chosen_norms:
            continue
        cost = max(1, len(s.memory.value) // 4 + 4)
        if cost > budget:
            continue
        budget -= cost
        chosen_norms.add(norm)
        chosen.append(s)
        topical_added += 1

    chosen_ids = {s.memory.memory_id for s in chosen}
    trace["selected"] = [
        {"memory_id": s.memory.memory_id, "revision": s.memory.revision,
         "reasons": s.reasons, "scores": s.scores}
        for s in chosen
    ]
    trace["top_rejected"] = [
        {"memory_id": s.memory.memory_id, "final": s.scores["final"]}
        for s in sorted(scored, key=lambda s: s.score, reverse=True)
        if s.memory.memory_id not in chosen_ids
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
