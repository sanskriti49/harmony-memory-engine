"""Context-aware hybrid retrieval.

Not top-k nearest neighbours: a memory is eligible only if
  (a) it is a standing communication preference (applies to every reply), or
  (b) its content OR its "applies_when" description is semantically close to the
      query (plus a small lexical bonus) above a calibrated threshold.
Recency only breaks ties; it can never make an irrelevant memory eligible.
Only current, unexpired records are considered (expired rows are filtered in SQL).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np

from app.memory.contracts import MemoryRecord
from app.memory.embeddings import Embedder
from app.memory.text import overlap
import re

# Generic query/memory domains (not dataset facts). Embeddings alone miss links such as
# "read a file line by line" <-> "main language is Rust"; a shared domain makes the
# memory eligible, but it still needs a non-trivial score to be selected.
_DOMAINS = {
    "coding": r"\bcode|coding|program|python|java\b|rust\b|golang|javascript|typescript|c\+\+|function|"
              r"script|compile|debug|bug|regex|sql|api\b|array|loop|class\b|library|framework|algorithm|"
              r"\bdsa\b|leetcode|interview|read (a|the) file|parse|git\b|terminal|software|developer",
    "measurement": r"\bkm\b|kilomet|\bmiles?\b|distance|how far|pace|temperature|fahrenheit|celsius|weather|"
                   r"oven|weigh|grams?\b|ounces?|pounds|\bkg\b|recipe|bake|baking|cook|flour|measure|units?\b|run\b|running",
    "food": r"\b(recipe|cook|dinner|lunch|breakfast|meal|food|eat(s|ing)?\b|diet|vegetarian|vegan|ingredient|bake|restaurant|snack)",
    "travel_local": r"trip|travel|itinerary|visit|flight|hotel|day trips?|nearby|near me|where i live|local|city|weather|commute",
    "fitness": r"\brun\b|running|marathon|10k|5k|training|workout|gym|exercise|race|long run|pace",
    "writing": r"novel|chapter|story|character|plot|scene|draft|edit(or|ing)?\b|manuscript|book",
}
_DOMAIN_RX = {k: re.compile(v, re.I) for k, v in _DOMAINS.items()}
DOMAIN_BONUS = 0.25
DOMAIN_MIN_SEMANTIC = 0.05


def domains(text: str) -> set[str]:
    return {k for k, rx in _DOMAIN_RX.items() if rx.search(text or "")}
from app.storage.sqlite_repo import SQLiteMemoryRepository

# Calibrated on evaluation/fixtures/retrieval_cases.json with all-MiniLM-L6-v2
# (see docs/handoff.md); re-tune if the embedding model changes.
RELEVANCE_THRESHOLD = 0.40
APPLIES_WEIGHT = 0.9
LEXICAL_WEIGHT = 0.15
DUPLICATE_COSINE = 0.92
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
    missing = [r for r in records if _vec(r.embedding, dim) is None]
    if missing:
        fresh = embedder.embed([r.value for r in missing])
        for r, v in zip(missing, fresh):
            r.embedding = v.tolist()

    q_domains = set().union(*(domains(q) for q in queries))
    scored: list[Selected] = []
    for r in records:
        c = _vec(r.embedding, dim)
        a = _vec(r.aux_embedding, dim)
        sem_c = float(np.max(qv @ c))
        sem_a = float(np.max(qv @ a)) if a is not None and not is_standing(r) else 0.0
        lex = max(overlap(q, f"{r.value} {r.metadata.get('applies_when', '')}") for q in queries)
        final = max(sem_c, APPLIES_WEIGHT * sem_a) + LEXICAL_WEIGHT * lex
        # memory domain from what it *is* (key + value), not from its free-text applies_when
        shared = q_domains & domains(f"{r.canonical_key.replace('_', ' ').replace('.', ' ')} {r.value}")
        if shared and max(sem_c, sem_a) >= DOMAIN_MIN_SEMANTIC:
            final += DOMAIN_BONUS
        reasons: list[str] = []
        if is_standing(r):
            reasons.append("standing_communication_preference")
        if final >= RELEVANCE_THRESHOLD:
            reasons.append("content_match" if sem_c >= APPLIES_WEIGHT * sem_a else "applicability_match")
            if shared:
                reasons.append("domain:" + ",".join(sorted(shared)))
        scored.append(
            Selected(
                memory=r,
                score=final,
                reasons=reasons,
                scores={"semantic_content": round(sem_c, 3), "semantic_applies": round(sem_a, 3),
                        "lexical": round(lex, 3), "domain_bonus": DOMAIN_BONUS if shared and max(sem_c, sem_a) >= DOMAIN_MIN_SEMANTIC else 0.0,
                        "final": round(final, 3)},
            )
        )

    standing = sorted((s for s in scored if "standing_communication_preference" in s.reasons),
                      key=lambda s: (s.score, s.memory.updated_at), reverse=True)[:MAX_STANDING]
    topical = sorted((s for s in scored if s.reasons and s not in standing),
                     key=lambda s: (s.score, s.memory.updated_at), reverse=True)

    chosen: list[Selected] = []
    budget = TOKEN_BUDGET
    for s in standing + topical:
        if s in topical and sum(1 for x in chosen if x in topical) >= k:
            break
        v = _vec(s.memory.embedding, dim)
        if any(float(v @ _vec(x.memory.embedding, dim)) >= DUPLICATE_COSINE for x in chosen):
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
