"""Rank the current user's memories by content and declared applicability."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np

from app.memory.contracts import MemoryRecord
from app.memory.embeddings import Embedder
from app.memory.scope import (
    explicit_units, is_global_scope, key_phrase, measurement_dimensions,
    query_dimensions, scope_embedding_text, scope_text,
)
from app.memory.text import content_stems, normalize
from app.storage.sqlite_repo import SQLiteMemoryRepository

# Reply-local formatting requests and "use X instead of Y" are common explicit
# overrides. The response prompt also gives the current request precedence.
_REPLY_OVERRIDE = re.compile(
    r"\b(?:for|in) (?:this(?:\s+next)?|the next) (?:reply|answer|response)\b"
    r"[^.!?;\n]{0,60}\b(?:use|write|answer|respond|format|give|summarize)\b"
    r"|\b(?:format|write|answer|respond)\s+(?:it\s+|this\s+)?(?:as|in|with)\b", re.I,
)
_REPLACE = re.compile(r"\b(?:instead(?:\s+of)?|rather than|no)\s+([^.!?;\n]{1,100})", re.I)
_PERSONAL_REFERENCE = re.compile(r"\b(?:my|our|mine|ours|i|we)\b", re.I)
_PROJECT_KINDS = frozenset({"goal", "project"})
_FORMAT = re.compile(r"\b(?:tables?|lists?|paragraphs?|bullets?|prose|headings?|markdown|json|plain text)\b", re.I)
_STYLE_LEN = re.compile(
    r"\b(?:two[- ]sentence|one[- ]sentence|short|brief|concise|crisp|detailed|long|"
    r"bullets?|lists?|tables?|prose|paragraphs?|markdown|headings?|json|plain text|tips?)\b",
    re.I,
)

RELEVANCE_THRESHOLD = 0.40
CONTENT_FLOOR = 0.48
SCOPE_THRESHOLD = 0.45
SCOPE_FLOOR = 0.33
DUAL_THRESHOLD = 0.40
DUAL_SCOPE_FLOOR = 0.23
DUAL_CONTENT_FLOOR = 0.25
SIBLING_MARGIN = 0.02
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
    return rec.category == "communication_preference" and is_global_scope(rec.metadata.get("applies_when"))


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
    trace: dict = {"threshold": RELEVANCE_THRESHOLD, "scope_threshold": SCOPE_THRESHOLD,
                   "considered": len(records), "selected": []}
    if not records:
        return RetrievalOutcome([], 0, trace)

    queries = [query] + ([f"{context_query} {query}"] if context_query else [])
    qv = np.asarray(embedder.embed(queries), dtype=np.float32)
    dim = qv.shape[1]

    # Recompute absent or incompatible vectors in a single batch. Existing auxiliary
    # vectors remain useful, including older rows encoded without the slot phrase.
    c_vecs = [_vec(r.embedding, dim) for r in records]
    scopes = [scope_text(r.metadata.get("applies_when")) for r in records]
    a_vecs = [_vec(r.aux_embedding, dim) if scope else None for r, scope in zip(records, scopes)]
    missing: list[tuple[list, int, str]] = []
    for i, (r, scope) in enumerate(zip(records, scopes)):
        mismatch = r.metadata.get("embedding_model", embedder.name) != embedder.name
        if mismatch or c_vecs[i] is None:
            missing.append((c_vecs, i, r.value))
        if scope and (mismatch or a_vecs[i] is None):
            missing.append((a_vecs, i, scope_embedding_text(r.canonical_key, scope)))
    if missing:
        for (vectors, i, _), vector in zip(missing, embedder.embed([item[2] for item in missing])):
            vectors[i] = vector

    sem_content = (np.stack(c_vecs) @ qv.T).max(axis=1).tolist()
    sem_scope = [0.0] * len(records)
    sem_dual = [0.0] * len(records)
    aux_entries = [(pos, vector) for pos, vector in enumerate(a_vecs) if vector is not None]
    if aux_entries:
        a_matrix = np.stack([vector for _, vector in aux_entries])
        c_matrix = np.stack([c_vecs[pos] for pos, _ in aux_entries])
        d_raw = a_matrix + c_matrix
        d_norms = np.maximum(np.linalg.norm(d_raw, axis=1, keepdims=True), 1e-9)
        d_matrix = d_raw / d_norms
        scope_sims = (a_matrix @ qv.T).max(axis=1).tolist()
        dual_sims = (d_matrix @ qv.T).max(axis=1).tolist()
        for (pos, _), sc_sim, du_sim in zip(aux_entries, scope_sims, dual_sims):
            sem_scope[pos] = sc_sim
            sem_dual[pos] = du_sim

    q_stems = [content_stems(q) for q in queries]
    dimensions = query_dimensions(queries[-1])
    requested_units = explicit_units(query)
    own_task = bool(_PERSONAL_REFERENCE.search(queries[-1]))
    reply_override = bool(_REPLY_OVERRIDE.search(query))
    format_override = reply_override and bool(_FORMAT.search(query))
    replaced = _REPLACE.search(query)
    replaced_stems = content_stems(replaced[1]) if replaced else set()
    scored: list[Selected] = []
    for pos, r in enumerate(records):
        sem_c, sem_a, sem_d = sem_content[pos], sem_scope[pos], sem_dual[pos]
        v_stems = content_stems(r.value)
        k_stems = content_stems(key_phrase(r.canonical_key))
        lex = max((len(qs & v_stems) / len(qs) if qs else 0.0) for qs in q_stems)
        scope = scopes[pos]
        scope_stems = content_stems(scope) | k_stems
        scope_lex = max((len(qs & scope_stems) / len(qs) if qs else 0.0) for qs in q_stems)
        content_score = sem_c + LEXICAL_WEIGHT * lex
        scope_score = sem_a + LEXICAL_WEIGHT * scope_lex
        dual_score = sem_d + LEXICAL_WEIGHT * max(lex, scope_lex)
        memory_dims = measurement_dimensions(r.canonical_key, r.value)
        explicit_conflict = any(not (requested_units[d] & v_stems) for d in memory_dims & requested_units.keys())
        preference = r.category in ("preference", "communication_preference") or bool(memory_dims)
        reasons: list[str] = []
        if explicit_conflict or (preference and v_stems & replaced_stems):
            pass
        elif (reply_override and r.category == "communication_preference"
              and (bool(v_stems & q_stems[0]) or (format_override and bool(_STYLE_LEN.search(r.value))))):
            pass
        elif is_standing(r):
            reasons.append("standing_communication_preference")
        elif memory_dims and dimensions and not memory_dims & dimensions:
            pass
        elif memory_dims and memory_dims & dimensions and (
            not scope or bool(scope_stems & q_stems[-1])
        ):
            reasons.append("measurement_dimension")
        elif scope:
            # Declared scopes are requirements. Content corroboration only assists when
            # applies_when independently clears a safety floor above unrelated topic noise.
            is_project = r.category in _PROJECT_KINDS or r.canonical_key.startswith(("project.", "goal."))
            if scope_score >= SCOPE_THRESHOLD and sem_a >= SCOPE_FLOOR:
                reasons.append("applicability_match")
            elif (
                dual_score >= DUAL_THRESHOLD
                and sem_a >= DUAL_SCOPE_FLOOR
                and sem_c >= DUAL_CONTENT_FLOOR
                and (not is_project or own_task or sem_a >= 0.38)
            ):
                reasons.append("applicability_corroborated")
        elif content_score >= RELEVANCE_THRESHOLD:
            is_project = r.category in _PROJECT_KINDS or r.canonical_key.startswith(("project.", "goal."))
            # Unscoped personal queries ("where I live", "our workshop") legitimately surface
            # relevant non-project memories at a moderate content floor, while non-personal
            # trivia keeps strict CONTENT_FLOOR protection against intrusive personalization.
            unscoped_floor = 0.415 if (own_task and not is_project) else CONTENT_FLOOR
            if sem_c >= unscoped_floor or lex >= 0.25:
                if not is_project or own_task or (q_stems[0] & k_stems & v_stems):
                    # Broad subject similarity alone rarely justifies mentioning the
                    # user's project. Look for ownership or a slot/entity reference.
                    reasons.append("content_match")
        final = max(scope_score, dual_score) if scope else content_score
        scored.append(Selected(
            memory=r, score=final, reasons=reasons,
            scores={"semantic_content": round(sem_c, 3), "semantic_applies": round(sem_a, 3),
                    "semantic_dual": round(sem_d, 3),
                    "lexical": round(lex, 3), "scope_lexical": round(scope_lex, 3), "final": round(final, 3)},
        ))

    standing = sorted((s for s in scored if "standing_communication_preference" in s.reasons),
                      key=lambda s: (s.score, s.memory.updated_at), reverse=True)[:MAX_STANDING]
    raw_topical = [s for s in scored if s.reasons and not is_standing(s.memory)]
    # Only disambiguate conditional preferences within the same dotted family when
    # their values target the same underlying attribute/choice (e.g. metering variants)
    # rather than orthogonal compatible preferences (e.g. flour units vs oven temperature).
    _PREF_FILLER = frozenset({"user", "account", "owner", "prefe", "uses", "wants", "likes", "alway", "defau"})
    topical_dedup: list[Selected] = []
    by_pref_family: dict[str, list[Selected]] = {}
    for s in raw_topical:
        parts = s.memory.canonical_key.split(".")
        if len(parts) >= 3 and s.memory.category == "preference" and scope_text(s.memory.metadata.get("applies_when")):
            by_pref_family.setdefault(f"{parts[0]}.{parts[1]}", []).append(s)
        else:
            topical_dedup.append(s)
    for fam_items in by_pref_family.values():
        if len(fam_items) == 1:
            topical_dedup.extend(fam_items)
            continue
        # Exclude shared p0.p1 family prefix from stems so orthogonal sub-attributes
        # (e.g. conductivity vs acidity) are not inflated into false competition.
        fam_stems = [
            (s, (content_stems(s.memory.value) | content_stems(" ".join(s.memory.canonical_key.split(".")[2:]))) - _PREF_FILLER)
            for s in fam_items
        ]
        # Rank candidates by combined scope+dual strength, keeping any preference that
        # does not collide on a shared attribute with a higher-scoring alternative.
        fam_stems.sort(key=lambda item: (item[0].score, item[0].scores["semantic_content"]), reverse=True)
        selected_fam: list[tuple[Selected, set[str]]] = []
        for cand, c_stems in fam_stems:
            competes = False
            cand_scope = cand.scores["semantic_applies"] + LEXICAL_WEIGHT * cand.scores["scope_lexical"]
            for best, b_stems in selected_fam:
                # Siblings with high non-generic stem overlap and different scopes compete;
                # orthogonal attributes (grams vs Celsius, aisle vs nonstop) co-exist.
                denom = max(1, min(len(c_stems), len(b_stems)))
                shared_ratio = len(c_stems & b_stems) / denom
                cand_dims = measurement_dimensions(cand.memory.canonical_key, cand.memory.value)
                best_dims = measurement_dimensions(best.memory.canonical_key, best.memory.value)
                distinct_dims = bool(cand_dims and best_dims and not (cand_dims & best_dims))
                best_scope = best.scores["semantic_applies"] + LEXICAL_WEIGHT * best.scores["scope_lexical"]
                scope_beats = best_scope - cand_scope >= SIBLING_MARGIN and best.scores["semantic_applies"] > cand.scores["semantic_applies"]
                if not distinct_dims and shared_ratio >= 0.35 and (best.score - cand.score >= SIBLING_MARGIN or scope_beats):
                    competes = True
                    break
            if not competes:
                selected_fam.append((cand, c_stems))
                topical_dedup.append(cand)
    topical = sorted(topical_dedup, key=lambda s: (s.score, s.memory.updated_at), reverse=True)

    chosen: list[Selected] = []
    chosen_norms: set[str] = set()
    budget = TOKEN_BUDGET
    for s in standing:
        norm = normalize(s.memory.value)
        if norm in chosen_norms:
            continue  # near-duplicate of something already selected
        cost = max(1, len(_render_note(s.memory)) // 4 + 4)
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
        cost = max(1, len(_render_note(s.memory)) // 4 + 4)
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
    return "\n".join(f"- {_render_note(item.memory)}" for item in selected)


def _render_note(memory: MemoryRecord) -> str:
    scope = scope_text(memory.metadata.get("applies_when"))
    text = f"{memory.value} (when: {scope})" if scope else memory.value
    return text.replace("\\n", " ").replace("\n", " ").replace("<", "(").replace(">", ")")
