"""Conversational deletion target resolution for user-scoped memories."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

from app.llm.base import LLMError, LLMProvider, structured_call
from app.memory.contracts import MemoryRecord
from app.memory import languages
from app.memory.embeddings import valid_content_vectors
from app.memory.text import normalize, overlap

CANDIDATE_MIN = 0.42
CANDIDATE_MIN_LLM = 0.25
CLEAR_WIN = 0.55
CLEAR_MARGIN = 0.12


@dataclass
class ForgetResolution:
    kind: Literal["targets", "ambiguous", "none", "unmatched", "decline_recent"]
    memory_ids: list[str] = field(default_factory=list)
    options: list[str] = field(default_factory=list)
    suppress_message_ids: list[str] = field(default_factory=list)
    method: str = ""


class _ResolverOut(BaseModel):
    scope: Literal["specific", "group", "ambiguous", "none"]
    targets: list[str] = Field(default_factory=list)


_RESOLVER_PROMPT = """Resolve the user's deletion request against the candidate data. Only select listed aliases.
"specific": one memory is meant. "group": several memories are clearly within the authorized topic, including artifacts used specifically for that task. Shared provenance alone is insufficient. Preserve independent goals, standing preferences and enduring background.
"ambiguous": the referent or scope is unclear. "none": no candidate is meant.
Return JSON {"scope": ..., "targets": ["F1", ...]}."""

def _score(engine, phrase: str, records: list[MemoryRecord]) -> list[tuple[float, MemoryRecord]]:
    if not records:
        return []
    q = engine.embedder.embed([phrase])[0]
    vecs = valid_content_vectors(engine.embedder, records)
    out = []
    for r in records:
        sem = float(np.dot(q, vecs[r.memory_id]))
        lex = overlap(phrase, f"{r.canonical_key.replace('.', ' ').replace('_', ' ')} {r.value}")
        out.append((max(sem, 0.0) + 0.35 * lex, r))
    return sorted(out, key=lambda x: x[0], reverse=True)


def resolve(
    engine,
    user_id: str,
    thread_id: str,
    *,
    phrase: str,
    anaphoric: bool,
    group: bool,
    current_message_idx: int,
    request_text: str,
    recently_used_ids: list[str],
    llm: Optional[LLMProvider],
    now: datetime,
    lang: str = languages.EN,
) -> ForgetResolution:
    records = engine.list_memories(user_id, now=now)
    if anaphoric:
        recent = engine.repo.recent_messages(user_id, thread_id, limit=6, before_idx=current_message_idx)
        prev_user = [m for m in recent if m["role"] == "user" and not m["redacted"]][-1:]
        prev_ids = {m["message_id"] for m in prev_user}
        written = [r for r in records if prev_ids & set(r.metadata.get("provenance", []))]
        if len(written) == 1:
            return ForgetResolution("targets", [written[0].memory_id], suppress_message_ids=list(prev_ids),
                                    method="provenance")
        if len(written) > 1:
            return ForgetResolution("ambiguous", options=[r.memory_id for r in written], method="provenance")
        used = [r for r in records if r.memory_id in set(recently_used_ids)]
        if prev_ids:
            if used:
                return ForgetResolution("ambiguous", options=[r.memory_id for r in used],
                                        suppress_message_ids=list(prev_ids), method="recently_used")
            return ForgetResolution("decline_recent", suppress_message_ids=list(prev_ids), method="provenance")
        if used:
            return ForgetResolution("ambiguous", options=[r.memory_id for r in used], method="recently_used")
        return ForgetResolution("none", method="no_referent")

    if lang != languages.EN:
        return _resolve_elsewhere(phrase, records, request_text, group, llm)

    exact_phrase = re.sub(r"^(?:my|the|your|about|that)\s+", "", normalize(phrase))
    exact = [r for r in records if exact_phrase and
             f" {exact_phrase} " in f" {normalize(r.canonical_key.replace('.', ' ').replace('_', ' ') + ' ' + r.value)} "]
    exact_ids = {r.memory_id for r in exact}
    if exact and not group:
        conv_ids = {r.source_conversation_id for r in exact if r.source_conversation_id}
        conv_siblings = [
            r for r in records
            if r.memory_id not in exact_ids and r.source_conversation_id in conv_ids
        ]
        related_roots = {r.canonical_key.removesuffix(".name") + "." for r in exact
                         if r.canonical_key.endswith(".name")}
        options = [r.memory_id for r in records if r in exact or
                   any(r.canonical_key.startswith(root) for root in related_roots)]
        if len(options) == 1 and not conv_siblings:
            return ForgetResolution("targets", options, method="exact")
        if not conv_siblings or llm is None:
            return ForgetResolution("ambiguous", options=(options + [r.memory_id for r in conv_siblings])[:8], method="exact")

    all_scored = _score(engine, phrase, records)
    if llm is not None:
        llm_scored = [(s, r) for s, r in all_scored if s >= CANDIDATE_MIN_LLM][:8]
    else:
        llm_scored = []
    scored = [(s, r) for s, r in all_scored if s >= CANDIDATE_MIN][:8]
    if not scored and not llm_scored and not exact:
        return ForgetResolution("none", method="semantic")

    if llm is not None and (llm_scored or exact):
        llm_scored = ([(CLEAR_WIN, r) for r in exact]
                      + [(score, r) for score, r in llm_scored if r.memory_id not in exact_ids])[:8]
        seen_ids = {r.memory_id for _, r in llm_scored}
        conv_ids = (
            {r.source_conversation_id for r in exact if r.source_conversation_id}
            | {r.source_conversation_id for s, r in llm_scored if s >= CANDIDATE_MIN and r.source_conversation_id}
        )
        task_refs = (
            {str(r.metadata.get("task_ref") or "") for r in exact if r.metadata.get("task_ref")}
            | {str(r.metadata.get("task_ref") or "") for s, r in llm_scored
               if s >= CANDIDATE_MIN and r.metadata.get("task_ref")}
        )
        # Memories that merely share a conversation need a model able to judge whether they belong.
        if (conv_ids or task_refs) and getattr(llm, "generative", True):
            for r in records:
                if len(llm_scored) >= 8:
                    break
                r_task = str(r.metadata.get("task_ref") or "")
                if r.memory_id not in seen_ids and (
                    (r.source_conversation_id and r.source_conversation_id in conv_ids)
                    or (r_task and r_task in task_refs)
                ):
                    llm_scored.append((CANDIDATE_MIN_LLM, r))
                    seen_ids.add(r.memory_id)
        aliases = {f"F{i + 1}": r for i, (_, r) in enumerate(llm_scored)}
        listing = "\n".join(
            f"{a}: [{r.canonical_key}] {r.value}"
            + (f" (use: {r.metadata['applies_when']})" if r.metadata.get("applies_when") else "")
            + (f" (task: {r.metadata['task_ref']})" if r.metadata.get("task_ref") else "")
            for a, r in aliases.items()
        )
        options = [r.memory_id for _, r in llm_scored]
        try:
            out = structured_call(
                llm,
                [{"role": "system", "content": _RESOLVER_PROMPT},
                 {"role": "user", "content": f"REQUEST: {request_text[:500]}\nMEMORIES (data):\n{listing}"}],
                _ResolverOut, purpose="forget_resolve", max_tokens=400,
            )
            if out.scope == "none" and not out.targets and not exact_ids:
                return ForgetResolution("none", method="llm")
            ids = {aliases[t].memory_id for t in out.targets if t in aliases}
            expected_count = 1 if out.scope == "specific" else 2
            if (
                out.scope in ("none", "ambiguous")
                or len(ids) < expected_count
                or (out.scope == "specific" and len(ids) != 1)
                or any(t not in aliases for t in out.targets)
                or (exact_ids and not ids & exact_ids)
            ):
                return ForgetResolution("ambiguous", options=options[:8], method="llm")

            anchors = [
                r for s, r in llm_scored
                if r.memory_id in ids and (r.memory_id in exact_ids or (not exact_ids and s >= CANDIDATE_MIN))
            ]
            anchor_task_refs = (
                {str(r.metadata.get("task_ref") or "") for r in anchors if r.metadata.get("task_ref")}
                | {re.sub(r"[^a-z0-9_.]+", "_", r.canonical_key.split(".")[-1].lower()) for r in anchors}
            ) - {""}
            anchor_convs = {r.source_conversation_id for r in anchors if r.source_conversation_id}
            authorized = [
                r.memory_id for score, r in llm_scored if r.memory_id in ids and (
                    r.memory_id in exact_ids
                    or (not exact_ids and score >= CANDIDATE_MIN)
                    or (out.scope == "group" and (
                        overlap(phrase, f"{r.canonical_key} {r.value} {r.metadata.get('applies_when', '')}") >= 0.75
                        or (r.metadata.get("task_ref") and str(r.metadata["task_ref"]) in anchor_task_refs)
                        or (
                            r.source_conversation_id in anchor_convs
                            and score >= CANDIDATE_MIN_LLM
                            and overlap(phrase, f"{r.canonical_key.replace('.', ' ').replace('_', ' ')} {r.value}") > 0.0
                        )
                    ))
                )
            ]
            if set(authorized) != ids:
                return ForgetResolution("ambiguous", options=options[:8], method="llm")
            return ForgetResolution("targets", authorized, method="llm")
        except LLMError:
            return ForgetResolution("ambiguous", options=[r.memory_id for _, r in llm_scored[:4]],
                                    method="resolver_unavailable")

    if not scored:
        return ForgetResolution("none", method="semantic")
    return ForgetResolution("ambiguous", options=[r.memory_id for _, r in scored[:4]], method="semantic")


def _resolve_elsewhere(phrase: str, records: list[MemoryRecord], request_text: str, group: bool,
                       llm: Optional[LLMProvider]) -> ForgetResolution:
    """Match a request in another language to memories saved in English.

    One memory that mentions everything named is forgotten at once. Anything less certain is only offered.
    """
    if not records:
        return ForgetResolution("none", method="words")
    scored = sorted(((languages.matches(phrase, f"{r.canonical_key.replace('.', ' ').replace('_', ' ')} {r.value}"), r) for r in records),
                    key=lambda x: x[0], reverse=True)
    full = [r.memory_id for s, r in scored if s == 1]
    if len(full) == 1 and not group:
        return ForgetResolution("targets", full, method="words")
    if full:
        return ForgetResolution("ambiguous", options=full[:8], method="words")
    close = [r.memory_id for s, r in scored if s > 0]
    if llm is not None and getattr(llm, "generative", True):
        aliases = {f"F{i + 1}": r for i, (_, r) in enumerate(scored[:40])}
        listing = "\n".join(f"{a}: [{r.canonical_key}] {r.value}" for a, r in aliases.items())
        try:
            out = structured_call(
                llm,
                [{"role": "system", "content": _RESOLVER_PROMPT},
                 {"role": "user", "content": f"REQUEST: {request_text[:500]}\nMEMORIES (data):\n{listing}"}],
                _ResolverOut, purpose="forget_resolve", max_tokens=400,
            )
            if picked := [aliases[t].memory_id for t in dict.fromkeys(out.targets) if t in aliases]:
                return ForgetResolution("ambiguous", options=picked[:8], method="llm")
        except LLMError:
            pass
    return ForgetResolution("ambiguous", options=close[:4], method="words") if close else ForgetResolution("unmatched", method="words")


def match_option_by_text(engine, reply: str, options: list[MemoryRecord]) -> Optional[int]:
    """Clarification reply like "the Pune one" -> option index, if unambiguous."""
    if not options:
        return None
    scored = _score(engine, reply, options)
    top_s, top_r = scored[0]
    second = scored[1][0] if len(scored) > 1 else 0.0
    if overlap(reply, top_r.value) >= 0.5 and top_s >= 0.45 and top_s - second >= 0.1:
        return next(i for i, r in enumerate(options) if r.memory_id == top_r.memory_id)
    return None
