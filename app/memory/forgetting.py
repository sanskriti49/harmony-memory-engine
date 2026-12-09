"""Resolve conversational deletion requests to concrete, user-owned memory ids.

- "forget that" / "don't remember that": the referent is what the user said
  most recently in this thread, found via provenance (memory -> source message),
  not via text similarity. Several plausible targets -> clarification.
- "forget my address" / "forget everything about my previous job": semantic +
  lexical candidate matching, then (if available) a small LLM call that may only
  choose among the candidate aliases. Without an LLM, only an unambiguous single
  match is deleted; otherwise we ask.
Provider errors never cause a deletion; they degrade to clarification.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

from app.llm.base import LLMError, LLMProvider, structured_call
from app.memory.contracts import MemoryRecord
from app.memory.text import normalize, overlap

CANDIDATE_MIN = 0.42
CANDIDATE_MIN_LLM = 0.25   # the LLM chooses among weaker candidates; rules alone need stronger ones
CLEAR_WIN = 0.55
CLEAR_MARGIN = 0.12


@dataclass
class ForgetResolution:
    kind: Literal["targets", "ambiguous", "none", "decline_recent"]
    memory_ids: list[str] = field(default_factory=list)
    options: list[str] = field(default_factory=list)
    suppress_message_ids: list[str] = field(default_factory=list)
    method: str = ""


class _ResolverOut(BaseModel):
    scope: Literal["specific", "group", "ambiguous", "none"]
    targets: list[str] = Field(default_factory=list)


_RESOLVER_PROMPT = """The user asked the assistant to forget something. Decide which stored memories the request refers to.
- "specific": exactly one memory is meant.
- "group": the request covers multiple closely tied memories (e.g. "everything about my previous job" or an active search plus task-specific material like a portfolio/resume shared for it). Preserve general unrelated background (e.g. years of career experience or home city) unless clearly within scope.
- "ambiguous": it could mean different memories and you cannot tell which.
- "none": no listed memory matches.
Only use aliases from the list. Reply JSON {"scope": ..., "targets": ["F1", ...]}."""


def _score(engine, phrase: str, records: list[MemoryRecord]) -> list[tuple[float, MemoryRecord]]:
    q = engine.embedder.embed([phrase])[0]
    out = []
    for r in records:
        sem = float(np.dot(q, np.asarray(r.embedding))) if r.embedding and len(r.embedding) == len(q) else 0.0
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
            # Nothing stored from the last message (yet): decline it so a pending or
            # replayed extraction cannot store it later. If the last reply used stored
            # memories, "that" may also mean one of them -> ask.
            # Even a single memory used in the last reply competes with "what I just said"
            # as the referent, so ask rather than guess (the last message is declined anyway).
            if used:
                return ForgetResolution("ambiguous", options=[r.memory_id for r in used],
                                        suppress_message_ids=list(prev_ids), method="recently_used")
            return ForgetResolution("decline_recent", suppress_message_ids=list(prev_ids), method="provenance")
        if used:
            return ForgetResolution("ambiguous", options=[r.memory_id for r in used], method="recently_used")
        return ForgetResolution("none", method="no_referent")

    exact_phrase = re.sub(r"^(?:my|the|your|about|that)\s+", "", normalize(phrase))
    exact = [r for r in records if exact_phrase and
             f" {exact_phrase} " in f" {normalize(r.canonical_key.replace('.', ' ').replace('_', ' ') + ' ' + r.value)} "]
    if exact and not group:
        exact_ids = {r.memory_id for r in exact}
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
        # Include exact matches and sibling memories created in the same conversation
        # so task-scoped items (e.g. portfolio intro shared for a job search) can be scoped accurately.
        seen_ids = {r.memory_id for _, r in llm_scored}
        for r in exact:
            if len(llm_scored) >= 8:
                break
            if r.memory_id not in seen_ids:
                llm_scored.insert(0, (CLEAR_WIN, r))
                seen_ids.add(r.memory_id)
        conv_ids = (
            {r.source_conversation_id for r in exact if r.source_conversation_id}
            | {r.source_conversation_id for s, r in llm_scored if s >= CANDIDATE_MIN and r.source_conversation_id}
        )
        if conv_ids:
            for r in records:
                if len(llm_scored) >= 8:
                    break
                if r.memory_id not in seen_ids and r.source_conversation_id in conv_ids:
                    llm_scored.append((CANDIDATE_MIN_LLM, r))
                    seen_ids.add(r.memory_id)
        aliases = {f"F{i + 1}": r for i, (_, r) in enumerate(llm_scored)}
        listing = "\n".join(f"{a}: [{r.canonical_key}] {r.value}" for a, r in aliases.items())
        try:
            out = structured_call(
                llm,
                [{"role": "system", "content": _RESOLVER_PROMPT},
                 {"role": "user", "content": f"REQUEST: {request_text[:500]}\nMEMORIES (data):\n{listing}"}],
                _ResolverOut, purpose="forget_resolve", max_tokens=400,
            )
            ids = [aliases[t].memory_id for t in out.targets if t in aliases]
            if out.scope == "none":
                return ForgetResolution("none", method="llm")
            if out.scope == "ambiguous" or not ids:
                return ForgetResolution("ambiguous", options=[r.memory_id for _, r in llm_scored[:4]], method="llm")
            if out.scope == "specific" and len(ids) > 1:
                return ForgetResolution("ambiguous", options=ids, method="llm")
            return ForgetResolution("targets", ids, method="llm")
        except LLMError:
            return ForgetResolution("ambiguous", options=[r.memory_id for _, r in llm_scored[:4]],
                                    method="resolver_unavailable")

    if not scored:
        return ForgetResolution("none", method="semantic")
    return ForgetResolution("ambiguous", options=[r.memory_id for _, r in scored[:4]], method="semantic")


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
