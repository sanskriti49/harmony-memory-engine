"""Deterministic validation and reconciliation of LLM proposals.

The LLM proposes; this module decides what is allowed to happen:
- evidence must be grounded in user-authored text of this batch,
- targets must be aliases of this user's pre-selected memories,
- every persisted field passes the privacy policy (including merged values),
- temporary items need a validity date; already-expired ones are dropped,
- ADDs colliding with an existing slot are resolved lexically/semantically
  first and only then by a small LLM adjudication call.
Rejections are recorded as reason codes only (no candidate content).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np

from app.llm.base import LLMError, LLMProvider
from app.memory.contracts import MemoryCandidate, MemoryRecord, OperationType
from app.memory.embeddings import Embedder
from app.memory.extraction import Proposal, adjudicate
from app.memory.privacy import check_persistable
from app.memory.text import is_grounded, normalize

SEMANTIC_DUPLICATE = 0.93


@dataclass
class PlannedOp:
    op: OperationType
    candidate: Optional[MemoryCandidate]
    target_id: Optional[str] = None
    expected_revision: Optional[int] = None
    reason: str = ""


@dataclass
class Plan:
    ops: list[PlannedOp] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)  # {"action", "reason"} only

    def reject(self, p: Proposal, reason: str) -> None:
        self.rejected.append({"action": p.action, "reason": reason})


def _resolve_alias(raw: Optional[str], alias_map: dict[str, MemoryRecord]) -> Optional[MemoryRecord]:
    """Accept 'E2', 'e2', '[E2]' or the exact key of an aliased record; nothing else."""
    if not raw:
        return None
    t = raw.strip().strip("[]()").strip()
    m = re.match(r"^[Ee](\d+)\b", t)
    if m:
        return alias_map.get(f"E{m.group(1)}")
    by_key = [r for r in alias_map.values() if r.canonical_key == t.lower()]
    return by_key[0] if len(by_key) == 1 else None


def _expiry(p: Proposal, now: datetime) -> tuple[Optional[datetime], Optional[str]]:
    if not p.valid_until:
        return (None, "one_time") if p.durability == "temporary" else (None, None)
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", p.valid_until)
    if not m:
        return None, "bad_valid_until"
    exp = datetime(int(m[1]), int(m[2]), int(m[3]), tzinfo=timezone.utc) + timedelta(days=1)
    if exp <= now:
        return None, "already_expired"
    return exp, None


def plan_operations(
    proposals: list[Proposal],
    *,
    alias_map: dict[str, MemoryRecord],
    user_texts: list[str],
    all_records: list[MemoryRecord],
    embedder: Embedder,
    llm: Optional[LLMProvider],
    now: datetime,
    source_message_ids: list[str],
    source_observed_at: datetime,
    thread_id: str,
    model_name: str = "",
    adjudication_model: Optional[str] = None,
) -> Plan:
    plan = Plan()
    by_key = {r.canonical_key: r for r in all_records}
    claimed_targets: set[str] = set()

    for p in proposals:
        if p.action in ("noop", "ambiguous"):
            plan.reject(p, p.action)
            continue
        if not is_grounded(p.evidence, user_texts):
            plan.reject(p, "ungrounded_evidence")
            continue
        target: Optional[MemoryRecord] = None
        if p.action in ("update", "invalidate"):
            target = _resolve_alias(p.target, alias_map) or _resolve_alias(p.key, alias_map)
            if target is None:
                plan.reject(p, "unknown_target")
                continue
            if target.memory_id in claimed_targets:
                plan.reject(p, "duplicate_target")
                continue
        if p.action == "invalidate":
            claimed_targets.add(target.memory_id)  # type: ignore[union-attr]
            plan.ops.append(PlannedOp(OperationType.DELETE, None, target.memory_id, target.revision, "invalidate"))  # type: ignore[union-attr]
            continue

        if p.action == "update" and target is not None and not p.key:
            # Smaller models often omit the key on an update; the validated target defines the slot.
            p = p.model_copy(update={"key": target.canonical_key})
        if not p.key or not p.value.strip():
            plan.reject(p, "malformed")
            continue
        expires_at, exp_err = _expiry(p, now)
        if exp_err:
            plan.reject(p, exp_err)
            continue
        decision = check_persistable([p.key, p.value, p.applies_when], p.sensitive)
        if not decision.allowed:
            plan.reject(p, decision.reason)
            continue

        key, value = p.key, p.value.strip()
        op = OperationType.UPDATE if target is not None else OperationType.ADD
        vec = embedder.embed([value])[0]

        if op == OperationType.ADD:
            # Semantic duplicate of anything existing -> no-op.
            dup = next(
                (r for r in all_records
                 if normalize(r.value) == normalize(value)
                 or (r.embedding and len(r.embedding) == len(vec)
                     and float(np.dot(vec, np.asarray(r.embedding))) >= SEMANTIC_DUPLICATE)),
                None,
            )
            if dup is not None:
                plan.reject(p, "semantic_duplicate")
                continue
            clash = by_key.get(key)
            if clash is not None:
                if llm is None:
                    plan.reject(p, "unresolved_slot_conflict")
                    continue
                try:
                    adj = adjudicate(llm, key=key, old=clash.value, new=value, model=adjudication_model)
                except LLMError:
                    plan.reject(p, "unresolved_slot_conflict:provider_error")
                    continue
                if adj.decision == "noop":
                    plan.reject(p, "adjudicated_noop")
                    continue
                if adj.decision == "update":
                    merged = (adj.merged_value or value).strip()
                    d2 = check_persistable([key, merged, p.applies_when], p.sensitive)
                    if not d2.allowed:
                        plan.reject(p, d2.reason)
                        continue
                    if clash.memory_id in claimed_targets:
                        plan.reject(p, "duplicate_target")
                        continue
                    target, op, value = clash, OperationType.MERGE, merged
                    vec = embedder.embed([value])[0]
                else:
                    q = re.sub(r"[^a-z0-9]+", "_", (adj.qualifier or "alt").lower()).strip("_") or "alt"
                    key = f"{key}.{q}"[:80]
                    n = 2
                    while key in by_key:
                        key = f"{key.rsplit('.', 1)[0]}.{q}{n}"
                        n += 1

        applies = p.applies_when.strip()
        aux_vec = embedder.embed([applies])[0].tolist() if applies and applies.lower() != "always" else None
        cand = MemoryCandidate(
            canonical_key=key,
            value=value,
            category=p.kind or "fact",
            sensitivity="normal",
            source_conversation_id=thread_id,
            source_message_id=source_message_ids[-1],
            source_message_ids=list(source_message_ids),
            source_observed_at=source_observed_at,
            expires_at=expires_at,
            embedding=vec.tolist(),
            aux_embedding=aux_vec,
            metadata={
                "applies_when": applies,
                "durability": p.durability,
                "extraction_model": model_name,
                "embedding_model": embedder.name,
            },
        )
        if target is not None:
            claimed_targets.add(target.memory_id)
            plan.ops.append(PlannedOp(op, cand, target.memory_id, target.revision, p.action))
        else:
            by_key[key] = MemoryRecord(  # reserve the slot within this batch
                memory_id="pending", user_id="", canonical_key=key, value=value,
                created_at=now, updated_at=now, embedding=vec.tolist(),
            )
            plan.ops.append(PlannedOp(op, cand, None, None, p.action))
    return plan
