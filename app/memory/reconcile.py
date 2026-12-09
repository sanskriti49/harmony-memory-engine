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

from app.llm.base import LLMError, LLMProvider
from app.memory.contracts import MemoryCandidate, MemoryRecord, OperationType
from app.memory.embeddings import Embedder
from app.memory.extraction import Proposal, adjudicate
from app.memory.privacy import check_persistable
from app.memory.text import content_stems, is_grounded, normalize

_ONE_REPLY = re.compile(r"\b(?:this|the next|your next) (?:answer|reply|response)(?: only)?\b|\bjust this once\b", re.I)
_HYPOTHETICAL = re.compile(r"\bif I (?:were|won|could|moved|had|ever)\b|\b(?:pretend|imagine) (?:I|we)\b", re.I)
_VISIT = re.compile(r"\b(?:visiting|visited|on vacation|on holiday|on a trip|passing through)\b", re.I)
_HOME = re.compile(r"\b(?:residence|home.city|home town|hometown|lives in|resides in)\b", re.I)
_QUOTED = re.compile(r'"([^"\n]+)"|“([^”\n]+)”')
_ATTRIBUTION = re.compile(r"\b(?:said|quoted?|dialogue|character|fictional|script|pretend)\b", re.I)
_CORRECTION = re.compile(
    r"\b(?:no longer|used to|not|never|stop\w*|cancel\w*|quit|dropped|abandon\w*|"
    r"gave up|ended|done with|off the table|off the cards|fell through|"
    r"scrap\w*|finished|over|was called off|moved on)\b|n['’]t\b", re.I,
)
_SEARCH_REQUEST = re.compile(
    r"\b(?:need|looking for|want|any|find|suggest)\s+(?:a\s+|some\s+|good\s+)?(?:recommendations?|suggestions?|ideas?|places?|options?|spots?|spaces?)\b",
    re.I,
)
_SEARCH_VALUE = re.compile(r"\b(?:is looking for|wants recommendations|needs recommendations|searching for)\b", re.I)

_BOILERPLATE_STEMS = frozenset({
    "accou", "actua", "alway", "build", "chang", "compl", "curre", "done", "enjoy",
    "event", "fact", "finis", "goal", "last", "learn", "like", "likes", "live",
    "lives", "longe", "month", "move", "moved", "never", "new", "now", "other",
    "owner", "prefe", "proje", "reall", "resid", "shipp", "start", "statu",
    "study", "switc", "today", "updat", "used", "user", "using", "week", "worki",
    "year",
})
_UNIT_DIMS = {
    "weight": re.compile(r"\b(?:weight|grams?|g|ounces?|pounds?|kg|kilograms?)\b", re.I),
    "temperature": re.compile(r"\b(?:temp(?:erature)?|celsius|fahrenheit|kelvin)\b", re.I),
    "distance": re.compile(r"\b(?:distance|kilomet(?:re|er)s?|km|miles?|yards?|met(?:er|re)s?)\b", re.I),
    "volume": re.compile(r"\b(?:volume|cups?|lit(?:re|er)s?|millilit(?:re|er)s?|tablespoons?)\b", re.I),
}
_CODE_SCOPES = {
    "dsa": re.compile(r"\b(?:dsa|algorithms?|data structures?|competitive programming|leetcode|coding interviews?)\b", re.I),
    "ml": re.compile(r"\b(?:ml|machine learning|data science|neural networks?)\b", re.I),
    "web": re.compile(r"\b(?:web|frontend|front.end|backend|back.end)\b", re.I),
}


def _entity_stems(text: str) -> set[str]:
    return content_stems(text) - _BOILERPLATE_STEMS


def _key_stems(key: str) -> set[str]:
    return _entity_stems(re.sub(r"[._]", " ", key or ""))


def _verify_mutation_target(
    p: Proposal,
    target: MemoryRecord,
    evidence_clause: str,
    alias_map: dict[str, MemoryRecord],
    all_records: list[MemoryRecord],
) -> Optional[str]:
    """Verify a proposed update/invalidation actually matches the target entity/slot."""
    # 1. Explicit key points to another existing record rather than target.
    if p.key and p.key != target.canonical_key:
        for rec in all_records:
            if rec.memory_id != target.memory_id and rec.canonical_key == p.key:
                return "inconsistent_target"
        p_kstems = _key_stems(p.key)
        t_kstems = _key_stems(target.canonical_key)
        for other in alias_map.values():
            if other.memory_id == target.memory_id:
                continue
            o_kstems = _key_stems(other.canonical_key)
            if len(p_kstems & o_kstems) > len(p_kstems & t_kstems):
                return "inconsistent_target"

    # 2. Cross-dimension unit or coding-scope guard on updates.
    if p.action == "update":
        t_text = f"{target.canonical_key} {target.value}"
        p_text = f"{p.value} {evidence_clause}"
        t_dims = {d for d, rx in _UNIT_DIMS.items() if rx.search(t_text)}
        p_dims = {d for d, rx in _UNIT_DIMS.items() if rx.search(p.value)}
        if t_dims and p_dims and not (t_dims & p_dims):
            return "inconsistent_target"

        t_scopes = {s for s, rx in _CODE_SCOPES.items() if rx.search(t_text)}
        p_scopes = {s for s, rx in _CODE_SCOPES.items() if rx.search(f"{p.key} {p_text}")}
        if t_scopes and p_scopes and not (t_scopes & p_scopes):
            return "inconsistent_target"

    # 3. Sibling entity competition & ambiguity across aliased memories.
    target_text = f"{target.canonical_key.replace('.', ' ').replace('_', ' ')} {target.value}"
    target_stems = _entity_stems(target_text)
    prop_text = f"{p.key.replace('.', ' ').replace('_', ' ')} {p.value if p.action == 'update' else ''} {evidence_clause}"
    prop_stems = _entity_stems(prop_text)
    ev_stems = _entity_stems(evidence_clause)
    target_hits = len(prop_stems & target_stems)
    ev_target_hits = len(ev_stems & target_stems)

    for other in alias_map.values():
        if other.memory_id == target.memory_id:
            continue
        other_text = f"{other.canonical_key.replace('.', ' ').replace('_', ' ')} {other.value}"
        other_stems = _entity_stems(other_text)
        other_hits = len(prop_stems & other_stems)
        ev_other_hits = len(ev_stems & other_stems)
        same_family = (
            other.category == target.category
            or other.canonical_key.split(".")[0] == target.canonical_key.split(".")[0]
        )
        if other_hits > target_hits and (same_family or target_hits == 0):
            return "inconsistent_target"
        if (
            same_family
            and ev_target_hits > 0
            and ev_other_hits == ev_target_hits
            and (target.category in ("project", "goal", "relationship", "event") or p.key != target.canonical_key)
        ):
            distinguishing = target_stems - other_stems
            if distinguishing and not (distinguishing & prop_stems):
                return "ambiguous_target"

    if target.category in ("project", "goal", "relationship", "event") and ev_stems and target_hits == 0:
        return "inconsistent_target"

    return None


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
    error: str | None = None

    def reject(self, p: Proposal, reason: str) -> None:
        self.rejected.append({"action": p.action, "reason": reason})


def _resolve_alias(raw: Optional[str], alias_map: dict[str, MemoryRecord]) -> Optional[MemoryRecord]:
    """Accept 'E2', 'e2', '[E2]' or the exact key of an aliased record; nothing else."""
    if not raw:
        return None
    t = raw.strip().strip("[]()").strip()
    m = re.fullmatch(r"[Ee](\d+)", t)
    if m:
        return alias_map.get(f"E{m.group(1)}")
    by_key = [r for r in alias_map.values() if r.canonical_key == t.lower()]
    return by_key[0] if len(by_key) == 1 else None


def _expiry(p: Proposal, now: datetime) -> tuple[Optional[datetime], Optional[str]]:
    if not p.valid_until:
        return (None, "one_time") if p.durability == "temporary" else (None, None)
    try:
        exp = datetime.strptime(p.valid_until, "%Y-%m-%d").replace(tzinfo=timezone.utc) + timedelta(days=1)
    except (ValueError, OverflowError):
        return None, "bad_valid_until"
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
        evidence_clause = next(
            (clause for text in user_texts for clause in re.split(r"(?<=[.!?;])\s+", text)
             if is_grounded(p.evidence, [clause])),
            p.evidence,
        )
        if _HYPOTHETICAL.search(evidence_clause):
            plan.reject(p, "hypothetical")
            continue
        if _ATTRIBUTION.search(evidence_clause) and any(
            is_grounded(p.evidence, [span[0] or span[1]]) for span in _QUOTED.findall(evidence_clause)
        ):
            plan.reject(p, "quoted_evidence")
            continue
        target: Optional[MemoryRecord] = None
        if p.action in ("update", "invalidate"):
            target = _resolve_alias(p.target or p.key, alias_map)
            if target is None:
                plan.reject(p, "unknown_target")
                continue
            target_err = _verify_mutation_target(p, target, evidence_clause, alias_map, all_records)
            if target_err is not None:
                plan.reject(p, target_err)
                continue
            if target.memory_id in claimed_targets:
                plan.reject(p, "duplicate_target")
                continue
        if p.action == "invalidate":
            if not _CORRECTION.search(evidence_clause) or p.sensitive:
                plan.reject(p, "unconfirmed_invalidation")
                continue
            claimed_targets.add(target.memory_id)  # type: ignore[union-attr]
            plan.ops.append(PlannedOp(OperationType.DELETE, None, target.memory_id, target.revision, "invalidate"))  # type: ignore[union-attr]
            continue

        if target is not None:
            # The target defines the slot. A model may omit or rename the key.
            changes = {"key": target.canonical_key}
            if "kind" not in p.model_fields_set:
                changes["kind"] = target.category
            if "applies_when" not in p.model_fields_set:
                changes["applies_when"] = str(target.metadata.get("applies_when", ""))
            p = p.model_copy(update=changes)
        if not p.key or not p.value.strip():
            plan.reject(p, "malformed")
            continue
        expires_at, exp_err = _expiry(p, now)
        if target is not None and "durability" not in p.model_fields_set and "valid_until" not in p.model_fields_set:
            expires_at = target.expires_at
        if exp_err:
            plan.reject(p, exp_err)
            continue
        if _ONE_REPLY.search(evidence_clause):
            plan.reject(p, "one_time")
            continue
        if _SEARCH_VALUE.search(p.value) or (
            _SEARCH_REQUEST.search(p.evidence) and p.kind not in ("preference", "communication_preference")
            and not re.search(r"\b(?:job|career|role|position|intern\w*|housing|apartment)\b", p.evidence, re.I)
        ):
            plan.reject(p, "one_time_search")
            continue
        if _VISIT.search(evidence_clause) and _HOME.search(f"{p.key} {p.value}"):
            plan.reject(p, "visit_is_not_residence")
            continue
        decision = check_persistable([p.key, p.value, p.applies_when], p.sensitive)
        if not decision.allowed:
            plan.reject(p, decision.reason)
            continue

        key, value = p.key, p.value.strip()
        op = OperationType.UPDATE if target is not None else OperationType.ADD
        if op == OperationType.ADD:
            # Similar wording can describe opposite states. Only identical normalized
            # statements are duplicates here. Repeated paraphrases are handled by slot.
            clash = by_key.get(key)
            if clash and clash.memory_id == "pending":
                plan.reject(p, "duplicate_slot_in_turn")
                continue
            if any(normalize(r.value) == normalize(value) and r.expires_at == expires_at
                   and normalize(str(r.metadata.get("applies_when", ""))) == normalize(p.applies_when)
                   for r in by_key.values() if r.expires_at is None or r.expires_at > now):
                plan.reject(p, "semantic_duplicate")
                continue
            if clash is not None and clash.expires_at is not None and clash.expires_at <= now:
                target, op = clash, OperationType.UPDATE
            elif clash is not None:
                if llm is None:
                    plan.reject(p, "unresolved_slot_conflict")
                    continue
                try:
                    adj = adjudicate(llm, key=key, old=clash.value, new=value, model=adjudication_model)
                except LLMError:
                    plan.reject(p, "unresolved_slot_conflict:provider_error")
                    plan.error = "reconciliation_failed"
                    plan.ops.clear()
                    return plan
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
                else:
                    q = re.sub(r"[^a-z0-9]+", "_", (adj.qualifier or "alt").lower()).strip("_") or "alt"
                    base = key[:55].rstrip("._")
                    q = q[:16]
                    key = f"{base}.{q}"
                    n = 2
                    while key in by_key:
                        key = f"{base}.{q}{n}"
                        n += 1
                    d2 = check_persistable([key], p.sensitive)
                    if not d2.allowed:
                        plan.reject(p, d2.reason)
                        continue

        applies = p.applies_when.strip()
        has_scope = bool(applies and applies.lower() != "always")
        vectors = embedder.embed([value, applies] if has_scope else [value])
        vec = vectors[0]
        aux_vec = vectors[1].tolist() if has_scope else None
        if target is not None and target.memory_id in claimed_targets:
            plan.reject(p, "duplicate_target")
            continue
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
                created_at=now, updated_at=now, expires_at=expires_at, embedding=vec.tolist(),
            )
            plan.ops.append(PlannedOp(op, cand, None, None, p.action))
    return plan
