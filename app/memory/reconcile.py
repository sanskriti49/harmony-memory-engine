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
from app.memory.privacy import check_persistable, lexicon_categories
from app.memory.scope import (
    key_phrase, measurement_dimensions, scope_embedding_text, scope_text, validate_applies_when,
)
from app.memory.text import content_stems, is_grounded, normalize, tokens

_ONE_REPLY = re.compile(
    r"\b(?:for|in)\s+(?:this(?:\s+next)?|the next|your next)\s+(?:answer|reply|response)(?:\s+only)?\b"
    r"|\b(?:this(?:\s+next)?|the next)\s+(?:answer|reply|response)\s+only\b"
    r"|\bjust this once\b",
    re.I,
)
_HYPOTHETICAL = re.compile(r"\bif I (?:were|won|could|moved|had|ever)\b|\b(?:pretend|imagine) (?:I|we)\b", re.I)
_VISIT = re.compile(r"\b(?:visiting|visited|on vacation|on holiday|on a trip|passing through)\b", re.I)
_HOME = re.compile(r"\b(?:residence|home.city|home town|hometown|lives in|resides in)\b", re.I)
_QUOTED = re.compile(r'"([^"\n]+)"|“([^”\n]+)”')
_ATTRIBUTION = re.compile(r"\b(?:said|quoted?|dialogue|character|fictional|script|pretend)\b", re.I)
_COMPLETION = re.compile(
    r"\b(?:finished|completed|shipped|launched|delivered|wrapped up|published|graduated(?:\s+from)?)\b",
    re.I,
)
_LIFECYCLE_EOL = re.compile(
    r"\b(?:deprecat(?:ed|ing)|decommission(?:ed|ing)|sunset(?:ted|ting)?|retired|archived)\b",
    re.I,
)
_EOL_BASE = {
    "deprecating": "deprecated",
    "decommissioning": "decommissioned",
    "sunset": "sunset",
    "sunsetting": "sunset",
    "sunsetted": "sunset",
    "retiring": "retired",
    "archiving": "archived",
}
_RETRACTION = re.compile(
    r"\b(?:no longer|used to|cancelled|canceled|quit|dropped|abandoned|discontinued|"
    r"gave up|ended|done with|off the table|off the cards|fell through|"
    r"scrap(?:ped|ping)?|was called off|withdrew(?:\s+from)?)\b"
    r"|\bstopped\b(?!\s+(?:by|at|in|for|over|to\s+(?:visit|say|see|ask|get|grab|buy|pick))\b)",
    re.I,
)
_NEGATED_LIFECYCLE = re.compile(
    r"\b(?:not|never|didn['’]t|did not|haven['’]t|have not|hasn['’]t|has not|don['’]t|do not|"
    r"won['’]t|will not|almost|nearly|barely|hardly)\s+(?:\w+\s+){0,2}"
    r"(?:finished|completed|shipped|launched|delivered|wrapped up|published|graduated|"
    r"cancelled|canceled|abandoned|gave up|quit|dropped|stopped|discontinued|ended|done with)\b",
    re.I,
)
_REPLACEMENT_CUE = re.compile(
    r"\b(?:instead(?:\s+of)?|rather than|switched to|moved to|replaced(?:\s+\w+)?\s+with|"
    r"now\s+(?:use|using|prefer|live|reside))\b",
    re.I,
)
_ONGOING_AUX = re.compile(
    r"\b(is|are)\s+(?:currently\s+)?(building|developing|working on|writing|preparing(?:\s+for)?|"
    r"designing|creating|implementing|planning|organizing|making|drafting)\b",
    re.I,
)
_ONGOING_HEAD = re.compile(
    r"^(Building|Developing|Working on|Writing|Preparing(?:\s+for)?|"
    r"Designing|Creating|Implementing|Planning|Organizing|Making|Drafting)\b",
)
# A request to provide a result now is not evidence of an enduring goal.
_IMMEDIATE_REQUEST = re.compile(
    r"^(?:(?:please|can you|could you|would you|i need you to)\s+)?"
    r"(?:find|recommend|suggest|show|give|list|choose|pick|look up|search for|"
    r"(?:i )?(?:need|want)\s+(?:some\s+)?(?:recommendations|suggestions|ideas))\b", re.I,
)
_ENDURING_INTENT = re.compile(
    r"\b(?:always|usually|every|regularly|by default|from now on|long[- ]term|"
    r"ongoing|over the next|for the next|for several|for months|until)\b", re.I,
)
_CLAUSE = re.compile(r"(?<=[.!?;])\s+|(?:,\s*|\s+and\s+)(?=(?:i|we|my|our|need|please)\b)", re.I)
_ENTITY_CATEGORIES = frozenset({"project", "goal", "event", "relationship"})

# Generic slot and lifecycle words carry no evidence of entity identity.
_SLOT_WORDS = content_stems(
    "account owner fact event goal project status preference relationship "
    "active cancelled building changed completed done finished started working "
    "live lives residence moved using switched updated today week month year"
)


_ENTITY_PART = re.compile(
    r"\b(?:[a-z0-9]+-[a-z0-9-]+|[a-z0-9]+_[a-z0-9_]+|[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*)\b"
)
_GENERIC_ENTITY_TITLES = frozenset({
    "The", "User", "Account", "Owner", "I", "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday", "January", "February", "March",
    "April", "May", "June", "July", "August", "September", "October",
    "November", "December", "Spring", "Summer", "Autumn", "Fall", "Winter",
    "Act", "Part", "Chapter", "Note", "Today", "Lives", "Works", "Prefers",
    "Uses", "Owns", "Runs", "Builds", "Maintains", "Wants", "Restores", "Does",
})
_LIST_SEP = re.compile(r"(?:\s*,\s*|\s*;\s*|\s+and\s+|\s+&\s+)", re.I)


def _named_entities(text: str) -> list[str]:
    """Extract distinct entity spans only when separated as separate list items."""
    clauses = _LIST_SEP.split(text)
    if len(clauses) < 2:
        return []
    per_clause: list[str] = []
    seen: set[str] = set()
    for chunk in clauses:
        for tok in _ENTITY_PART.findall(chunk):
            if tok in _GENERIC_ENTITY_TITLES or tok.split()[0] in _GENERIC_ENTITY_TITLES and " " not in tok:
                continue
            low = tok.lower()
            if low not in seen:
                seen.add(low)
                per_clause.append(tok)
                break
    return per_clause


def _guard_composite_partial_update(
    p: Proposal,
    target: MemoryRecord,
    evidence_clause: str,
) -> tuple[Optional[Proposal], Optional[str]]:
    """Prevent an update from silently dropping untouched co-entities or transitioned siblings."""
    target_entities = _named_entities(target.value)
    if len(target_entities) < 2 or _REPLACEMENT_CUE.search(evidence_clause):
        return p, None
    ev_low = evidence_clause.lower()
    val_low = p.value.lower()
    # 1. Never allow an update touching only one entity to erase an unmentioned sibling.
    erased_untouched = [
        ent for ent in target_entities
        if ent.lower() not in ev_low and ent.lower() not in val_low
    ]
    if erased_untouched:
        return None, "partial_update_erases_sibling"

    # 2. When a composite record drops the transitioned entity mentioned in evidence
    # (e.g. "deprecated ledger-audit" updated to only "maintains ledger-sync"), retain its
    # transitioned state explicitly rather than wiping its history.
    dropped_transitioned = [
        ent for ent in target_entities
        if ent.lower() in ev_low and ent.lower() not in val_low
    ]
    if dropped_transitioned:
        m = _RETRACTION.search(evidence_clause) or _COMPLETION.search(evidence_clause)
        if not m:
            m = re.search(r"\b(deprecated?|decommissioned?|retired?|archived?|paused?|completed?)\b", evidence_clause, re.I)
        if m is None:
            return None, "partial_update_drops_entity"
        status_word = m.group(0).lower().split()[0]
        if status_word.endswith("e") and status_word in ("deprecate", "retire", "archive", "pause", "complete"):
            status_word = status_word + "d"
        suffix = "; ".join(f"{ent} is {status_word}" for ent in dropped_transitioned)
        base = p.value.strip().rstrip(".")
        return p.model_copy(update={"value": f"{base}; {suffix}."}), None
    return p, None


def _entity_stems(text: str) -> set[str]:
    return content_stems(text) - _SLOT_WORDS


def _key_stems(key: str) -> set[str]:
    return _entity_stems(key_phrase(key))


def _verify_mutation_target(
    p: Proposal,
    target: MemoryRecord,
    evidence_clause: str,
    alias_map: dict[str, MemoryRecord],
    all_records: list[MemoryRecord],
    now: datetime,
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

    old_scope = scope_text(target.metadata.get("applies_when"))
    new_scope = scope_text(p.applies_when)
    if p.action == "update":
        old_dims = measurement_dimensions(target.canonical_key, target.value)
        new_dims = measurement_dimensions("", p.value)
        if old_dims and new_dims and not old_dims & new_dims:
            return "inconsistent_target"
        if old_scope and new_scope and old_scope != new_scope:
            old_words = _entity_stems(old_scope)
            new_words = _entity_stems(new_scope)
            if old_words and new_words and not old_words & new_words:
                return "inconsistent_target"

    # User wording gets the deciding vote. The model can repeat its mistaken
    # alias in the key or value, so those fields cannot manufacture evidence.
    target_stems = _key_stems(target.canonical_key) | _entity_stems(f"{target.value} {old_scope}")
    # Match one independently grounded operation at a time in compound turns.
    ev_stems = _entity_stems(p.evidence)
    ev_hits = ev_stems & target_stems
    for other in all_records:
        if other.memory_id == target.memory_id or (other.expires_at and other.expires_at <= now):
            continue
        other_stems = _key_stems(other.canonical_key) | _entity_stems(
            f"{other.value} {scope_text(other.metadata.get('applies_when'))}"
        )
        other_hits = ev_stems & other_stems
        same_family = (
            other.category == target.category
            or other.canonical_key.split(".")[0] == target.canonical_key.split(".")[0]
        )
        if other_hits - ev_hits and not ev_hits - other_hits and (same_family or not ev_hits):
            return "inconsistent_target"
        if same_family and not (ev_hits - other_hits) and ev_hits and (
            target.category in _ENTITY_CATEGORIES or old_scope or p.key != target.canonical_key
        ):
            return "ambiguous_target"

    if target.category in _ENTITY_CATEGORIES and not (ev_hits or _entity_stems(evidence_clause) & target_stems):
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


def _resolve_validated_scope(
    raw_scope: object,
    *,
    kind: str,
    key: str,
    value: str,
    evidence_clause: str,
    target: Optional[MemoryRecord],
    all_records: list[MemoryRecord],
    embedder: Embedder,
    now: datetime,
) -> tuple[str, str]:
    """Validate applies_when consistency/privacy and preserve valid target scope on updates."""
    valid_scope, status = validate_applies_when(raw_scope, kind=kind, value=value, evidence=evidence_clause)
    if valid_scope and kind != "communication_preference":
        own_stems = _key_stems(key) | _entity_stems(f"{value} {evidence_clause}")
        sc_stems = _entity_stems(valid_scope)
        if sc_stems and not (sc_stems & own_stems):
            tid = target.memory_id if target else ""
            clashes = any(
                other.memory_id != tid
                and (other.expires_at is None or other.expires_at > now)
                and len(sc_stems & (
                    _key_stems(other.canonical_key)
                    | _entity_stems(f"{other.value} {scope_text(other.metadata.get('applies_when'))}")
                )) >= 2
                for other in all_records
            )
            if clashes:
                vecs = embedder.embed([value, valid_scope])
                if float(vecs[0] @ vecs[1]) < 0.20:
                    valid_scope, status = "", "inconsistent_scope"
    if target is not None and not valid_scope:
        raw_old = target.metadata.get("applies_when", "")
        old_valid, _ = validate_applies_when(
            raw_old, kind=target.category or kind, value=target.value, evidence="",
        )
        if old_valid:
            return old_valid, "preserved_on_update"
    return valid_scope, status


def _repair_lifecycle_to_update(
    target: MemoryRecord,
    p: Proposal,
    evidence_clause: str,
) -> Optional[Proposal]:
    """Repair a completion or EOL transition misclassified as invalidate into a state update."""
    comp = _COMPLETION.search(evidence_clause)
    eol = None if comp else _LIFECYCLE_EOL.search(evidence_clause)
    if comp is None and eol is None:
        return None
    raw_verb = (comp or eol).group(0).lower().split()[0]  # type: ignore[union-attr]
    if raw_verb in ("graduated",):
        return None
    verb = _EOL_BASE.get(raw_verb, raw_verb)
    old_val = target.value.strip()
    new_val = ""
    if comp is not None:
        if _ONGOING_AUX.search(old_val):
            def _rep_aux(match: re.Match) -> str:
                gerund = match.group(2).lower()
                if verb in ("shipped", "launched", "delivered", "published") and gerund in ("building", "developing", "creating", "implementing"):
                    return verb
                return f"{verb} {gerund}"
            new_val = _ONGOING_AUX.sub(_rep_aux, old_val, count=1)
        elif _ONGOING_HEAD.search(old_val):
            def _rep_head(match: re.Match) -> str:
                gerund = match.group(1).lower()
                if verb in ("shipped", "launched", "delivered", "published") and gerund in ("building", "developing", "creating", "implementing"):
                    return verb.capitalize()
                return f"{verb.capitalize()} {gerund}"
            new_val = _ONGOING_HEAD.sub(_rep_head, old_val, count=1)
        elif p.value.strip() and _COMPLETION.search(p.value) and (
            _entity_stems(p.value) & _entity_stems(target.value)
        ) and not (_entity_stems(p.value) - _entity_stems(f"{target.value} {evidence_clause} {verb}")):
            new_val = p.value.strip()
    else:
        if p.value.strip() and _LIFECYCLE_EOL.search(p.value) and (
            _entity_stems(p.value) & _entity_stems(target.value)
        ) and not (_entity_stems(p.value) - _entity_stems(f"{target.value} {evidence_clause} {verb}")):
            new_val = p.value.strip()
        else:
            cleaned = re.sub(r"\s*\(status:\s*[^)]+\)\.?\s*$", "", old_val).rstrip(". ")
            if cleaned:
                new_val = f"{cleaned} (status: {verb})."

    if not new_val or new_val == old_val:
        return None
    return p.model_copy(update={
        "action": "update",
        "key": target.canonical_key,
        "value": new_val,
        "kind": target.category,
        "reason": "repaired_completion_update" if comp else "repaired_lifecycle_update",
    })


_repair_completion_to_update = _repair_lifecycle_to_update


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
    known_statements = {
        (normalize(r.value), r.expires_at, normalize(str(r.metadata.get("applies_when", ""))))
        for r in all_records if r.expires_at is None or r.expires_at > now
    }

    for p in proposals:
        if p.action in ("noop", "ambiguous"):
            plan.reject(p, p.action)
            continue
        if not is_grounded(p.evidence, user_texts):
            plan.reject(p, "ungrounded_evidence")
            continue
        evidence_clause = next(
            (clause for text in user_texts for clause in _CLAUSE.split(text)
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
            target_err = _verify_mutation_target(p, target, evidence_clause, alias_map, all_records, now)
            if target_err is not None:
                plan.reject(p, target_err)
                continue
            if target.memory_id in claimed_targets:
                plan.reject(p, "duplicate_target")
                continue
            if p.action == "update":
                updated_p, partial_err = _guard_composite_partial_update(p, target, evidence_clause)
                if partial_err is not None or updated_p is None:
                    plan.reject(p, partial_err or "partial_update_rejected")
                    continue
                p = updated_p
        if p.action == "invalidate":
            if p.sensitive or _NEGATED_LIFECYCLE.search(evidence_clause):
                plan.reject(p, "unconfirmed_invalidation")
                continue
            is_completion = bool(_COMPLETION.search(evidence_clause))
            is_eol = bool(_LIFECYCLE_EOL.search(evidence_clause))
            is_retraction = bool(_RETRACTION.search(evidence_clause))
            if is_retraction and not is_completion and not is_eol:
                if _REPLACEMENT_CUE.search(evidence_clause):
                    plan.reject(p, "replacement_requires_update")
                    continue
                claimed_targets.add(target.memory_id)  # type: ignore[union-attr]
                plan.ops.append(PlannedOp(OperationType.DELETE, None, target.memory_id, target.revision, "invalidate"))  # type: ignore[union-attr]
                continue
            if is_completion or is_eol:
                is_temp = target.expires_at is not None or target.metadata.get("durability") == "temporary"  # type: ignore[union-attr]
                if is_temp:
                    claimed_targets.add(target.memory_id)  # type: ignore[union-attr]
                    plan.ops.append(PlannedOp(OperationType.DELETE, None, target.memory_id, target.revision, "invalidate"))  # type: ignore[union-attr]
                    continue
                repaired = _repair_lifecycle_to_update(target, p, evidence_clause)  # type: ignore[arg-type]
                if repaired is None:
                    plan.reject(p, "completion_requires_update" if is_completion else "unconfirmed_invalidation")
                    continue
                p = repaired
            else:
                plan.reject(p, "unconfirmed_invalidation")
                continue

        if target is not None:
            # The target defines the slot. A model may omit or rename the key.
            changes: dict = {"key": target.canonical_key}
            if "kind" not in p.model_fields_set or not p.kind:
                changes["kind"] = target.category
            p = p.model_copy(update=changes)
        if not p.key or not p.value.strip():
            plan.reject(p, "malformed")
            continue
        applies, scope_status = _resolve_validated_scope(
            p.applies_when,
            kind=p.kind or "fact",
            key=p.key,
            value=p.value.strip(),
            evidence_clause=evidence_clause,
            target=target,
            all_records=all_records,
            embedder=embedder,
            now=now,
        )
        p = p.model_copy(update={"applies_when": applies})
        expires_at, exp_err = _expiry(p, now)
        if target is not None and "durability" not in p.model_fields_set and "valid_until" not in p.model_fields_set:
            expires_at = target.expires_at
        if exp_err:
            plan.reject(p, exp_err)
            continue
        if _ONE_REPLY.search(evidence_clause) or _ONE_REPLY.search(p.value):
            plan.reject(p, "one_time")
            continue
        if _IMMEDIATE_REQUEST.search(evidence_clause.strip()) and not _ENDURING_INTENT.search(evidence_clause):
            plan.reject(p, "one_time_search")
            continue
        if _VISIT.search(evidence_clause) and _HOME.search(f"{p.key} {p.value}"):
            plan.reject(p, "visit_is_not_residence")
            continue
        task_ref = re.sub(r"[^a-z0-9_.]+", "_", (p.task_ref or "").strip().lower()).strip("._")
        if not task_ref and target is not None:
            task_ref = str(target.metadata.get("task_ref") or "").strip()
        if task_ref:
            # Ground task_ref in user text or current/existing goal slots so ungrounded links cannot attach.
            t_stems = _entity_stems(task_ref.replace("_", " ").replace(".", " "))
            user_stems = _entity_stems(" ".join(user_texts))
            slot_stems = {
                s for r in all_records
                if r.expires_at is None or r.expires_at > now
                for s in (_key_stems(r.canonical_key) | _entity_stems(str(r.metadata.get("task_ref") or "")))
            } | {
                s for q in proposals for s in _key_stems(q.key)
            }
            if t_stems and not (t_stems & (user_stems | slot_stems)):
                task_ref = ""
        decision = check_persistable(
            [p.key, p.value, applies, p.task_ref.replace("_", " ").replace(".", " "), task_ref],
            p.sensitive,
        )
        if not decision.allowed:
            plan.reject(p, decision.reason)
            continue

        source_categories = lexicon_categories(p.evidence) or lexicon_categories(evidence_clause)
        if source_categories:
            plan.reject(p, "privacy:source:" + source_categories[0])
            continue

        key, value = p.key, p.value.strip()
        signature = (normalize(value), expires_at, normalize(applies))
        op = OperationType.UPDATE if target is not None else OperationType.ADD
        if op == OperationType.ADD:
            # Similar wording can describe opposite states. Only identical normalized
            # statements are duplicates here. Repeated paraphrases are handled by slot.
            clash = by_key.get(key)
            if clash and clash.memory_id == "pending":
                plan.reject(p, "duplicate_slot_in_turn")
                continue
            if signature in known_statements:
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
                    scope = scope_text(clash.metadata.get("applies_when"))
                    if scope and not p.applies_when:
                        p = p.model_copy(update={"applies_when": scope})
                    target_error = _verify_mutation_target(
                        p.model_copy(update={"action": "update"}), clash, evidence_clause, alias_map, all_records, now
                    )
                    if target_error:
                        plan.reject(p, target_error)
                        continue
                    if (p.kind in _ENTITY_CATEGORIES or clash.category in _ENTITY_CATEGORIES
                        or key.split(".")[0] in _ENTITY_CATEGORIES):
                        old_identity = _entity_stems(clash.value) - _key_stems(key)
                        new_identity = _entity_stems(value) - _key_stems(key)
                        if old_identity - new_identity and not old_identity <= _entity_stems(evidence_clause):
                            plan.reject(p, "ambiguous_target")
                            continue
                    if set(tokens(merged)) - set(tokens(value)) - set(tokens(clash.value)):
                        plan.reject(p, "ungrounded_merge")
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
        scope = scope_text(applies)
        vectors = embedder.embed([value, scope_embedding_text(key, scope)] if scope else [value])
        vec = vectors[0]
        aux_vec = vectors[1].tolist() if scope else None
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
                "scope_status": scope_status,
                "durability": p.durability,
                **({"task_ref": task_ref} if task_ref else {}),
                "extraction_model": model_name,
                "embedding_model": embedder.name,
            },
        )
        known_statements.add((normalize(value), expires_at, normalize(applies)))
        if target is not None:
            claimed_targets.add(target.memory_id)
            op_reason = p.reason if p.reason == "repaired_completion_update" else p.action
            plan.ops.append(PlannedOp(op, cand, target.memory_id, target.revision, op_reason))
        else:
            by_key[key] = MemoryRecord(  # reserve the slot within this batch
                memory_id="pending", user_id="", canonical_key=key, value=value,
                created_at=now, updated_at=now, expires_at=expires_at, embedding=vec.tolist(),
            )
            plan.ops.append(PlannedOp(op, cand, None, None, p.action))
    return plan
