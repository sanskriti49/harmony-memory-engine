"""Edits the user makes directly: add, reword, extend, export and import memories."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import numpy as np

from app.memory.contracts import MemoryCandidate, MemoryRecord
from app.memory.embeddings import valid_content_vectors
from app.memory.privacy import check_persistable
from app.memory.scope import scope_embedding_text, scope_text
from app.storage.sqlite_repo import DuplicateKeyError, MemoryNotFoundError, WriteRejectedError

KINDS = ("fact", "preference", "communication_preference", "project", "goal", "event", "relationship", "other")
EXPORT_FORMAT = "harmony-passport/1"
_KIND_TITLES = {"fact": "About me", "preference": "Preferences", "communication_preference": "How to talk to me",
                "project": "Projects", "goal": "Goals", "event": "Coming up", "relationship": "People and pets",
                "other": "Also worth knowing"}


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text or "")).strip()


def _slug(text: str) -> str:
    return "_".join(re.findall(r"\w+", text.lower())[:5])[:60] or "item"


def _check(fields: list[str]) -> None:
    decision = check_persistable(fields)
    if not decision.allowed:
        raise WriteRejectedError(decision.reason)


def _vectors(engine, key: str, value: str, applies_when: str) -> tuple[list[float], Optional[list[float]]]:
    scope = scope_text(applies_when)
    vectors = engine.embedder.embed([value, scope_embedding_text(key, scope)] if scope else [value])
    return vectors[0].tolist(), vectors[1].tolist() if scope else None


def add_memory(engine, user_id: str, value: str, *, kind: str = "fact", key: str = "", applies_when: str = "",
               expires_at: Optional[datetime] = None, origin: str = "manual") -> MemoryRecord:
    value, applies_when = _clean(value), _clean(applies_when)
    if not value:
        raise WriteRejectedError("empty")
    if kind == "communication_preference" and not applies_when:
        applies_when = "always"
    generated = not key
    key = re.sub(r"[^a-z0-9_.]+", "_", key.lower()).strip("._")[:80] or f"{kind}.{_slug(value)}"
    _check([key, value, applies_when])
    with engine.user_lock(user_id):
        records = engine.repo.list_memories(user_id, include_expired=True)
        if any(r.value.casefold() == value.casefold() for r in records):
            raise DuplicateKeyError("That is already saved.")
        taken = {r.canonical_key for r in records}
        if key in taken and not generated:
            raise DuplicateKeyError("That memory slot is already filled.")
        base, n = key, 2
        while key in taken:
            key, n = f"{base}_{n}", n + 1
        embedding, aux = _vectors(engine, key, value, applies_when)
        return engine.repo.create_memory(user_id, MemoryCandidate(
            canonical_key=key, value=value, category=kind, embedding=embedding, aux_embedding=aux,
            expires_at=expires_at, source_observed_at=datetime.now(timezone.utc),
            metadata={"applies_when": applies_when, "origin": origin, "embedding_model": engine.embedder.name,
                      "durability": "temporary" if expires_at else "persistent"},
        ))


def edit_memory(engine, user_id: str, memory_id: str, expected_revision: int, changes: dict[str, Any]) -> MemoryRecord:
    """Apply `value`, `kind`, `applies_when` and/or `expires_at`. An empty change re-confirms the memory."""
    with engine.user_lock(user_id):
        record = engine.repo.get_by_id(user_id, memory_id)
        if record is None:
            raise MemoryNotFoundError("memory not found")
        value = _clean(changes.get("value", record.value))
        applies_when = _clean(changes.get("applies_when", str(record.metadata.get("applies_when", ""))))
        if not value:
            raise WriteRejectedError("empty")
        _check([record.canonical_key, value, applies_when])
        embedding, aux = _vectors(engine, record.canonical_key, value, applies_when)
        expires_at = changes.get("expires_at", record.expires_at)
        now = datetime.now(timezone.utc)
        return engine.repo.update_memory(
            user_id, memory_id, expected_revision, value=value, category=changes.get("kind", record.category),
            expires_at=expires_at, embedding=embedding, aux_embedding=aux, source_observed_at=now,
            metadata={**record.metadata, "origin": "manual" if record.metadata.get("origin") == "sample" else record.metadata.get("origin", "chat"),
                      "applies_when": applies_when, "embedding_model": engine.embedder.name,
                      "durability": "temporary" if expires_at else "persistent"},
        )


def set_name(engine, user_id: str, name: str) -> MemoryRecord:
    """Save what to call someone, in place of any name saved before."""
    name = _clean(name)
    if not re.fullmatch(r"[^\W\d_][^<>{}\[\]\"]*", name):
        raise WriteRejectedError("invalid_name")
    with engine.user_lock(user_id):
        saved = engine.repo.get_by_key(user_id, "identity.name")
        if saved is None:
            return add_memory(engine, user_id, f"Name is {name}", key="identity.name")
        return edit_memory(engine, user_id, saved.memory_id, saved.revision, {"value": f"Name is {name}", "expires_at": None})


def end_of_day(day: str) -> datetime:
    """A memory dated `day` stays active through that day."""
    return datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc) + timedelta(days=1)


def related_pairs(engine, records: list[MemoryRecord], *, minimum: float = 0.35, per_memory: int = 3) -> list[dict]:
    """Strongest semantic neighbours of each memory, as undirected links."""
    if len(records) < 2:
        return []
    vectors = valid_content_vectors(engine.embedder, records)
    matrix = np.stack([vectors[r.memory_id] for r in records])
    similarity = matrix @ matrix.T
    np.fill_diagonal(similarity, -1.0)
    links: dict[tuple[int, int], float] = {}
    for i in range(len(records)):
        for j in np.argsort(similarity[i])[::-1][:per_memory]:
            if similarity[i, j] >= minimum:
                links[(min(i, int(j)), max(i, int(j)))] = float(similarity[i, j])
    return [{"source": records[i].memory_id, "target": records[j].memory_id, "similarity": round(score, 3)}
            for (i, j), score in sorted(links.items(), key=lambda item: item[1], reverse=True)]


def export_passport(records: list[MemoryRecord]) -> dict[str, Any]:
    """Portable copy: structured JSON to re-import, and a brief any other assistant can read."""
    grouped: dict[str, list[str]] = {}
    for r in sorted(records, key=lambda r: r.canonical_key):
        scope = scope_text(r.metadata.get("applies_when"))
        grouped.setdefault(r.category if r.category in KINDS else "other", []).append(
            f"- {r.value}" + (f" (relevant for: {scope})" if scope else ""))
    sections = [f"## {_KIND_TITLES[kind]}\n" + "\n".join(grouped[kind]) for kind in _KIND_TITLES if kind in grouped]
    brief = ("# What to know about me\n\nThis is background about the person you are helping. Use it when it is relevant, "
             "and let what they say in the conversation take priority.\n\n" + "\n\n".join(sections)) if sections else ""
    return {
        "format": EXPORT_FORMAT,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "memories": [{"key": r.canonical_key, "value": r.value, "kind": r.category,
                      "applies_when": str(r.metadata.get("applies_when", "")),
                      "expires_at": r.expires_at.isoformat() if r.expires_at else None} for r in records],
        "brief": brief,
    }


def import_passport(engine, user_id: str, items: list[dict[str, Any]]) -> dict[str, int]:
    result = {"added": 0, "already_saved": 0, "not_allowed": 0}
    now = datetime.now(timezone.utc)
    for item in items:
        expires_at = item.get("expires_at")
        if expires_at is not None and expires_at <= now:
            continue
        try:
            add_memory(engine, user_id, item["value"], kind=item.get("kind") or "fact", key=item.get("key") or "",
                       applies_when=item.get("applies_when") or "", expires_at=expires_at, origin="import")
            result["added"] += 1
        except DuplicateKeyError:
            result["already_saved"] += 1
        except WriteRejectedError:
            result["not_allowed"] += 1
    return result
