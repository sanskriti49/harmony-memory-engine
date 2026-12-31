"""Things Harmony would like to remember, waiting for the user's OK.

Held in process memory only, so nothing reaches disk before it is approved. An item disappears once the
message behind it is forgotten, redacted or off the record. Approving goes through the normal guarded commit.
"""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from dataclasses import replace
from typing import Any, Optional

from app.memory.contracts import OperationType
from app.memory.reconcile import Plan, PlannedOp

MAX_WAITING = 500


class ReviewQueue:
    def __init__(self, engine) -> None:
        self.engine = engine
        self._items: OrderedDict[str, tuple[Any, PlannedOp]] = OrderedDict()
        self._lock = threading.Lock()

    def add(self, batch, ops: list[PlannedOp]) -> list[str]:
        slim = replace(batch, user_texts=[], proposals=[], alias_map={}, all_records=[])
        ids = []
        with self._lock:
            for op in ops:
                ids.append(uuid.uuid4().hex)
                self._items[ids[-1]] = (slim, op)
            while len(self._items) > MAX_WAITING:
                self._items.popitem(last=False)
        return ids

    def waiting(self, user_id: str, only: Optional[list[str]] = None) -> list[dict[str, Any]]:
        with self._lock:
            mine = [(rid, batch, op) for rid, (batch, op) in self._items.items()
                    if batch.user_id == user_id and (only is None or rid in only)]
        shown = []
        for rid, batch, op in mine:
            target = self.engine.repo.get_by_id(user_id, op.target_id) if op.target_id else None
            stale = op.target_id and (target is None or target.revision != op.expected_revision)
            if stale or not self._source_kept(batch):
                self._pop(rid)
                continue
            removing = op.op == OperationType.DELETE
            shown.append({"id": rid, "op": "removed" if removing else "updated" if target else "added",
                          "value": target.value if removing else op.candidate.value,
                          "kind": target.category if removing else op.candidate.category,
                          "previous": target.value if target and not removing else None})
        return shown

    def clear(self, user_id: str) -> None:
        with self._lock:
            for rid in [rid for rid, (batch, _) in self._items.items() if batch.user_id == user_id]:
                del self._items[rid]

    def _source_kept(self, batch) -> bool:
        messages = [self.engine.repo.get_message(batch.user_id, mid) for mid in batch.message_ids]
        return all(m and m["content"] is not None and not m["redacted"] and not m["no_store"] for m in messages)

    def _pop(self, review_id: str):
        with self._lock:
            return self._items.pop(review_id, None)

    def decide(self, user_id: str, review_id: str, keep: bool) -> Optional[dict[str, Any]]:
        """Save or discard one item. Returns None if it is gone, or what was committed."""
        if not self.waiting(user_id, only=[review_id]):
            return None
        taken = self._pop(review_id)
        if taken is None:
            return None
        batch, op = taken
        if not keep:
            return {}
        report = self.engine.commit(batch, Plan(ops=[op]))
        return report.committed[0] if report.committed else None
