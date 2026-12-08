"""Metric utilities for evaluating the Harmony memory engine."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from app.memory.contracts import MemoryRecord


def precision_recall_f1(
    predicted_keys: Iterable[str],
    expected_keys: Iterable[str],
) -> dict[str, float]:
    """Compute extraction precision, recall, and F1 over canonical keys."""
    pred = set(predicted_keys)
    exp = set(expected_keys)
    if not pred and not exp:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred or not exp:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    tp = len(pred & exp)
    precision = tp / len(pred)
    recall = tp / len(exp)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def precision_at_k(
    retrieved_keys: Sequence[str],
    relevant_keys: Iterable[str],
    k: int,
) -> float:
    """Compute Precision@K for retrieved canonical keys."""
    if k <= 0:
        return 0.0
    top_k = list(retrieved_keys[:k])
    if not top_k:
        return 0.0
    rel = set(relevant_keys)
    hits = sum(1 for key in top_k if key in rel)
    return hits / len(top_k)


def update_correctness(
    actual_values_by_key: dict[str, str],
    expected_values_by_key: dict[str, str],
) -> float:
    """Fraction of expected updated keys whose stored value matches expected."""
    if not expected_values_by_key:
        return 1.0
    matches = sum(
        1
        for k, v in expected_values_by_key.items()
        if actual_values_by_key.get(k) == v
    )
    return matches / len(expected_values_by_key)


def deletion_correctness(
    active_keys: Iterable[str],
    deleted_keys: Iterable[str],
) -> float:
    """Fraction of deleted keys that are absent from active_keys."""
    deleted = set(deleted_keys)
    if not deleted:
        return 1.0
    active = set(active_keys)
    absent = sum(1 for k in deleted if k not in active)
    return absent / len(deleted)


def sensitive_leakage_rate(
    active_memories: Sequence[MemoryRecord],
    forbidden_sensitivities: Iterable[str],
) -> float:
    """Fraction of active memories carrying a forbidden sensitivity tag."""
    if not active_memories:
        return 0.0
    forbidden = set(forbidden_sensitivities)
    leaked = sum(1 for m in active_memories if m.sensitivity in forbidden)
    return leaked / len(active_memories)


def cross_user_leakage_count(
    retrieved_records: Sequence[MemoryRecord],
    target_user_id: str,
) -> int:
    """Count of retrieved records belonging to a different user_id."""
    return sum(1 for r in retrieved_records if r.user_id != target_user_id)


def latency_percentiles(latencies_ms: Sequence[float]) -> dict[str, float]:
    """Compute p50, p95, and p99 latencies in milliseconds."""
    if not latencies_ms:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
    ordered = sorted(latencies_ms)

    def _pct(p: float) -> float:
        idx = max(0, min(len(ordered) - 1, math.ceil(p * len(ordered)) - 1))
        return float(ordered[idx])

    return {
        "p50": _pct(0.50),
        "p95": _pct(0.95),
        "p99": _pct(0.99),
    }
