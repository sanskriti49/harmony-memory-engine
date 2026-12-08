"""Chronological dataset replay harness for evaluating memory engines."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Protocol

from pydantic import BaseModel, Field

from app.memory.contracts import MemoryRecord, RetrievalResult
from app.memory.ingestion import ConversationRecord, parse_conversations_jsonl
from app.storage.sqlite_repo import SQLiteMemoryRepository
from evaluation.metrics import latency_percentiles


class MemoryEngineProtocol(Protocol):
    """Interface that future memory engine implementations must satisfy for evaluation."""

    def retrieve(
        self, user_id: str, query: str, k: int = 5, now: Optional[datetime] = None
    ) -> list[RetrievalResult]:
        """Retrieve relevant memories for user_id before processing a turn, as of `now`."""
        ...

    def process_conversation(self, conversation: ConversationRecord) -> None:
        """Extract, reconcile, and persist/delete memories for a conversation."""
        ...


class ConversationStepSnapshot(BaseModel):
    """State captured after replaying a single conversation."""

    conversation_id: str
    user_id: str
    retrieval_latency_ms: float
    retrieved_keys: list[str]
    active_memory_keys: list[str]
    active_memories: list[dict[str, Any]]


class EvaluationReport(BaseModel):
    """Machine-readable report produced by ReplayHarness."""

    dataset_path: str
    total_conversations: int
    parse_errors: int
    steps: list[ConversationStepSnapshot] = Field(default_factory=list)
    latency_ms: dict[str, float] = Field(default_factory=dict)
    outcome_checks: dict[str, Any] = Field(default_factory=dict)


class ReplayHarness:
    """Replays JSONL conversations chronologically against a clean SQLite repository."""

    def __init__(
        self,
        repo: SQLiteMemoryRepository,
        engine: MemoryEngineProtocol,
    ) -> None:
        self.repo = repo
        self.engine = engine

    def run(
        self,
        dataset_path: str | Path,
        *,
        expected_outcomes_path: Optional[str | Path] = None,
        k: int = 5,
    ) -> EvaluationReport:
        """Replay all conversations in chronological order and emit an EvaluationReport."""
        parsed = parse_conversations_jsonl(dataset_path)
        steps: list[ConversationStepSnapshot] = []
        latencies: list[float] = []

        for conv in parsed.conversations:
            first_user_msg = next(
                (m.content for m in conv.messages if m.is_user_authored),
                "",
            )
            t0 = time.perf_counter()
            # Retrieval happens BEFORE this conversation is processed and as of its
            # start time, so no information from this or later conversations leaks in.
            retrieved = self.engine.retrieve(conv.user_id, first_user_msg, k=k, now=conv.started_at)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)

            self.engine.process_conversation(conv)
            active = self.repo.list_memories(conv.user_id, now=conv.started_at)

            steps.append(
                ConversationStepSnapshot(
                    conversation_id=conv.conversation_id,
                    user_id=conv.user_id,
                    retrieval_latency_ms=round(elapsed_ms, 3),
                    retrieved_keys=[r.memory.canonical_key for r in retrieved],
                    active_memory_keys=[m.canonical_key for m in active],
                    active_memories=[
                        {
                            "memory_id": m.memory_id,
                            "canonical_key": m.canonical_key,
                            "value": m.value,
                            "revision": m.revision,
                        }
                        for m in active
                    ],
                )
            )

        outcome_checks: dict[str, Any] = {}
        if expected_outcomes_path is not None:
            expected = json.loads(Path(expected_outcomes_path).read_text(encoding="utf-8"))
            outcome_checks = self._evaluate_expected(expected)

        return EvaluationReport(
            dataset_path=str(dataset_path),
            total_conversations=len(parsed.conversations),
            parse_errors=len(parsed.errors),
            steps=steps,
            latency_ms=latency_percentiles(latencies),
            outcome_checks=outcome_checks,
        )

    def _evaluate_expected(self, expected: dict[str, Any]) -> dict[str, Any]:
        results: dict[str, Any] = {}
        for user_id, spec in expected.get("users", {}).items():
            active = {m.canonical_key: m.value for m in self.repo.list_memories(user_id)}
            must_have = spec.get("must_have", {})
            must_not_have = spec.get("must_not_have", [])
            missing = {k: v for k, v in must_have.items() if active.get(k) != v}
            present_forbidden = [k for k in must_not_have if k in active]
            results[user_id] = {
                "passed": not missing and not present_forbidden,
                "missing_or_mismatched": missing,
                "forbidden_present": present_forbidden,
            }
        return results
