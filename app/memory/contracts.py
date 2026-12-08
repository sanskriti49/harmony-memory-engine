"""Shared typed contracts for the Harmony memory engine.

Invariant boundaries:
- Repository-guaranteed invariants:
  * Strict user_id isolation on every read, update, and delete.
  * Optimistic concurrency control via monotonic `revision` checks.
  * Transactional atomicity for single and conditional mutations.
  * Unique `(user_id, canonical_key)` enforcement for active memories.
  * Idempotent ingestion checkpoints keyed by `(user_id, conversation_id)`.
- Intelligence & policy-layer invariants (app/memory/*):
  * Semantic deduplication, conflict resolution, and operation selection.
  * Sensitive-information classification and legal/privacy policy enforcement.
  * Natural-language deletion target resolution and clarification prompts.
  * Relevance ranking and anti-creepiness filtering.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class OperationType(str, Enum):
    """Supported memory lifecycle operations."""

    ADD = "ADD"
    UPDATE = "UPDATE"
    MERGE = "MERGE"
    DELETE = "DELETE"
    NO_OP = "NO_OP"
    CLARIFY = "CLARIFY"


class MemoryRecord(BaseModel):
    """Persisted user-scoped memory record."""

    memory_id: str
    user_id: str
    canonical_key: str
    value: str
    category: str = "fact"
    sensitivity: str = "normal"
    source_conversation_id: Optional[str] = None
    source_message_id: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    expires_at: Optional[datetime] = None
    embedding: Optional[list[float]] = None
    aux_embedding: Optional[list[float]] = None
    source_observed_at: Optional[datetime] = None
    revision: int = Field(default=1, ge=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemoryCandidate(BaseModel):
    """Unpersisted candidate memory produced by extraction."""

    canonical_key: str
    value: str
    category: str = "fact"
    sensitivity: str = "normal"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source_conversation_id: Optional[str] = None
    source_message_id: Optional[str] = None
    expires_at: Optional[datetime] = None
    embedding: Optional[list[float]] = None
    aux_embedding: Optional[list[float]] = None
    # When the user-authored source message was observed. Used to order writes
    # against deletions and newer state (stale-write / resurrection protection).
    source_observed_at: Optional[datetime] = None
    # Every user-authored message id that contributed to this memory.
    source_message_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemoryOperation(BaseModel):
    """Validated operation to be executed against the memory repository."""

    operation: OperationType
    user_id: str
    target_memory_id: Optional[str] = None
    expected_revision: Optional[int] = Field(default=None, ge=1)
    candidate: Optional[MemoryCandidate] = None
    reason: Optional[str] = None


class RetrievalResult(BaseModel):
    """A retrieved memory paired with its relevance score."""

    memory: MemoryRecord
    score: float = 0.0


class OperationResult(BaseModel):
    """Outcome of executing a MemoryOperation."""

    success: bool
    operation: OperationType
    memory_id: Optional[str] = None
    revision: Optional[int] = None
    error: Optional[str] = None
    record: Optional[MemoryRecord] = None
