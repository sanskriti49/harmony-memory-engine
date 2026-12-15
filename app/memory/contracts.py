"""Typed memory operation and repository data contracts."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class OperationType(str, Enum):

    ADD = "ADD"
    UPDATE = "UPDATE"
    MERGE = "MERGE"
    DELETE = "DELETE"
    NO_OP = "NO_OP"
    CLARIFY = "CLARIFY"


class MemoryRecord(BaseModel):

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
    source_observed_at: Optional[datetime] = None
    source_message_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemoryOperation(BaseModel):

    operation: OperationType
    user_id: str
    target_memory_id: Optional[str] = None
    expected_revision: Optional[int] = Field(default=None, ge=1)
    candidate: Optional[MemoryCandidate] = None
    reason: Optional[str] = None


class RetrievalResult(BaseModel):

    memory: MemoryRecord
    score: float = 0.0


class OperationResult(BaseModel):

    success: bool
    operation: OperationType
    memory_id: Optional[str] = None
    revision: Optional[int] = None
    error: Optional[str] = None
    record: Optional[MemoryRecord] = None
