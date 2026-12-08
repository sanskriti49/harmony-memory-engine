"""Transactional SQLite persistence layer for user-scoped memories."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from app.memory.contracts import (
    MemoryCandidate,
    MemoryOperation,
    MemoryRecord,
    OperationResult,
    OperationType,
)


class RepositoryError(Exception):
    """Base exception for memory repository errors."""


class DuplicateKeyError(RepositoryError):
    """Raised when creating a memory with an existing (user_id, canonical_key)."""


class StaleRevisionError(RepositoryError):
    """Raised when an optimistic concurrency revision check fails."""


class MemoryNotFoundError(RepositoryError):
    """Raised when a target memory does not exist for the given user_id."""


_UNSET: Any = object()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _to_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _from_iso(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class SQLiteMemoryRepository:
    """SQLite-backed repository enforcing user isolation and optimistic concurrency."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            yield conn
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Provide an explicit ACID transaction with automatic rollback on error."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                yield conn
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def _init_schema(self) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    memory_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    canonical_key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    category TEXT NOT NULL,
                    sensitivity TEXT NOT NULL DEFAULT 'normal',
                    source_conversation_id TEXT,
                    source_message_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    expires_at TEXT,
                    embedding_json TEXT,
                    revision INTEGER NOT NULL DEFAULT 1,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    UNIQUE(user_id, canonical_key)
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_user ON memories(user_id);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_user_key ON memories(user_id, canonical_key);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_expires ON memories(expires_at);"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ingestion_checkpoints (
                    user_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    last_message_index INTEGER NOT NULL DEFAULT -1,
                    do_not_store INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, conversation_id)
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tombstones (
                    tombstone_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    key_hash TEXT NOT NULL,
                    source_conversation_id TEXT,
                    created_at TEXT NOT NULL,
                    UNIQUE(user_id, key_hash)
                );
                """
            )

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> MemoryRecord:
        embedding = (
            json.loads(row["embedding_json"])
            if row["embedding_json"] is not None
            else None
        )
        metadata = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
        expires_at = _from_iso(row["expires_at"]) if row["expires_at"] else None
        return MemoryRecord(
            memory_id=row["memory_id"],
            user_id=row["user_id"],
            canonical_key=row["canonical_key"],
            value=row["value"],
            category=row["category"],
            sensitivity=row["sensitivity"],
            source_conversation_id=row["source_conversation_id"],
            source_message_id=row["source_message_id"],
            created_at=_from_iso(row["created_at"]),
            updated_at=_from_iso(row["updated_at"]),
            expires_at=expires_at,
            embedding=embedding,
            revision=row["revision"],
            metadata=metadata,
        )

    def create_memory(
        self,
        user_id: str,
        candidate: MemoryCandidate,
        memory_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> MemoryRecord:
        """Insert a new user-scoped memory; raises DuplicateKeyError on key collision."""
        ts = _to_iso(now or _utc_now())
        mid = memory_id or str(uuid.uuid4())
        expires_iso = _to_iso(candidate.expires_at) if candidate.expires_at else None
        emb_json = (
            json.dumps(candidate.embedding) if candidate.embedding is not None else None
        )
        meta_json = json.dumps(candidate.metadata)

        try:
            with self.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO memories (
                        memory_id, user_id, canonical_key, value, category, sensitivity,
                        source_conversation_id, source_message_id, created_at, updated_at,
                        expires_at, embedding_json, revision, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?);
                    """,
                    (
                        mid,
                        user_id,
                        candidate.canonical_key,
                        candidate.value,
                        candidate.category,
                        candidate.sensitivity,
                        candidate.source_conversation_id,
                        candidate.source_message_id,
                        ts,
                        ts,
                        expires_iso,
                        emb_json,
                        meta_json,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise DuplicateKeyError(
                f"Memory with canonical_key='{candidate.canonical_key}' already exists for user '{user_id}'."
            ) from exc

        record = self.get_by_id(user_id, mid)
        assert record is not None
        return record

    def get_by_id(self, user_id: str, memory_id: str) -> Optional[MemoryRecord]:
        """Fetch a memory by ID, strictly scoped to user_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM memories WHERE user_id = ? AND memory_id = ?;",
                (user_id, memory_id),
            ).fetchone()
        return self._row_to_record(row) if row else None

    def get_by_key(self, user_id: str, canonical_key: str) -> Optional[MemoryRecord]:
        """Fetch a memory by canonical_key, strictly scoped to user_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM memories WHERE user_id = ? AND canonical_key = ?;",
                (user_id, canonical_key),
            ).fetchone()
        return self._row_to_record(row) if row else None

    def list_memories(
        self,
        user_id: str,
        include_expired: bool = False,
        now: Optional[datetime] = None,
    ) -> list[MemoryRecord]:
        """List memories belonging to user_id, optionally excluding expired records."""
        current_iso = _to_iso(now or _utc_now())
        with self._connect() as conn:
            if include_expired:
                rows = conn.execute(
                    "SELECT * FROM memories WHERE user_id = ? ORDER BY updated_at DESC;",
                    (user_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE user_id = ?
                      AND (expires_at IS NULL OR expires_at > ?)
                    ORDER BY updated_at DESC;
                    """,
                    (user_id, current_iso),
                ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_revision(self, user_id: str, memory_id: str) -> Optional[int]:
        """Return the current revision of a user's memory, or None if not found."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT revision FROM memories WHERE user_id = ? AND memory_id = ?;",
                (user_id, memory_id),
            ).fetchone()
        return int(row["revision"]) if row else None

    def update_memory(
        self,
        user_id: str,
        memory_id: str,
        expected_revision: int,
        *,
        value: Any = _UNSET,
        category: Any = _UNSET,
        sensitivity: Any = _UNSET,
        expires_at: Any = _UNSET,
        embedding: Any = _UNSET,
        metadata: Any = _UNSET,
        now: Optional[datetime] = None,
    ) -> MemoryRecord:
        """Conditionally update a memory if user_id and expected_revision match."""
        ts = _to_iso(now or _utc_now())
        with self.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM memories WHERE user_id = ? AND memory_id = ?;",
                (user_id, memory_id),
            ).fetchone()
            if existing is None:
                raise MemoryNotFoundError(
                    f"Memory '{memory_id}' not found for user '{user_id}'."
                )
            if int(existing["revision"]) != expected_revision:
                raise StaleRevisionError(
                    f"Expected revision {expected_revision}, found {existing['revision']}."
                )

            new_value = existing["value"] if value is _UNSET else value
            new_category = existing["category"] if category is _UNSET else category
            new_sensitivity = (
                existing["sensitivity"] if sensitivity is _UNSET else sensitivity
            )
            new_expires = (
                existing["expires_at"]
                if expires_at is _UNSET
                else (_to_iso(expires_at) if expires_at is not None else None)
            )
            new_emb = (
                existing["embedding_json"]
                if embedding is _UNSET
                else (json.dumps(embedding) if embedding is not None else None)
            )
            new_meta = (
                existing["metadata_json"]
                if metadata is _UNSET
                else json.dumps(metadata)
            )

            cursor = conn.execute(
                """
                UPDATE memories
                SET value = ?, category = ?, sensitivity = ?, expires_at = ?,
                    embedding_json = ?, metadata_json = ?, updated_at = ?,
                    revision = revision + 1
                WHERE user_id = ? AND memory_id = ? AND revision = ?;
                """,
                (
                    new_value,
                    new_category,
                    new_sensitivity,
                    new_expires,
                    new_emb,
                    new_meta,
                    ts,
                    user_id,
                    memory_id,
                    expected_revision,
                ),
            )
            if cursor.rowcount != 1:
                raise StaleRevisionError("Concurrent modification detected.")

        updated = self.get_by_id(user_id, memory_id)
        assert updated is not None
        return updated

    def delete_memory(
        self,
        user_id: str,
        memory_id: str,
        expected_revision: Optional[int] = None,
    ) -> bool:
        """Delete a single memory scoped to user_id, optionally checking revision."""
        with self.transaction() as conn:
            if expected_revision is not None:
                existing = conn.execute(
                    "SELECT revision FROM memories WHERE user_id = ? AND memory_id = ?;",
                    (user_id, memory_id),
                ).fetchone()
                if existing is None:
                    return False
                if int(existing["revision"]) != expected_revision:
                    raise StaleRevisionError(
                        f"Expected revision {expected_revision}, found {existing['revision']}."
                    )
                cursor = conn.execute(
                    "DELETE FROM memories WHERE user_id = ? AND memory_id = ? AND revision = ?;",
                    (user_id, memory_id, expected_revision),
                )
            else:
                cursor = conn.execute(
                    "DELETE FROM memories WHERE user_id = ? AND memory_id = ?;",
                    (user_id, memory_id),
                )
            return cursor.rowcount > 0

    def delete_user_memories(self, user_id: str) -> int:
        """Bulk-delete all memories belonging to user_id. Returns deleted count."""
        with self.transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM memories WHERE user_id = ?;",
                (user_id,),
            )
            return cursor.rowcount

    def purge_expired(
        self,
        user_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> int:
        """Delete expired memories, optionally scoped to a single user_id."""
        current_iso = _to_iso(now or _utc_now())
        with self.transaction() as conn:
            if user_id is not None:
                cursor = conn.execute(
                    "DELETE FROM memories WHERE user_id = ? AND expires_at IS NOT NULL AND expires_at <= ?;",
                    (user_id, current_iso),
                )
            else:
                cursor = conn.execute(
                    "DELETE FROM memories WHERE expires_at IS NOT NULL AND expires_at <= ?;",
                    (current_iso,),
                )
            return cursor.rowcount

    def execute_operation(self, op: MemoryOperation) -> OperationResult:
        """Execute a validated MemoryOperation transactionally."""
        try:
            if op.operation == OperationType.ADD:
                if op.candidate is None:
                    return OperationResult(
                        success=False,
                        operation=op.operation,
                        error="ADD requires a candidate.",
                    )
                rec = self.create_memory(op.user_id, op.candidate)
                return OperationResult(
                    success=True,
                    operation=op.operation,
                    memory_id=rec.memory_id,
                    revision=rec.revision,
                    record=rec,
                )

            if op.operation in (OperationType.UPDATE, OperationType.MERGE):
                if op.target_memory_id is None or op.expected_revision is None or op.candidate is None:
                    return OperationResult(
                        success=False,
                        operation=op.operation,
                        error=f"{op.operation.value} requires target_memory_id, expected_revision, and candidate.",
                    )
                rec = self.update_memory(
                    op.user_id,
                    op.target_memory_id,
                    op.expected_revision,
                    value=op.candidate.value,
                    category=op.candidate.category,
                    sensitivity=op.candidate.sensitivity,
                    expires_at=op.candidate.expires_at,
                    embedding=op.candidate.embedding,
                    metadata=op.candidate.metadata,
                )
                return OperationResult(
                    success=True,
                    operation=op.operation,
                    memory_id=rec.memory_id,
                    revision=rec.revision,
                    record=rec,
                )

            if op.operation == OperationType.DELETE:
                if op.target_memory_id is None:
                    return OperationResult(
                        success=False,
                        operation=op.operation,
                        error="DELETE requires target_memory_id.",
                    )
                deleted = self.delete_memory(
                    op.user_id, op.target_memory_id, op.expected_revision
                )
                return OperationResult(
                    success=deleted,
                    operation=op.operation,
                    memory_id=op.target_memory_id,
                    error=None if deleted else "Memory not found.",
                )

            return OperationResult(success=True, operation=op.operation)
        except RepositoryError as exc:
            return OperationResult(
                success=False,
                operation=op.operation,
                memory_id=op.target_memory_id,
                error=str(exc),
            )

    # --- Ingestion checkpoints & tombstones ---

    def get_checkpoint(self, user_id: str, conversation_id: str) -> Optional[dict[str, Any]]:
        """Return checkpoint state for (user_id, conversation_id), if any."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT last_message_index, do_not_store, updated_at
                FROM ingestion_checkpoints
                WHERE user_id = ? AND conversation_id = ?;
                """,
                (user_id, conversation_id),
            ).fetchone()
        if row is None:
            return None
        return {
            "last_message_index": int(row["last_message_index"]),
            "do_not_store": bool(row["do_not_store"]),
            "updated_at": _from_iso(row["updated_at"]),
        }

    def upsert_checkpoint(
        self,
        user_id: str,
        conversation_id: str,
        last_message_index: int,
        do_not_store: bool = False,
    ) -> None:
        """Record idempotent processing progress for a conversation."""
        ts = _to_iso(_utc_now())
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO ingestion_checkpoints (user_id, conversation_id, last_message_index, do_not_store, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id, conversation_id) DO UPDATE SET
                    last_message_index = MAX(ingestion_checkpoints.last_message_index, excluded.last_message_index),
                    do_not_store = MAX(ingestion_checkpoints.do_not_store, excluded.do_not_store),
                    updated_at = excluded.updated_at;
                """,
                (user_id, conversation_id, last_message_index, int(do_not_store), ts),
            )

    @staticmethod
    def hash_canonical_key(canonical_key: str) -> str:
        return hashlib.sha256(canonical_key.strip().lower().encode("utf-8")).hexdigest()

    def add_tombstone(
        self,
        user_id: str,
        canonical_key: str,
        source_conversation_id: Optional[str] = None,
    ) -> None:
        """Store a one-way hash of a deleted key to prevent resurrection."""
        key_hash = self.hash_canonical_key(canonical_key)
        ts = _to_iso(_utc_now())
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO tombstones (tombstone_id, user_id, key_hash, source_conversation_id, created_at)
                VALUES (?, ?, ?, ?, ?);
                """,
                (str(uuid.uuid4()), user_id, key_hash, source_conversation_id, ts),
            )

    def has_tombstone(self, user_id: str, canonical_key: str) -> bool:
        """Check whether a canonical_key has been tombstoned for user_id."""
        key_hash = self.hash_canonical_key(canonical_key)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM tombstones WHERE user_id = ? AND key_hash = ?;",
                (user_id, key_hash),
            ).fetchone()
        return row is not None
