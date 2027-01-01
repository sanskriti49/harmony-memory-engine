"""Transactional SQLite persistence layer for user-scoped memories."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import struct
import threading
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

from app.memory.contracts import (
    MemoryCandidate,
    MemoryOperation,
    MemoryRecord,
    OperationResult,
    OperationType,
)
from app.memory.privacy import check_persistable, lexicon_categories
from app.memory.text import content_stems, overlap


_SOURCE_REFERENCE = re.compile(
    r"(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|t_[0-9a-f]{12}:m[0-9]+)", re.I,
)


class RepositoryError(Exception):
    pass


class DuplicateKeyError(RepositoryError):
    pass


class StaleRevisionError(RepositoryError):
    pass


class MemoryNotFoundError(RepositoryError):
    pass


class WriteRejectedError(RepositoryError):

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


_UNSET: Any = object()
MAX_DEVICES = 10  # per profile

REDACTED_PLACEHOLDER = "[removed at user request]"
VOLATILE_PLACEHOLDER = "[conversation text is temporary]"  # the text, if any, is only in process memory
TRANSCRIPT_CACHE_LIMIT = 2048
REPEATS_IT = 0.6  # how much of what a forgotten memory is about a saved message has to mention to go with it
_VERBS = re.compile(r"\b(?:loves?|likes?|enjoys?|hates?|dislikes?|works?|lives?|wants?|called|names?|favou?rite)\b", re.I)  # "You like tea" repeats "Loves tea"
_SAVED = "redacted = 0 AND content <> ?"  # the ? is VOLATILE_PLACEHOLDER

_EXTRA_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS threads (
        thread_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        created_at TEXT NOT NULL,
        do_not_store INTEGER NOT NULL DEFAULT 0
    )""",
    "CREATE INDEX IF NOT EXISTS idx_threads_user ON threads(user_id)",
    """CREATE TABLE IF NOT EXISTS messages (
        message_id TEXT PRIMARY KEY,
        thread_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        idx INTEGER NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        observed_at TEXT NOT NULL,
        no_store INTEGER NOT NULL DEFAULT 0,
        redacted INTEGER NOT NULL DEFAULT 0,
        UNIQUE(thread_id, idx)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_messages_user ON messages(user_id)",
    """CREATE TABLE IF NOT EXISTS suppressed_sources (
        user_id TEXT NOT NULL,
        message_id TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (user_id, message_id)
    )""",
    """CREATE TABLE IF NOT EXISTS user_watermarks (
        user_id TEXT PRIMARY KEY,
        forget_all_before TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS extraction_jobs (
        job_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        thread_id TEXT NOT NULL,
        message_id TEXT NOT NULL,
        status TEXT NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 0,
        error TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        UNIQUE(user_id, message_id)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_extraction_jobs_status ON extraction_jobs(status, created_at)",
    """CREATE TABLE IF NOT EXISTS traces (
        trace_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        thread_id TEXT,
        created_at TEXT NOT NULL,
        payload_json TEXT NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_traces_user ON traces(user_id)",
    """CREATE TABLE IF NOT EXISTS tasks (
        task_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        title TEXT NOT NULL,
        due_on TEXT,
        status TEXT NOT NULL DEFAULT 'open',
        source_thread_id TEXT,
        created_at TEXT NOT NULL,
        completed_at TEXT,
        repeats TEXT,
        repeats_from TEXT,
        due_time TEXT,
        settled_until TEXT,
        snoozed_until TEXT
    )""",
    "CREATE INDEX IF NOT EXISTS idx_tasks_user ON tasks(user_id, status)",
    """CREATE TABLE IF NOT EXISTS push_devices (
        user_id TEXT NOT NULL,
        endpoint TEXT NOT NULL,
        p256dh TEXT NOT NULL,
        auth TEXT NOT NULL,
        zone TEXT NOT NULL,
        site TEXT NOT NULL,
        created_at TEXT NOT NULL,
        seen_at TEXT NOT NULL,
        PRIMARY KEY (user_id, endpoint)
    )""",
    """CREATE TABLE IF NOT EXISTS server_secrets (
        name TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS user_preferences (
        user_id TEXT PRIMARY KEY,
        payload_json TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS dismissed_suggestions (
        user_id TEXT NOT NULL,
        fingerprint TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (user_id, fingerprint)
    )""",
    """CREATE TABLE IF NOT EXISTS memory_versions (
        memory_id TEXT NOT NULL,
        revision INTEGER NOT NULL,
        value TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (memory_id, revision)
    )""",
    # Triggers cover every write path, so forgetting a memory always erases its earlier wording too.
    """CREATE TRIGGER IF NOT EXISTS keep_memory_version AFTER UPDATE OF value ON memories
       WHEN OLD.value <> NEW.value
       BEGIN
           INSERT OR REPLACE INTO memory_versions (memory_id, revision, value, updated_at)
           VALUES (OLD.memory_id, OLD.revision, OLD.value, OLD.updated_at);
       END""",
    """CREATE TRIGGER IF NOT EXISTS erase_memory_versions AFTER DELETE ON memories
       BEGIN
           DELETE FROM memory_versions WHERE memory_id = OLD.memory_id;
       END""",
]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _to_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _to_iso_us(dt: datetime) -> str:
    """Fixed-width ISO timestamp so lexical order equals chronological order."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _from_iso(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _encode_vector(values: list[float] | None) -> bytes | None:
    return struct.pack(f"<{len(values)}d", *values) if values is not None else None


def _decode_vector(raw: str | bytes | None) -> list[float] | None:
    if isinstance(raw, bytes):
        return list(struct.unpack(f"<{len(raw) // 8}d", raw))
    return json.loads(raw) if raw is not None else None


class SQLiteMemoryRepository:
    """SQLite-backed repository enforcing user isolation and optimistic concurrency.

    Chat text stays in process memory. It is also written to messages.content for people who chose to
    save their chats, except in private chats and where it touches on something Harmony never saves.
    """

    _FOLD = "fold({})"  # SQL that lowers case in any language

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._transcript: OrderedDict[str, tuple[str, str, datetime, str]] = OrderedDict()
        self._transcript_lock = threading.Lock()
        self.reminders_changed: Callable[[], None] = lambda: None  # told when a reminder may now be due sooner
        self._thread_labels: dict[str, dict[str, Any]] = {}  # names and pins of chats that aren't saved
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def close(self) -> None:
        """Nothing stays open between calls."""

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout = 10000;")
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA secure_delete = ON;")
            conn.create_function("fold", 1, lambda text: text and text.casefold(), deterministic=True)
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
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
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
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(tombstones);").fetchall()}
            if cols and "deleted_at" not in cols:
                conn.execute("DROP TABLE tombstones;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tombstones (
                    tombstone_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    key_hash TEXT NOT NULL,
                    source_conversation_id TEXT,
                    deleted_at TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tomb_user_key ON tombstones(user_id, key_hash);"
            )
            mcols = {r["name"] for r in conn.execute("PRAGMA table_info(memories);").fetchall()}
            if "source_observed_at" not in mcols:
                conn.execute("ALTER TABLE memories ADD COLUMN source_observed_at TEXT;")
            if "aux_embedding_json" not in mcols:
                conn.execute("ALTER TABLE memories ADD COLUMN aux_embedding_json TEXT;")
            for stmt in _EXTRA_SCHEMA:
                conn.execute(stmt)
            tcols = {r["name"] for r in conn.execute("PRAGMA table_info(threads);")}
            if "guest" not in tcols:
                conn.execute("ALTER TABLE threads ADD COLUMN guest INTEGER NOT NULL DEFAULT 0")
            if "title" not in tcols:
                conn.execute("ALTER TABLE threads ADD COLUMN title TEXT")
                conn.execute("ALTER TABLE threads ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
            if "repeats" not in {r["name"] for r in conn.execute("PRAGMA table_info(tasks);")}:
                conn.execute("ALTER TABLE tasks ADD COLUMN repeats TEXT")
                conn.execute("ALTER TABLE tasks ADD COLUMN repeats_from TEXT")
            if "due_time" not in {r["name"] for r in conn.execute("PRAGMA table_info(tasks);")}:
                for column in ("due_time", "settled_until", "snoozed_until"):
                    conn.execute(f"ALTER TABLE tasks ADD COLUMN {column} TEXT")
            jcols = {r["name"] for r in conn.execute("PRAGMA table_info(extraction_jobs);")}
            if "result_json" not in jcols:
                conn.execute("ALTER TABLE extraction_jobs ADD COLUMN result_json TEXT")
            wcols = {r["name"] for r in conn.execute("PRAGMA table_info(user_watermarks);")}
            if "history_before" not in wcols:
                conn.execute("ALTER TABLE user_watermarks ADD COLUMN history_before TEXT")
                conn.execute("UPDATE messages SET content = ?, redacted = 1, no_store = 1",
                             (VOLATILE_PLACEHOLDER,))
                conn.execute("DELETE FROM traces")
                conn.execute("UPDATE extraction_jobs SET status = 'failed', error = 'source_unavailable' "
                             "WHERE status IN ('pending','running','failed')")
                for row in conn.execute("SELECT * FROM memories").fetchall():
                    if not self._persistable_record(self._row_to_record(row)):
                        conn.execute("DELETE FROM memories WHERE memory_id = ?", (row["memory_id"],))
            if conn.execute("PRAGMA user_version").fetchone()[0] == 0:
                for row in conn.execute(
                    """SELECT memory_id, embedding_json, aux_embedding_json FROM memories
                       WHERE typeof(embedding_json) = 'text' OR typeof(aux_embedding_json) = 'text'"""
                ).fetchall():
                    conn.execute(
                        "UPDATE memories SET embedding_json = ?, aux_embedding_json = ? WHERE memory_id = ?",
                        (_encode_vector(_decode_vector(row["embedding_json"])),
                         _encode_vector(_decode_vector(row["aux_embedding_json"])), row["memory_id"]),
                    )
                conn.execute("PRAGMA user_version = 1")
            if conn.execute("PRAGMA user_version").fetchone()[0] == 1:
                for row in conn.execute("SELECT * FROM memories"):
                    if not self._persistable_record(self._row_to_record(row)):
                        conn.execute("DELETE FROM memories WHERE memory_id = ?", (row["memory_id"],))
                conn.execute("PRAGMA user_version = 2")

    @staticmethod
    def _persistable(key: str, value: str, category: str, sensitivity: str, metadata: dict) -> bool:
        fields = [key, value, category]
        provenance = metadata.get("provenance")
        if isinstance(provenance, list):
            metadata = dict(metadata, provenance=[
                mid for mid in provenance if not (isinstance(mid, str) and _SOURCE_REFERENCE.fullmatch(mid))
            ])
        pending = [metadata]
        while pending:
            item = pending.pop()
            if isinstance(item, dict):
                pending.extend(item.keys())
                pending.extend(item.values())
            elif isinstance(item, (list, tuple)):
                pending.extend(item)
            elif isinstance(item, str):
                fields.append(item)
        return sensitivity == "normal" and check_persistable(fields).allowed

    @classmethod
    def _persistable_record(cls, record: MemoryRecord) -> bool:
        return cls._persistable(record.canonical_key, record.value, record.category,
                                record.sensitivity, record.metadata)

    @classmethod
    def _require_persistable(cls, key: str, value: str, category: str, sensitivity: str, metadata: dict) -> None:
        if not cls._persistable(key, value, category, sensitivity, metadata):
            raise WriteRejectedError("policy_rejected")

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> MemoryRecord:
        embedding = _decode_vector(row["embedding_json"])
        metadata = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
        expires_at = _from_iso(row["expires_at"]) if row["expires_at"] else None
        keys = row.keys()
        aux = (
            _decode_vector(row["aux_embedding_json"])
            if "aux_embedding_json" in keys
            else None
        )
        observed = (
            _from_iso(row["source_observed_at"])
            if "source_observed_at" in keys and row["source_observed_at"]
            else None
        )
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
            aux_embedding=aux,
            source_observed_at=observed,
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
        try:
            with self.transaction() as conn:
                self._insert_memory(conn, user_id, candidate, mid, ts)
        except sqlite3.IntegrityError as exc:
            raise DuplicateKeyError(
                "The memory slot already exists."
            ) from exc

        record = self.get_by_id(user_id, mid)
        assert record is not None
        return record

    @staticmethod
    def _candidate_metadata(candidate: MemoryCandidate) -> dict[str, Any]:
        meta = dict(candidate.metadata)
        sources = list(dict.fromkeys(
            candidate.source_message_ids
            + ([candidate.source_message_id] if candidate.source_message_id else [])
        ))
        if sources:
            meta["provenance"] = sources
        return meta

    def _insert_memory(
        self,
        conn: sqlite3.Connection,
        user_id: str,
        candidate: MemoryCandidate,
        memory_id: str,
        ts: str,
    ) -> None:
        metadata = self._candidate_metadata(candidate)
        self._require_persistable(candidate.canonical_key, candidate.value, candidate.category,
                                  candidate.sensitivity, metadata)
        conn.execute(
            """
            INSERT INTO memories (
                memory_id, user_id, canonical_key, value, category, sensitivity,
                source_conversation_id, source_message_id, created_at, updated_at,
                expires_at, embedding_json, revision, metadata_json,
                source_observed_at, aux_embedding_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?);
            """,
            (
                memory_id,
                user_id,
                candidate.canonical_key,
                candidate.value,
                candidate.category,
                candidate.sensitivity,
                candidate.source_conversation_id,
                candidate.source_message_id,
                ts,
                ts,
                _to_iso(candidate.expires_at) if candidate.expires_at else None,
                _encode_vector(candidate.embedding),
                json.dumps(metadata),
                _to_iso_us(candidate.source_observed_at) if candidate.source_observed_at else None,
                _encode_vector(candidate.aux_embedding),
            ),
        )

    def get_by_id(self, user_id: str, memory_id: str) -> Optional[MemoryRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM memories WHERE user_id = ? AND memory_id = ?;",
                (user_id, memory_id),
            ).fetchone()
        return self._row_to_record(row) if row else None

    def get_by_key(self, user_id: str, canonical_key: str) -> Optional[MemoryRecord]:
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
        current_iso = _to_iso_us(now or _utc_now())
        with self._connect() as conn:
            if include_expired:
                rows = self._memory_rows(
                    conn, "WHERE user_id = ? AND sensitivity = 'normal' ORDER BY updated_at DESC", (user_id,))
            else:
                rows = self._memory_rows(
                    conn,
                    """WHERE user_id = ? AND sensitivity = 'normal'
                      AND (expires_at IS NULL OR expires_at > ?)
                      AND (source_observed_at IS NULL OR source_observed_at <= ?)
                    ORDER BY updated_at DESC""",
                    (user_id, current_iso, current_iso))
        return [self._row_to_record(r) for r in rows]

    def _memory_rows(self, conn: Any, which: str, params: tuple) -> list[Any]:
        """One user's rows. `params` starts with the user id."""
        return conn.execute(f"SELECT * FROM memories {which}", params).fetchall()

    def get_revision(self, user_id: str, memory_id: str) -> Optional[int]:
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
        aux_embedding: Any = _UNSET,
        source_observed_at: Any = _UNSET,
        now: Optional[datetime] = None,
    ) -> MemoryRecord:
        """Conditionally update a memory if user_id and expected_revision match."""
        with self.transaction() as conn:
            self._update_in_tx(
                conn, user_id, memory_id, expected_revision,
                value=value, category=category, sensitivity=sensitivity,
                expires_at=expires_at, embedding=embedding, metadata=metadata,
                aux_embedding=aux_embedding, source_observed_at=source_observed_at,
                now=now,
            )
        updated = self.get_by_id(user_id, memory_id)
        assert updated is not None
        return updated

    def _update_in_tx(
        self,
        conn: sqlite3.Connection,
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
        aux_embedding: Any = _UNSET,
        source_observed_at: Any = _UNSET,
        now: Optional[datetime] = None,
    ) -> None:
        ts = _to_iso(now or _utc_now())
        if True:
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
                else _encode_vector(embedding)
            )
            new_meta = (
                existing["metadata_json"]
                if metadata is _UNSET
                else json.dumps(metadata)
            )
            new_aux = (
                existing["aux_embedding_json"]
                if aux_embedding is _UNSET
                else _encode_vector(aux_embedding)
            )
            new_observed = (
                existing["source_observed_at"]
                if source_observed_at is _UNSET or source_observed_at is None
                else _to_iso_us(source_observed_at)
            )
            self._require_persistable(existing["canonical_key"], new_value, new_category,
                                      new_sensitivity, json.loads(new_meta))
            if value is not _UNSET and new_value != existing["value"] and embedding is _UNSET:
                new_emb = None
            if metadata is not _UNSET and aux_embedding is _UNSET:
                old_scope = json.loads(existing["metadata_json"] or "{}").get("applies_when")
                if old_scope != metadata.get("applies_when"):
                    new_aux = None

            cursor = conn.execute(
                """
                UPDATE memories
                SET value = ?, category = ?, sensitivity = ?, expires_at = ?,
                    embedding_json = ?, metadata_json = ?, updated_at = ?,
                    aux_embedding_json = ?, source_observed_at = ?,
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
                    new_aux,
                    new_observed,
                    user_id,
                    memory_id,
                    expected_revision,
                ),
            )
            if cursor.rowcount != 1:
                raise StaleRevisionError("Concurrent modification detected.")

    def delete_memory(
        self,
        user_id: str,
        memory_id: str,
        expected_revision: Optional[int] = None,
    ) -> bool:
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
                    aux_embedding=op.candidate.aux_embedding,
                    metadata=self._candidate_metadata(op.candidate),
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

    def get_checkpoint(self, user_id: str, conversation_id: str) -> Optional[dict[str, Any]]:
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
        ts = _to_iso(_utc_now())
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO ingestion_checkpoints (user_id, conversation_id, last_message_index, do_not_store, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id, conversation_id) DO UPDATE SET
                    last_message_index = CASE WHEN excluded.last_message_index > ingestion_checkpoints.last_message_index
                        THEN excluded.last_message_index ELSE ingestion_checkpoints.last_message_index END,
                    do_not_store = CASE WHEN excluded.do_not_store > ingestion_checkpoints.do_not_store
                        THEN excluded.do_not_store ELSE ingestion_checkpoints.do_not_store END,
                    updated_at = excluded.updated_at;
                """,
                (user_id, conversation_id, last_message_index, int(do_not_store), ts),
            )

    @staticmethod
    def hash_canonical_key(canonical_key: str) -> str:
        return hashlib.sha256(canonical_key.strip().lower().encode("utf-8")).hexdigest()

    def _add_tombstone_tx(
        self,
        conn: sqlite3.Connection,
        user_id: str,
        canonical_key: str,
        deleted_at: datetime,
        source_conversation_id: Optional[str] = None,
    ) -> None:
        conn.execute(
            """
            INSERT INTO tombstones (tombstone_id, user_id, key_hash, source_conversation_id, deleted_at, created_at)
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            (
                str(uuid.uuid4()),
                user_id,
                self.hash_canonical_key(canonical_key),
                source_conversation_id,
                _to_iso_us(deleted_at),
                _to_iso(_utc_now()),
            ),
        )

    def add_tombstone(
        self,
        user_id: str,
        canonical_key: str,
        source_conversation_id: Optional[str] = None,
        deleted_at: Optional[datetime] = None,
    ) -> None:
        """Record that a key was deleted at `deleted_at` (only a one-way hash is stored)."""
        with self.transaction() as conn:
            self._add_tombstone_tx(
                conn, user_id, canonical_key, deleted_at or _utc_now(), source_conversation_id
            )

    def has_tombstone(
        self, user_id: str, canonical_key: str, as_of: Optional[datetime] = None
    ) -> bool:
        """True if the key was deleted at or after `as_of` (any time when as_of is None).

        A write sourced *before* the deletion is stale and must be refused; a
        deliberate new disclosure observed after the deletion is allowed.
        """
        with self._connect() as conn:
            return self._tombstoned_tx(conn, user_id, canonical_key, as_of)

    def _tombstoned_tx(
        self,
        conn: sqlite3.Connection,
        user_id: str,
        canonical_key: str,
        as_of: Optional[datetime],
    ) -> bool:
        key_hash = self.hash_canonical_key(canonical_key)
        if as_of is None:
            row = conn.execute(
                "SELECT 1 FROM tombstones WHERE user_id = ? AND key_hash = ?;",
                (user_id, key_hash),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT 1 FROM tombstones WHERE user_id = ? AND key_hash = ? AND deleted_at >= ?;",
                (user_id, key_hash, _to_iso_us(as_of)),
            ).fetchone()
        return row is not None

    def ensure_thread(self, user_id: str, thread_id: str, now: Optional[datetime] = None) -> None:
        """Create a thread owned by user_id, or verify ownership. Raises on cross-user use."""
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT user_id FROM threads WHERE thread_id = ?;", (thread_id,)
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO threads (thread_id, user_id, created_at) VALUES (?, ?, ?);",
                    (thread_id, user_id, _to_iso(now or _utc_now())),
                )
            elif row["user_id"] != user_id:
                raise MemoryNotFoundError(f"Thread '{thread_id}' not found for user '{user_id}'.")

    def thread_owner(self, thread_id: str) -> Optional[str]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT user_id FROM threads WHERE thread_id = ?;", (thread_id,)
            ).fetchone()
        return row["user_id"] if row else None

    def list_threads(self, user_id: str) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT thread_id FROM threads WHERE user_id = ? ORDER BY created_at;", (user_id,)
            ).fetchall()
        return [r["thread_id"] for r in rows]

    def set_thread_do_not_store(self, user_id: str, thread_id: str,
                                requested_at: datetime | None = None) -> int:
        at = requested_at or _utc_now()
        repeats = self._saved_repeats(user_id, learned_in=thread_id)
        with self.transaction() as conn:
            conn.execute(
                "UPDATE threads SET do_not_store = 1 WHERE user_id = ? AND thread_id = ?;",
                (user_id, thread_id),
            )
            conn.execute(
                "UPDATE messages SET content = ?, no_store = 1, redacted = 1 WHERE user_id = ? AND thread_id = ?",
                (REDACTED_PLACEHOLDER, user_id, thread_id),
            )
            conn.execute(
                """UPDATE extraction_jobs SET status = 'cancelled' WHERE user_id = ? AND thread_id = ?
                   AND status IN ('pending', 'running', 'failed')""",
                (user_id, thread_id),
            )
            said_here = {row["message_id"] for row in conn.execute(
                "SELECT message_id FROM messages WHERE user_id = ? AND thread_id = ?", (user_id, thread_id))}
            ids = [row["memory_id"] for row in conn.execute(
                "SELECT memory_id, source_conversation_id, metadata_json FROM memories WHERE user_id = ?", (user_id,)).fetchall()
                if row["source_conversation_id"] == thread_id
                or any(isinstance(s, str) and s in said_here for s in json.loads(row["metadata_json"] or "{}").get("provenance") or [])]
            deleted = self._forget_memories_tx(conn, user_id, ids, at)
            conn.execute("DELETE FROM tasks WHERE user_id = ? AND source_thread_id = ?", (user_id, thread_id))
            if deleted:
                self._retire_history_tx(conn, user_id, at, threads={thread_id}, messages=repeats)
            self._tidy_labels_tx(conn, user_id)
        if deleted:
            self._drop_transcript(user_id, before=at)
        self._drop_transcript(user_id, thread_id=thread_id)
        return len(deleted)

    def thread_is_guest(self, user_id: str, thread_id: str) -> bool:
        with self._connect() as conn:
            return conn.execute(
                "SELECT 1 FROM threads WHERE thread_id = ? AND user_id = ? AND guest = 1",
                (thread_id, user_id),
            ).fetchone() is not None

    def set_thread_guest(self, user_id: str, thread_id: str) -> None:
        with self.transaction() as conn:
            conn.execute("UPDATE threads SET guest = 1 WHERE user_id = ? AND thread_id = ?", (user_id, thread_id))
            self._erase_saved_tx(conn, user_id, thread_id)
        self._drop_transcript(user_id, thread_id=thread_id)

    def thread_do_not_store(self, user_id: str, thread_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT do_not_store FROM threads WHERE user_id = ? AND thread_id = ?;",
                (user_id, thread_id),
            ).fetchone()
        return bool(row["do_not_store"]) if row else False

    def thread_memory_state(self, user_id: str, thread_id: str) -> tuple[bool, bool]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT guest, do_not_store FROM threads WHERE thread_id = ? AND user_id = ?",
                (thread_id, user_id),
            ).fetchone()
        if row is None:
            raise MemoryNotFoundError("thread not found")
        return bool(row["guest"]), bool(row["do_not_store"])

    def append_message(
        self,
        user_id: str,
        thread_id: str,
        role: str,
        content: str,
        observed_at: datetime,
        message_id: Optional[str] = None,
        idx: Optional[int] = None,
    ) -> dict[str, Any]:
        """Persist message identity and order. The text is written too only if this person saves their chats."""
        observed_iso = _to_iso_us(observed_at)
        with self.transaction() as conn:
            owner = conn.execute(
                """SELECT t.user_id, t.guest, t.do_not_store, p.payload_json FROM threads t
                   LEFT JOIN user_preferences p ON p.user_id = t.user_id WHERE t.thread_id = ?""", (thread_id,)
            ).fetchone()
            if owner is None or owner["user_id"] != user_id:
                raise MemoryNotFoundError(f"Thread '{thread_id}' not found for user '{user_id}'.")
            if message_id is not None:
                existing = conn.execute(
                    "SELECT * FROM messages WHERE message_id = ?;", (message_id,)
                ).fetchone()
                if existing is not None:
                    if existing["user_id"] != user_id or existing["thread_id"] != thread_id:
                        raise MemoryNotFoundError("Message id belongs to another thread.")
                    out = dict(existing)
                    out["observed_at"] = _from_iso(out["observed_at"])
                    out["existing"] = True
                    return out
            if idx is None:
                row = conn.execute(
                    "SELECT COALESCE(MAX(idx), -1) + 1 AS n FROM messages WHERE thread_id = ?;",
                    (thread_id,),
                ).fetchone()
                idx = int(row["n"])
            mid = message_id or f"{thread_id}:m{idx}"
            cutoff = self._history_cutoff_tx(conn, user_id)
            hidden = bool(cutoff and observed_iso <= cutoff)
            save = (self._saves_chats(owner["payload_json"]) and not (hidden or owner["guest"] or owner["do_not_store"])
                    and not lexicon_categories(content))
            if save and role == "assistant":  # a reply can give away what it answers
                asked = conn.execute("SELECT content, redacted FROM messages WHERE thread_id = ? AND idx = ?", (thread_id, idx - 1)).fetchone()
                save = asked is None or not asked["redacted"] and asked["content"] != VOLATILE_PLACEHOLDER
            conn.execute(
                """
                INSERT INTO messages (message_id, thread_id, user_id, idx, role, content, observed_at, no_store, redacted)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (mid, thread_id, user_id, idx, role, content if save else VOLATILE_PLACEHOLDER, observed_iso, int(hidden), int(hidden)),
            )
            out = dict(conn.execute("SELECT * FROM messages WHERE message_id = ?;", (mid,)).fetchone())
            out["observed_at"] = _from_iso(out["observed_at"])
            out["existing"] = False
        if not hidden:
            with self._transcript_lock:
                self._transcript[mid] = (user_id, thread_id, observed_at, content)
                if len(self._transcript) > TRANSCRIPT_CACHE_LIMIT:
                    self._transcript.popitem(last=False)
        return out

    def _visible_message(self, row: sqlite3.Row) -> dict[str, Any]:
        out = dict(row)
        out["observed_at"] = _from_iso(out["observed_at"])
        if not out["redacted"]:
            with self._transcript_lock:
                entry = self._transcript.get(out["message_id"])
            out["content"] = entry[3] if entry else out["content"] if out["content"] != VOLATILE_PLACEHOLDER else None
        else:
            out["content"] = None
        return out

    def _drop_transcript(self, user_id: str, *, thread_id: str | None = None,
                         before: datetime | None = None) -> None:
        with self._transcript_lock:
            ids = [mid for mid, (uid, tid, observed, _) in self._transcript.items()
                   if uid == user_id and (thread_id is None or tid == thread_id)
                   and (before is None or observed <= before)]
            for mid in ids:
                self._transcript.pop(mid, None)
            remaining = {tid for _, tid, _, _ in self._transcript.values()}
            for tid in [t for t in self._thread_labels if t not in remaining]:
                del self._thread_labels[tid]

    def get_message(self, user_id: str, message_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM messages WHERE user_id = ? AND message_id = ?;",
                (user_id, message_id),
            ).fetchone()
        if row is None:
            return None
        return self._visible_message(row)

    def recent_messages(
        self, user_id: str, thread_id: str, limit: int = 8, before_idx: Optional[int] = None, *, for_model: bool = False
    ) -> list[dict[str, Any]]:
        """Last `limit` transcript messages of one thread (oldest first).

        `for_model` leaves out those without text, and those from before something was forgotten: a saved chat
        may mention it in other words.
        """
        cutoff = None
        with self._connect() as conn:
            if for_model:
                cutoff = self._history_cutoff_tx(conn, user_id)
            if before_idx is None:
                rows = conn.execute(
                    "SELECT * FROM messages WHERE user_id = ? AND thread_id = ? ORDER BY idx DESC LIMIT ?;",
                    (user_id, thread_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT * FROM messages WHERE user_id = ? AND thread_id = ? AND idx < ?
                       ORDER BY idx DESC LIMIT ?;""",
                    (user_id, thread_id, before_idx, limit),
                ).fetchall()
        result = [self._visible_message(row) for row in reversed(rows) if not (cutoff and row["observed_at"] <= cutoff)]
        if for_model:
            return [message for message in result if message["content"] is not None]
        for message in result:
            message["missing"] = message["content"] is None
            message["content"] = message["content"] or REDACTED_PLACEHOLDER
        return result

    def mark_message_no_store(self, user_id: str, message_id: str, redact: bool = False) -> None:
        with self.transaction() as conn:
            self._suppress_sources_tx(conn, user_id, [message_id])
            if redact:
                conn.execute(
                    "UPDATE messages SET content = ?, redacted = 1 WHERE user_id = ? AND message_id = ?;",
                    (REDACTED_PLACEHOLDER, user_id, message_id),
                )
        if redact:
            with self._transcript_lock:
                entry = self._transcript.get(message_id)
                if entry and entry[0] == user_id:
                    self._transcript.pop(message_id)

    def _suppress_sources_tx(
        self, conn: sqlite3.Connection, user_id: str, message_ids: list[str]
    ) -> None:
        ts = _to_iso(_utc_now())
        for mid in message_ids:
            conn.execute(
                "INSERT INTO suppressed_sources (user_id, message_id, created_at) VALUES (?, ?, ?) ON CONFLICT DO NOTHING;",
                (user_id, mid, ts),
            )
            conn.execute(
                "UPDATE messages SET no_store = 1 WHERE user_id = ? AND message_id = ?;",
                (user_id, mid),
            )
            conn.execute(
                """UPDATE extraction_jobs SET status = 'cancelled', updated_at = ?
                   WHERE user_id = ? AND message_id = ? AND status IN ('pending', 'running', 'failed');""",
                (ts, user_id, mid),
            )

    def get_forget_all_watermark(self, user_id: str) -> Optional[datetime]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT forget_all_before FROM user_watermarks WHERE user_id = ?;", (user_id,)
            ).fetchone()
        return _from_iso(row["forget_all_before"]) if row and row["forget_all_before"] else None

    def history_cutoff(self, user_id: str) -> Optional[datetime]:
        """When something was last forgotten. The model reads nothing said before it."""
        with self._connect() as conn:
            cutoff = self._history_cutoff_tx(conn, user_id)
        return _from_iso(cutoff) if cutoff else None

    @staticmethod
    def _history_cutoff_tx(conn: sqlite3.Connection, user_id: str) -> str | None:
        row = conn.execute(
            "SELECT forget_all_before, history_before FROM user_watermarks WHERE user_id = ?", (user_id,),
        ).fetchone()
        return max(row["forget_all_before"], row["history_before"] or "") if row else None

    def _retire_history_tx(self, conn: sqlite3.Connection, user_id: str, at: datetime, *, bulk: bool = False,
                           every_chat: bool = False, threads: Iterable[str] = (), messages: Iterable[str] = ()) -> None:
        """Nothing said before `at` is learned from or read by the model again, and its text is erased.

        Saved chats stay for their owner to read, apart from `threads` and `messages`, unless `bulk` or `every_chat`.
        """
        ts = _to_iso_us(at)
        conn.execute(
            """INSERT INTO user_watermarks (user_id, forget_all_before, history_before)
               VALUES (?, ?, ?) ON CONFLICT(user_id) DO UPDATE SET
               forget_all_before = CASE WHEN excluded.forget_all_before > user_watermarks.forget_all_before
                   THEN excluded.forget_all_before ELSE user_watermarks.forget_all_before END,
               history_before = CASE WHEN excluded.history_before > COALESCE(user_watermarks.history_before, '')
                   THEN excluded.history_before ELSE user_watermarks.history_before END""",
            (user_id, ts if bulk else "", ts),
        )

        erase = "UPDATE messages SET content = ?, redacted = 1, no_store = 1 WHERE user_id = ? AND observed_at <= ? AND redacted = 0"
        if bulk or every_chat:
            conn.execute(erase, (REDACTED_PLACEHOLDER, user_id, ts))
        else:
            conn.execute(f"{erase} AND content = ?", (REDACTED_PLACEHOLDER, user_id, ts, VOLATILE_PLACEHOLDER))
            for column, ids in (("thread_id", threads), ("message_id", messages)):
                conn.executemany(f"{erase} AND {column} = ?", [(REDACTED_PLACEHOLDER, user_id, ts, one) for one in ids])
            conn.execute("UPDATE messages SET no_store = 1 WHERE user_id = ? AND observed_at <= ? AND no_store = 0", (user_id, ts))
        self._tidy_labels_tx(conn, user_id)
        conn.execute(
            """UPDATE extraction_jobs SET status = 'cancelled', updated_at = ? WHERE user_id = ?
               AND status IN ('pending', 'running', 'failed') AND message_id IN
                 (SELECT message_id FROM messages WHERE user_id = ? AND observed_at <= ?)""",
            (_to_iso(_utc_now()), user_id, user_id, ts),
        )

    def retire_history(self, user_id: str, at: datetime, thread_id: Optional[str] = None) -> None:
        """Suppress pending and historical disclosures when forgetting finds no saved row."""
        with self.transaction() as conn:
            self._retire_history_tx(conn, user_id, at, threads=[thread_id] if thread_id else [])
        self._drop_transcript(user_id, before=at)

    def _write_guard_tx(
        self,
        conn: sqlite3.Connection,
        user_id: str,
        candidate: MemoryCandidate,
        thread_id: Optional[str],
    ) -> None:
        """Refuse writes that would resurrect forgotten data or violate opt-outs.

        Checked inside the same IMMEDIATE transaction as the write, so a deletion
        that commits first always wins over an in-flight extraction.
        """
        observed = candidate.source_observed_at
        if observed is None:
            raise WriteRejectedError("missing_source_time")
        cutoff = self._history_cutoff_tx(conn, user_id)
        sources = list(dict.fromkeys(
            candidate.source_message_ids
            + ([candidate.source_message_id] if candidate.source_message_id else [])
        ))
        if not sources:
            raise WriteRejectedError("missing_provenance")
        for mid in sources:
            msg = conn.execute(
                "SELECT user_id, role, no_store, redacted, thread_id, observed_at FROM messages WHERE message_id = ?;",
                (mid,),
            ).fetchone()
            if msg is None or msg["user_id"] != user_id:
                raise WriteRejectedError("unknown_source_message")
            if msg["role"] != "user":
                raise WriteRejectedError("non_user_source")
            if thread_id is not None and msg["thread_id"] != thread_id:
                raise WriteRejectedError("source_thread_mismatch")
            if cutoff and msg["observed_at"] <= cutoff:
                raise WriteRejectedError("source_before_forget")
            if msg["no_store"] or msg["redacted"]:
                raise WriteRejectedError("source_no_store")
            thr = conn.execute(
                "SELECT do_not_store, guest FROM threads WHERE thread_id = ? AND user_id = ?;",
                (msg["thread_id"], user_id),
            ).fetchone()
            if thr is None or thr["do_not_store"] or thr["guest"]:
                raise WriteRejectedError("thread_do_not_store")
            sup = conn.execute(
                "SELECT 1 FROM suppressed_sources WHERE user_id = ? AND message_id = ?;",
                (user_id, mid),
            ).fetchone()
            if sup is not None:
                raise WriteRejectedError("source_forgotten")
        if self._tombstoned_tx(conn, user_id, candidate.canonical_key, observed):
            raise WriteRejectedError("key_forgotten_after_source")

    def commit_write(
        self,
        user_id: str,
        operation: OperationType,
        candidate: MemoryCandidate,
        *,
        target_memory_id: Optional[str] = None,
        expected_revision: Optional[int] = None,
        thread_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> MemoryRecord:
        """Atomically guard and apply ADD / UPDATE / MERGE.

        Raises WriteRejectedError, StaleRevisionError, DuplicateKeyError or
        MemoryNotFoundError; nothing is written in those cases.
        """
        ts = _to_iso(now or _utc_now())
        with self.transaction() as conn:
            self._write_guard_tx(conn, user_id, candidate, thread_id)
            if operation == OperationType.ADD:
                mid = str(uuid.uuid4())
                try:
                    self._insert_memory(conn, user_id, candidate, mid, ts)
                except sqlite3.IntegrityError as exc:
                    raise DuplicateKeyError(candidate.canonical_key) from exc
            elif operation in (OperationType.UPDATE, OperationType.MERGE):
                if target_memory_id is None or expected_revision is None:
                    raise WriteRejectedError("missing_target")
                existing = conn.execute(
                    "SELECT * FROM memories WHERE user_id = ? AND memory_id = ?;",
                    (user_id, target_memory_id),
                ).fetchone()
                if existing is None:
                    raise MemoryNotFoundError(target_memory_id)
                cur_obs = existing["source_observed_at"]
                if cur_obs and _to_iso_us(candidate.source_observed_at) < cur_obs:  # type: ignore[arg-type]
                    raise WriteRejectedError("older_than_current")
                meta = json.loads(existing["metadata_json"] or "{}")
                new_meta = self._candidate_metadata(candidate)
                new_meta["provenance"] = list(dict.fromkeys(
                    meta.get("provenance", []) + new_meta.get("provenance", [])
                ))
                if existing["canonical_key"] != candidate.canonical_key:
                    raise WriteRejectedError("update_slot_mismatch")
                self._update_in_tx(
                    conn, user_id, target_memory_id, expected_revision,
                    value=candidate.value, category=candidate.category,
                    sensitivity=candidate.sensitivity, expires_at=candidate.expires_at,
                    embedding=candidate.embedding, aux_embedding=candidate.aux_embedding,
                    metadata=new_meta, source_observed_at=candidate.source_observed_at,
                    now=_from_iso(ts),
                )
                mid = target_memory_id
            else:
                raise WriteRejectedError(f"unsupported_operation:{operation.value}")
            row = conn.execute("SELECT * FROM memories WHERE user_id = ? AND memory_id = ?", (user_id, mid)).fetchone()
            return self._row_to_record(row)

    def invalidate_memory(
        self,
        user_id: str,
        memory_id: str,
        expected_revision: int,
        source_message_id: str,
        source_observed_at: datetime,
        thread_id: str | None = None,
    ) -> bool:
        """Delete a memory the user said is no longer true ("I no longer work at X").

        A key tombstone at the invalidating message's time stops older,
        out-of-order extractions from re-adding it. The transcript is untouched:
        this is a correction, not a forget request.
        """
        with self.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM memories WHERE user_id = ? AND memory_id = ?;",
                (user_id, memory_id),
            ).fetchone()
            if existing is None:
                return False
            if int(existing["revision"]) != expected_revision:
                raise StaleRevisionError("Concurrent modification detected.")
            if existing["source_observed_at"] and _to_iso_us(source_observed_at) < existing["source_observed_at"]:
                raise WriteRejectedError("older_than_current")
            self._write_guard_tx(conn, user_id, MemoryCandidate(
                canonical_key=existing["canonical_key"], value=existing["value"],
                source_message_id=source_message_id, source_observed_at=source_observed_at,
            ), thread_id)
            self._add_tombstone_tx(conn, user_id, existing["canonical_key"], source_observed_at)
            conn.execute(
                "DELETE FROM memories WHERE user_id = ? AND memory_id = ?;", (user_id, memory_id)
            )
        return True

    def forget_memories(
        self,
        user_id: str,
        memory_ids: list[str],
        requested_at: datetime,
        keep_chats: bool = False,
        *,
        thread_id: Optional[str] = None,
        every_chat: bool = False,
    ) -> list[str]:
        """Forget specific memories in one transaction. Returns ids actually deleted.

        Removes the row (and with it the stored embeddings), records a value-free
        key tombstone, suppresses every provenance message so pending or replayed
        extraction cannot re-create it, and redacts those messages in the thread
        transcript so the content is not re-read by later turns.

        With `keep_chats`, chat text stays readable. What the memory came from is still
        suppressed, so it can't be learned from there again.

        Of the chats someone saves, those it was learned in go, along with `thread_id` and any message that repeats it.
        """
        repeats = [] if keep_chats or every_chat else self._saved_repeats(user_id, memory_ids)
        with self.transaction() as conn:
            threads = {thread_id} if thread_id else set()
            if not keep_chats and not every_chat:
                threads |= self._learned_in_tx(conn, user_id, memory_ids)
            deleted = self._forget_memories_tx(conn, user_id, memory_ids, requested_at)
            if deleted and not keep_chats:
                self._retire_history_tx(conn, user_id, requested_at, every_chat=every_chat, threads=threads, messages=repeats)
        if deleted and not keep_chats:
            self._drop_transcript(user_id, before=requested_at)
        return deleted

    def _forget_memories_tx(self, conn: sqlite3.Connection, user_id: str, memory_ids: list[str],
                            requested_at: datetime) -> list[str]:
        deleted: list[str] = []
        for mem_id in dict.fromkeys(memory_ids):
            row = conn.execute(
                """SELECT canonical_key, metadata_json FROM memories WHERE user_id = ? AND memory_id = ?
                   AND (source_observed_at IS NULL OR source_observed_at <= ?)""",
                (user_id, mem_id, _to_iso_us(requested_at)),
            ).fetchone()
            if row is None:
                continue
            meta = json.loads(row["metadata_json"] or "{}")
            sources = [s for s in meta.get("provenance", []) if isinstance(s, str)]
            self._add_tombstone_tx(conn, user_id, row["canonical_key"], requested_at)
            self._suppress_sources_tx(conn, user_id, sources)
            conn.execute("DELETE FROM memories WHERE user_id = ? AND memory_id = ?;", (user_id, mem_id))
            deleted.append(mem_id)
        return deleted

    def forget_all(self, user_id: str, requested_at: datetime) -> int:
        """Remove all memories and retire all prior conversation context for this user."""
        with self.transaction() as conn:
            self._retire_history_tx(conn, user_id, requested_at, bulk=True)
            cur = conn.execute(
                "DELETE FROM memories WHERE user_id = ? AND (source_observed_at IS NULL OR source_observed_at <= ?)",
                (user_id, _to_iso_us(requested_at)),
            )
            count = cur.rowcount
            conn.execute("DELETE FROM tasks WHERE user_id = ? AND created_at <= ?", (user_id, _to_iso_us(requested_at)))
            conn.execute("DELETE FROM dismissed_suggestions WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM push_devices WHERE user_id = ?", (user_id,))
        self._drop_transcript(user_id, before=requested_at)
        return count

    def enqueue_job(self, user_id: str, thread_id: str, message_id: str, *, running: bool = False) -> Optional[str]:
        """Create a job, optionally reserved by the synchronous caller in the same transaction."""
        ts = _to_iso_us(_utc_now())
        job_id = str(uuid.uuid4())
        with self.transaction() as conn:
            cur = conn.execute(
                """INSERT INTO extraction_jobs
                   (job_id, user_id, thread_id, message_id, status, attempts, created_at, updated_at)
                   SELECT ?, m.user_id, m.thread_id, m.message_id, ?, ?, ?, ?
                   FROM messages m JOIN threads t ON t.thread_id = m.thread_id
                   WHERE m.user_id = ? AND m.thread_id = ? AND m.message_id = ?
                     AND m.role = 'user' AND m.no_store = 0 AND m.redacted = 0
                     AND t.do_not_store = 0 AND t.guest = 0
                   ON CONFLICT DO NOTHING;""",
                (job_id, "running" if running else "pending", int(running), ts, ts, user_id, thread_id, message_id),
            )
            return job_id if cur.rowcount == 1 else None

    def next_pending_job(self, skip_users: Iterable[str] = ()) -> Optional[tuple[str, str]]:
        """The oldest waiting job and whose it is, leaving out people who already have one running."""
        skip = tuple(skip_users)
        others = f" AND user_id NOT IN ({','.join('?' * len(skip))})" if skip else ""
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT job_id, user_id FROM extraction_jobs WHERE status = 'pending'{others} ORDER BY created_at, job_id LIMIT 1", skip
            ).fetchone()
        return (row["job_id"], row["user_id"]) if row else None

    def set_job_status(
        self, job_id: str, status: str, error: Optional[str] = None, only_if: Optional[tuple[str, ...]] = None,
        result: Optional[dict] = None,
    ) -> bool:
        ts = _to_iso(_utc_now())
        statuses = tuple(only_if or ())
        conditions = " AND status IN (" + ",".join("?" for _ in statuses) + ")" if statuses else ""
        with self.transaction() as conn:
            cur = conn.execute(
                f"""UPDATE extraction_jobs SET status = ?, error = ?, updated_at = ?, result_json = ?,
                      attempts = attempts + ? WHERE job_id = ?{conditions}""",
                (status, error, ts, json.dumps(result) if result is not None else None,
                 int(status == "running"), job_id, *statuses),
            )
            return cur.rowcount == 1

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM extraction_jobs WHERE job_id = ?;", (job_id,)).fetchone()
        return dict(row) if row else None

    def jobs_with_status(self, *statuses: str, user_id: str | None = None) -> list[dict[str, Any]]:
        q = ",".join("?" * len(statuses))
        scoped = " AND user_id = ?" if user_id is not None else ""
        params = (*statuses, user_id) if user_id is not None else statuses
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM extraction_jobs WHERE status IN ({q}){scoped} ORDER BY created_at;", params
            ).fetchall()
        return [dict(r) for r in rows]

    def job_for_message(self, user_id: str, message_id: str) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM extraction_jobs WHERE user_id = ? AND message_id = ?", (user_id, message_id),
            ).fetchone()
        return dict(row) if row else None

    def save_trace(self, trace_id: str, user_id: str, thread_id: Optional[str], payload: dict[str, Any]) -> None:
        with self.transaction() as conn:
            conn.execute(
                """INSERT INTO traces (trace_id, user_id, thread_id, created_at, payload_json) VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(trace_id) DO UPDATE SET user_id = excluded.user_id, thread_id = excluded.thread_id,
                       created_at = excluded.created_at, payload_json = excluded.payload_json;""",
                (trace_id, user_id, thread_id, _to_iso(_utc_now()), json.dumps(payload)),
            )

    def get_trace(self, user_id: str, trace_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM traces WHERE user_id = ? AND trace_id = ?;", (user_id, trace_id)
            ).fetchone()
        if row is None:
            return None
        return {"trace_id": row["trace_id"], "thread_id": row["thread_id"],
                "created_at": row["created_at"], **json.loads(row["payload_json"])}

    def previous_versions(self, user_id: str, memory_id: str) -> list[dict[str, Any]]:
        """Earlier wordings of one memory, newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT v.revision, v.value, v.updated_at FROM memory_versions v
                   JOIN memories m ON m.memory_id = v.memory_id
                   WHERE m.user_id = ? AND v.memory_id = ? ORDER BY v.revision DESC""",
                (user_id, memory_id),
            ).fetchall()
        return [dict(row) for row in rows]

    def label_thread(self, user_id: str, thread_id: str, **changes: Any) -> None:
        """Name or pin a conversation that still has its text. A saved chat's label is saved with it."""
        with self.transaction() as conn:
            saved = conn.execute(f"SELECT 1 FROM messages WHERE user_id = ? AND thread_id = ? AND {_SAVED} LIMIT 1",
                                 (user_id, thread_id, VOLATILE_PLACEHOLDER)).fetchone() is not None
            if saved:
                if private := lexicon_categories(changes.get("title") or ""):
                    raise WriteRejectedError(f"privacy_lexicon:{private[0]}")
                if "title" in changes:
                    conn.execute("UPDATE threads SET title = ? WHERE user_id = ? AND thread_id = ?", (changes["title"] or None, user_id, thread_id))
                if "pinned" in changes:
                    conn.execute("UPDATE threads SET pinned = ? WHERE user_id = ? AND thread_id = ?", (int(changes["pinned"]), user_id, thread_id))
        with self._transcript_lock:
            if any(uid == user_id and tid == thread_id for uid, tid, _, _ in self._transcript.values()):
                self._thread_labels.setdefault(thread_id, {}).update(changes)
            elif not saved:
                raise MemoryNotFoundError("conversation not found")

    def drop_conversation(self, user_id: str, thread_id: str) -> None:
        """Forget the text of one conversation. Memories learned from it stay."""
        with self.transaction() as conn:
            self._erase_saved_tx(conn, user_id, thread_id)
        self._drop_transcript(user_id, thread_id=thread_id)

    def conversations(self, user_id: str, limit: int = 50, query: str = "") -> list[dict[str, Any]]:
        """Threads that still have their text, most recent first. `query` keeps those that mention it.

        Pinned ones are always among the first `limit`.
        """
        wanted = " ".join(query.split()).casefold()
        latest: dict[str, dict[str, Any]] = {}
        with self._transcript_lock:
            entries = [(tid, observed, content) for uid, tid, observed, content in self._transcript.values() if uid == user_id]
            labels = {tid: dict(label) for tid, label in self._thread_labels.items()}

        def excerpt(content: str) -> Optional[str]:
            text = " ".join(content.split())
            at = text.casefold().find(wanted)
            return ("…" if at > 30 else "") + text[max(0, at - 30):at + len(wanted) + 60] if at >= 0 else None

        for tid, observed, content in entries:
            label = labels.get(tid, {})
            item = latest.setdefault(tid, {"thread_id": tid, "title": label.get("title") or content, "began": observed,
                                           "pinned": bool(label.get("pinned")), "message_count": 0})
            if wanted and "excerpt" not in item and (found := excerpt(content)):
                item["excerpt"] = found
            item["message_count"] += 1
            item["updated_at"] = max(item.get("updated_at", observed), observed)
        if wanted:
            latest = {tid: t for tid, t in latest.items() if "excerpt" in t or wanted in t["title"].casefold()}
        with self._connect() as conn:
            for row in self._saved_conversations(conn, user_id, limit, wanted):
                began, updated = _from_iso(row["began"]), _from_iso(row["updated"])
                item = latest.setdefault(row["thread_id"], {"thread_id": row["thread_id"], "title": row["opening"], "began": began,
                                                            "message_count": 0, "updated_at": updated})
                if row["title"] or (began < item["began"] and not labels.get(row["thread_id"], {}).get("title")):
                    item["title"] = row["title"] or row["opening"]
                item |= {"pinned": bool(row["pinned"]), "message_count": max(item["message_count"], row["messages"]),
                         "updated_at": max(item["updated_at"], updated)}
                if row["hit"] and "excerpt" not in item:
                    item["excerpt"] = excerpt(row["hit"]) or " ".join(row["hit"].split())[:90]
            if not latest:
                return []
            marks = ",".join("?" * len(latest))
            rows = conn.execute(
                f"SELECT thread_id, guest, do_not_store FROM threads WHERE user_id = ? AND thread_id IN ({marks})",
                (user_id, *latest),
            ).fetchall()
        for row in rows:
            latest[row["thread_id"]] |= {"guest": bool(row["guest"]), "saving_enabled": not (row["guest"] or row["do_not_store"])}
        newest = sorted((t for t in latest.values() if "guest" in t), key=lambda t: t["updated_at"], reverse=True)
        kept = {t["thread_id"] for t in sorted(newest, key=lambda t: not t["pinned"])[:limit]}
        return [{**{k: v for k, v in t.items() if k != "began"}, "title": " ".join(t["title"].split())[:80], "updated_at": _to_iso(t["updated_at"])}
                for t in newest if t["thread_id"] in kept]

    def _saved_conversations(self, conn: Any, user_id: str, limit: int, wanted: str) -> list[Any]:
        """Saved threads. The database does the searching, so chat text isn't downloaded just to list it."""
        like = "%" + re.sub(r"([!%_])", r"!\1", wanted) + "%"
        hit, only, params = "NULL", "", [user_id, VOLATILE_PLACEHOLDER, user_id]
        if wanted:
            matches = f"{self._FOLD.format('m.content')} LIKE ? ESCAPE '!'"
            hit = f"(SELECT m.content FROM messages m WHERE m.thread_id = t.thread_id AND {_SAVED} AND {matches} ORDER BY m.idx LIMIT 1)"
            only = f"WHERE hit IS NOT NULL OR {self._FOLD.format('title')} LIKE ? ESCAPE '!'"
            params = [VOLATILE_PLACEHOLDER, like, *params, like]
        return conn.execute(
            f"""SELECT * FROM (
                    SELECT t.thread_id, t.title, t.pinned, s.messages, s.updated, o.observed_at AS began,
                           substr(o.content, 1, 300) AS opening, {hit} AS hit
                    FROM (SELECT thread_id, COUNT(*) AS messages, MAX(observed_at) AS updated, MIN(idx) AS opens
                          FROM messages WHERE user_id = ? AND {_SAVED} GROUP BY thread_id) s
                    JOIN threads t ON t.thread_id = s.thread_id AND t.user_id = ?
                    JOIN messages o ON o.thread_id = s.thread_id AND o.idx = s.opens) found
                {only} ORDER BY pinned DESC, updated DESC LIMIT ?""", (*params, limit)).fetchall()

    # --- saved chats ---------------------------------------------------------

    @staticmethod
    def _saves_chats(payload: Optional[str]) -> bool:
        return json.loads(payload or "{}").get("save_chats") is True

    def _save_open_chats_tx(self, conn: Any, user_id: str) -> None:
        """Write down the chats that are open now, by the same rules as new messages."""
        with self._transcript_lock:
            texts = {mid: content for mid, (uid, _, _, content) in self._transcript.items() if uid == user_id}
            labels = {tid: dict(label) for tid, label in self._thread_labels.items()}
        rows = conn.execute(
            """SELECT m.message_id, m.thread_id, m.idx, m.role FROM messages m JOIN threads t ON t.thread_id = m.thread_id
               WHERE m.user_id = ? AND m.redacted = 0 AND t.guest = 0 AND t.do_not_store = 0 ORDER BY m.thread_id, m.idx""", (user_id,)).fetchall()
        saved: dict[tuple[str, int], tuple[str, str]] = {}
        for row in rows:
            text, at = texts.get(row["message_id"]), (row["thread_id"], row["idx"])
            if text and not lexicon_categories(text) and (row["role"] != "assistant" or (row["thread_id"], row["idx"] - 1) in saved):
                saved[at] = (text, row["message_id"])
        conn.executemany("UPDATE messages SET content = ? WHERE message_id = ?", list(saved.values()))
        for thread_id in {tid for tid, _ in saved} & set(labels):
            title = labels[thread_id].get("title") or None
            conn.execute("UPDATE threads SET title = ?, pinned = ? WHERE thread_id = ?",
                         (None if title and lexicon_categories(title) else title, int(bool(labels[thread_id].get("pinned"))), thread_id))

    def _erase_saved_tx(self, conn: Any, user_id: str, thread_id: Optional[str] = None) -> None:
        """Take one chat, or all of them, back out of the database."""
        only, which = (" AND thread_id = ?", (thread_id,)) if thread_id else ("", ())
        conn.execute(f"UPDATE messages SET content = ? WHERE user_id = ? AND {_SAVED}{only}",
                     (VOLATILE_PLACEHOLDER, user_id, VOLATILE_PLACEHOLDER, *which))
        self._tidy_labels_tx(conn, user_id)

    @staticmethod
    def _tidy_labels_tx(conn: Any, user_id: str) -> None:
        """A chat's name can say what it was about, so it goes with the last of the text."""
        conn.execute(f"""UPDATE threads SET title = NULL, pinned = 0 WHERE user_id = ? AND (title IS NOT NULL OR pinned = 1)
                         AND thread_id NOT IN (SELECT thread_id FROM messages WHERE user_id = ? AND {_SAVED})""",
                     (user_id, user_id, VOLATILE_PLACEHOLDER))

    def unsave_message(self, user_id: str, message_id: str) -> None:
        """Take a message and its reply back out of the database, because it turned out to be private."""
        with self.transaction() as conn:
            row = conn.execute("SELECT thread_id, idx FROM messages WHERE user_id = ? AND message_id = ?", (user_id, message_id)).fetchone()
            if row is not None:
                conn.execute(f"""UPDATE messages SET content = ? WHERE thread_id = ? AND {_SAVED}
                                 AND (idx = ? OR (idx = ? AND role = 'assistant'))""",
                             (VOLATILE_PLACEHOLDER, row["thread_id"], VOLATILE_PLACEHOLDER, row["idx"], row["idx"] + 1))
                self._tidy_labels_tx(conn, user_id)

    @staticmethod
    def _learned_in_tx(conn: Any, user_id: str, memory_ids: Iterable[str]) -> set[str]:
        """The chats these memories came from."""
        threads: set[str] = set()
        for memory_id in memory_ids:
            row = conn.execute("SELECT source_conversation_id, metadata_json FROM memories WHERE user_id = ? AND memory_id = ?",
                               (user_id, memory_id)).fetchone()
            if row is None:
                continue
            threads.add(row["source_conversation_id"] or "")
            for source in json.loads(row["metadata_json"] or "{}").get("provenance") or []:
                said = conn.execute("SELECT thread_id FROM messages WHERE user_id = ? AND message_id = ?", (user_id, str(source))).fetchone()
                threads.add(said["thread_id"] if said else "")
        return threads - {""}

    def _saved_repeats(self, user_id: str, memory_ids: Iterable[str] = (), learned_in: Optional[str] = None) -> list[str]:
        """Saved messages that say what these memories say, wherever they are. Read before the transaction, which others wait for."""
        with self._connect() as conn:
            said = conn.execute(f"SELECT message_id, thread_id, idx, role, content FROM messages WHERE user_id = ? AND {_SAVED} ORDER BY thread_id, idx",
                                (user_id, VOLATILE_PLACEHOLDER)).fetchall()
            if not said:
                return []
            wanted = set(memory_ids)
            values = [row["value"] for row in conn.execute("SELECT memory_id, value, source_conversation_id FROM memories WHERE user_id = ?", (user_id,))
                      if row["memory_id"] in wanted or (learned_in and row["source_conversation_id"] == learned_in)]
        about = [_VERBS.sub(" ", value) if content_stems(_VERBS.sub(" ", value)) else value for value in values]
        repeats, before = [], None
        for row in said:  # a reply goes with the message it answers
            if (row["role"] == "assistant" and before == (row["thread_id"], row["idx"] - 1)
                    or any(overlap(value, row["content"]) >= REPEATS_IT for value in about)):
                repeats.append(row["message_id"])
                before = (row["thread_id"], row["idx"])
        return repeats

    # --- whole workspaces ----------------------------------------------------

    def erase_users(self, belongs: Callable[[str], bool]) -> tuple[list[str], list[str]]:
        """Delete every row of the users picked by `belongs`. Returns their ids and their threads' ids.

        Without its source message, anything still being learned is refused when it tries to save.
        """
        with self.transaction() as conn:
            tables = self._tables_with_users(conn)
            everyone = {row["user_id"] for t in tables for row in conn.execute(f"SELECT DISTINCT user_id FROM {t}")}
            users = sorted(user_id for user_id in everyone if belongs(user_id))
            threads = [row["thread_id"] for u in users for row in conn.execute("SELECT thread_id FROM threads WHERE user_id = ?", (u,))]
            for table in tables:
                conn.executemany(f"DELETE FROM {table} WHERE user_id = ?", [(u,) for u in users])
        for user_id in users:
            self._drop_transcript(user_id)
        return users, threads

    def _tables_with_users(self, conn: Any) -> list[str]:
        return [t["name"] for t in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
                if any(c["name"] == "user_id" for c in conn.execute(f"PRAGMA table_info({t['name']})"))]

    # --- preferences ---------------------------------------------------------

    def get_preferences(self, user_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT payload_json FROM user_preferences WHERE user_id = ?", (user_id,)).fetchone()
        return json.loads(row["payload_json"]) if row else {}

    def save_preferences(self, user_id: str, values: dict[str, Any]) -> None:
        """Turning `save_chats` on writes down the chats open now. Turning it off erases every saved one."""
        with self.transaction() as conn:
            before = conn.execute("SELECT payload_json FROM user_preferences WHERE user_id = ?", (user_id,)).fetchone()
            if values.get("save_chats") is not True and before and self._saves_chats(before["payload_json"]):
                self._erase_saved_tx(conn, user_id)
            elif values.get("save_chats") is True and not (before and self._saves_chats(before["payload_json"])):
                self._save_open_chats_tx(conn, user_id)
            if values:
                conn.execute("""INSERT INTO user_preferences (user_id, payload_json) VALUES (?, ?)
                                ON CONFLICT(user_id) DO UPDATE SET payload_json = excluded.payload_json""",
                             (user_id, json.dumps(values)))
            else:
                conn.execute("DELETE FROM user_preferences WHERE user_id = ?", (user_id,))
        self.reminders_changed()

    # --- tasks ---------------------------------------------------------------

    def add_task(self, user_id: str, title: str, *, due_on: Optional[str] = None, due_time: Optional[str] = None,
                 source_thread_id: Optional[str] = None, repeats: Optional[str] = None) -> dict[str, Any]:
        self._require_task_title(title)
        task_id, now = str(uuid.uuid4()), _utc_now()
        with self.transaction() as conn:
            # Reminders count from a minute ago, so "in a minute" isn't missed when the reply was slow.
            conn.execute(
                """INSERT INTO tasks (task_id, user_id, title, due_on, source_thread_id, created_at, repeats, repeats_from, due_time, settled_until)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (task_id, user_id, title, due_on, source_thread_id, _to_iso_us(now), repeats, due_on, due_time,
                 _to_iso_us(now - timedelta(minutes=1))),
            )
        self.reminders_changed()
        return self.get_task(user_id, task_id)

    @staticmethod
    def _require_task_title(title: str) -> None:
        if not title.strip() or not check_persistable([title]).allowed:
            raise WriteRejectedError("policy_rejected")

    def get_task(self, user_id: str, task_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE user_id = ? AND task_id = ?", (user_id, task_id)).fetchone()
        if row is None:
            raise MemoryNotFoundError("task not found")
        return dict(row)

    def list_tasks(self, user_id: str, include_done: bool = False) -> list[dict[str, Any]]:
        done = "" if include_done else " AND status = 'open'"
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT * FROM tasks WHERE user_id = ?{done}
                    ORDER BY status = 'done', completed_at DESC, due_on IS NULL, due_on, created_at""", (user_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def update_task(self, user_id: str, task_id: str, *, title: Any = _UNSET, due_on: Any = _UNSET, due_time: Any = _UNSET,
                    status: Any = _UNSET, repeats: Any = _UNSET, advance: bool = False) -> dict[str, Any]:
        """Change a task. `advance` moves a repeating task along without changing the date it repeats from."""
        current = self.get_task(user_id, task_id)
        changes = {k: v for k, v in (("title", title), ("due_on", due_on), ("due_time", due_time), ("status", status), ("repeats", repeats)) if v is not _UNSET}
        if "title" in changes:
            self._require_task_title(changes["title"])
        new = current | changes
        if "due_on" in changes and not advance:
            new["repeats_from"] = changes["due_on"]
        if not new["due_on"]:
            new["due_time"] = None
        if changes.keys() & {"due_on", "due_time", "status"}:
            new["snoozed_until"] = None
            if not advance:  # a date that has already passed when it's chosen isn't news
                new["settled_until"] = _to_iso_us(_utc_now())
        if new["status"] != current["status"]:
            new["completed_at"] = _to_iso_us(_utc_now()) if new["status"] == "done" else None
        with self.transaction() as conn:
            conn.execute(
                """UPDATE tasks SET title = ?, due_on = ?, status = ?, completed_at = ?, repeats = ?, repeats_from = ?,
                   due_time = ?, settled_until = ?, snoozed_until = ? WHERE user_id = ? AND task_id = ?""",
                (new["title"], new["due_on"], new["status"], new["completed_at"], new["repeats"], new["repeats_from"],
                 new["due_time"], new["settled_until"], new["snoozed_until"], user_id, task_id),
            )
        self.reminders_changed()
        return self.get_task(user_id, task_id)

    def delete_task(self, user_id: str, task_id: str) -> bool:
        with self.transaction() as conn:
            return conn.execute("DELETE FROM tasks WHERE user_id = ? AND task_id = ?", (user_id, task_id)).rowcount > 0

    # --- reminders -----------------------------------------------------------

    def server_secret(self, name: str, make: Callable[[], str]) -> str:
        """A value this server makes once and keeps, even if two copies of it start together."""
        with self.transaction() as conn:
            row = conn.execute("SELECT value FROM server_secrets WHERE name = ?", (name,)).fetchone()
            if row is None:
                value = make()
                conn.execute("INSERT INTO server_secrets (name, value) VALUES (?, ?)", (name, value))
        return row["value"] if row else value

    def devices(self, user_id: str) -> list[dict[str, Any]]:
        """The browsers that get this person's notifications, the one used last first."""
        with self._connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM push_devices WHERE user_id = ? ORDER BY seen_at DESC", (user_id,)).fetchall()]

    def save_device(self, user_id: str, endpoint: str, *, p256dh: str, auth: str, zone: str, site: str, workspace: str = "") -> None:
        now = _to_iso_us(_utc_now())
        with self.transaction() as conn:
            if workspace:  # whoever used this browser before has signed out, so their reminders stop here
                conn.execute("DELETE FROM push_devices WHERE endpoint = ? AND user_id NOT LIKE ?", (endpoint, f"{workspace}%"))
            conn.execute("""INSERT INTO push_devices (user_id, endpoint, p256dh, auth, zone, site, created_at, seen_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(user_id, endpoint) DO UPDATE SET p256dh = excluded.p256dh, auth = excluded.auth,
                                zone = excluded.zone, site = excluded.site, seen_at = excluded.seen_at""",
                         (user_id, endpoint, p256dh, auth, zone, site, now, now))
            conn.execute("""DELETE FROM push_devices WHERE user_id = ? AND endpoint NOT IN
                            (SELECT endpoint FROM push_devices WHERE user_id = ? ORDER BY seen_at DESC LIMIT ?)""", (user_id, user_id, MAX_DEVICES))
        self.reminders_changed()

    def forget_device(self, user_id: str, endpoint: str) -> bool:
        with self.transaction() as conn:
            return conn.execute("DELETE FROM push_devices WHERE user_id = ? AND endpoint = ?", (user_id, endpoint)).rowcount > 0

    def people_to_remind(self, since: date, until: date) -> dict[str, dict[str, Any]]:
        """Everyone with a device, and their open tasks that fall due around now."""
        having_one = "user_id IN (SELECT user_id FROM push_devices)"
        people: dict[str, dict[str, Any]] = {}
        with self._connect() as conn:
            for row in conn.execute("SELECT * FROM push_devices ORDER BY seen_at DESC").fetchall():
                people.setdefault(row["user_id"], {"devices": [], "tasks": [], "preferences": {}})["devices"].append(dict(row))
            if not people:
                return {}
            tasks = conn.execute(f"""SELECT * FROM tasks WHERE status = 'open' AND due_on <= ? AND {having_one}
                                     AND (due_on >= ? OR repeats IS NOT NULL OR snoozed_until IS NOT NULL) ORDER BY due_on, due_time, created_at""",
                                 (until.isoformat(), since.isoformat())).fetchall()
            preferences = conn.execute(f"SELECT * FROM user_preferences WHERE {having_one}").fetchall()
        for row in tasks:
            if row["user_id"] in people:
                people[row["user_id"]]["tasks"].append(dict(row))
        for row in preferences:
            if row["user_id"] in people:
                people[row["user_id"]]["preferences"] = json.loads(row["payload_json"])
        return people

    def settle_task(self, task: dict[str, Any], until: datetime) -> bool:
        """Mark a reminder as given. False if the task has changed since it was read, or someone else just did this."""
        with self.transaction() as conn:
            return conn.execute("""UPDATE tasks SET settled_until = ?, snoozed_until = NULL WHERE user_id = ? AND task_id = ? AND status = 'open'
                                   AND COALESCE(settled_until, '') = ? AND COALESCE(snoozed_until, '') = ?
                                   AND due_on = ? AND COALESCE(due_time, '') = ?""",
                                (_to_iso_us(until), task["user_id"], task["task_id"], task["settled_until"] or "", task["snoozed_until"] or "",
                                 task["due_on"], task["due_time"] or "")).rowcount > 0

    def unsettle_task(self, task: dict[str, Any], until: datetime) -> None:
        """Put a reminder back because it couldn't be sent, unless the task has changed meanwhile."""
        with self.transaction() as conn:
            conn.execute("UPDATE tasks SET settled_until = ?, snoozed_until = ? WHERE user_id = ? AND task_id = ? AND settled_until = ? AND snoozed_until IS NULL",
                         (task["settled_until"], task["snoozed_until"], task["user_id"], task["task_id"], _to_iso_us(until)))

    def answer_reminder(self, user_id: str, task_id: str, settled_until: datetime, again_at: Optional[datetime]) -> dict[str, Any]:
        with self.transaction() as conn:
            conn.execute("UPDATE tasks SET settled_until = ?, snoozed_until = ? WHERE user_id = ? AND task_id = ? AND status = 'open'",
                         (_to_iso_us(settled_until), _to_iso_us(again_at) if again_at else None, user_id, task_id))
        self.reminders_changed()
        return self.get_task(user_id, task_id)

    # --- tune-up -------------------------------------------------------------

    def dismiss_suggestion(self, user_id: str, fingerprint: str) -> None:
        with self.transaction() as conn:
            conn.execute("INSERT INTO dismissed_suggestions (user_id, fingerprint, created_at) VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
                         (user_id, fingerprint, _to_iso(_utc_now())))

    def dismissed_suggestions(self, user_id: str) -> set[str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT fingerprint FROM dismissed_suggestions WHERE user_id = ?", (user_id,)).fetchall()
        return {row["fingerprint"] for row in rows}


def open_repository(cfg: Any) -> SQLiteMemoryRepository:
    """A local SQLite file, or a hosted Postgres database when DATABASE_URL names one."""
    if cfg.hosted_database:
        from app.storage.postgres import PostgresMemoryRepository
        return PostgresMemoryRepository(cfg.database_url)
    return SQLiteMemoryRepository(cfg.sqlite_path)
