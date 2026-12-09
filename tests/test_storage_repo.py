from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.memory.contracts import MemoryCandidate, MemoryOperation, OperationType
from app.storage.sqlite_repo import (
    DuplicateKeyError,
    SQLiteMemoryRepository,
    StaleRevisionError,
)


def _cand(key: str = "diet.preference", value: str = "vegetarian", **kwargs) -> MemoryCandidate:
    return MemoryCandidate(canonical_key=key, value=value, **kwargs)


def test_legacy_json_embeddings_migrate_without_changing_memory_revision(tmp_path):
    import sqlite3

    path = tmp_path / "vectors.db"
    repo = SQLiteMemoryRepository(path)
    r = repo.create_memory("u", _cand(embedding=[0.1, 0.2], aux_embedding=[0.3, 0.4]))
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA user_version = 0")
        conn.execute("UPDATE memories SET embedding_json = '[0.1, 0.2]', aux_embedding_json = '[0.3, 0.4]'")
    reopened = SQLiteMemoryRepository(path)
    migrated = reopened.get_by_id("u", r.memory_id)
    assert migrated.embedding == [0.1, 0.2]
    assert migrated.aux_embedding == [0.3, 0.4]
    assert migrated.revision == r.revision
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT typeof(embedding_json) FROM memories").fetchone() == ("blob",)


def test_persistence_across_restarts(tmp_path: Path) -> None:
    db_file = tmp_path / "memory.db"
    repo1 = SQLiteMemoryRepository(db_file)
    created = repo1.create_memory("u1", _cand())

    repo2 = SQLiteMemoryRepository(db_file)
    fetched = repo2.get_by_id("u1", created.memory_id)
    assert fetched is not None
    assert fetched.value == "vegetarian"
    assert fetched.revision == 1


def test_user_isolation_across_all_operations(tmp_path: Path) -> None:
    repo = SQLiteMemoryRepository(tmp_path / "memory.db")
    rec_u1 = repo.create_memory("u1", _cand("location.city", "Pune"))
    repo.create_memory("u2", _cand("location.city", "Seattle"))

    assert repo.get_by_id("u2", rec_u1.memory_id) is None
    assert repo.get_revision("u2", rec_u1.memory_id) is None
    assert [m.user_id for m in repo.list_memories("u1")] == ["u1"]
    assert repo.delete_memory("u2", rec_u1.memory_id) is False
    assert repo.get_by_id("u1", rec_u1.memory_id) is not None

    res = repo.execute_operation(
        MemoryOperation(
            operation=OperationType.UPDATE,
            user_id="u2",
            target_memory_id=rec_u1.memory_id,
            expected_revision=1,
            candidate=_cand("location.city", "Delhi"),
        )
    )
    assert res.success is False
    assert repo.get_by_id("u1", rec_u1.memory_id).value == "Pune"


def test_duplicate_key_and_stale_revision(tmp_path: Path) -> None:
    repo = SQLiteMemoryRepository(tmp_path / "memory.db")
    rec = repo.create_memory("u1", _cand("units.distance", "miles"))

    with pytest.raises(DuplicateKeyError):
        repo.create_memory("u1", _cand("units.distance", "km"))

    updated = repo.update_memory("u1", rec.memory_id, expected_revision=1, value="km")
    assert updated.revision == 2

    with pytest.raises(StaleRevisionError):
        repo.update_memory("u1", rec.memory_id, expected_revision=1, value="meters")

    with pytest.raises(StaleRevisionError):
        repo.delete_memory("u1", rec.memory_id, expected_revision=1)


def test_transaction_rollback(tmp_path: Path) -> None:
    repo = SQLiteMemoryRepository(tmp_path / "memory.db")
    with pytest.raises(RuntimeError):
        with repo.transaction() as conn:
            conn.execute(
                """
                INSERT INTO memories (
                    memory_id, user_id, canonical_key, value, category,
                    sensitivity, created_at, updated_at, revision, metadata_json
                ) VALUES ('m1', 'u1', 'k1', 'v1', 'fact', 'normal',
                          '2026-10-01T00:00:00+00:00', '2026-10-01T00:00:00+00:00', 1, '{}');
                """
            )
            raise RuntimeError("Simulated failure")

    assert repo.get_by_id("u1", "m1") is None


def test_individual_and_bulk_deletion(tmp_path: Path) -> None:
    repo = SQLiteMemoryRepository(tmp_path / "memory.db")
    m1 = repo.create_memory("u1", _cand("k1", "v1"))
    repo.create_memory("u1", _cand("k2", "v2"))
    repo.create_memory("u2", _cand("k1", "v_other"))

    assert repo.delete_memory("u1", m1.memory_id) is True
    assert len(repo.list_memories("u1")) == 1

    deleted_count = repo.delete_user_memories("u1")
    assert deleted_count == 1
    assert repo.list_memories("u1") == []
    assert len(repo.list_memories("u2")) == 1


def test_expiration_filtering_and_purge(tmp_path: Path) -> None:
    repo = SQLiteMemoryRepository(tmp_path / "memory.db")
    now = datetime(2026, 10, 10, 12, 0, tzinfo=timezone.utc)
    repo.create_memory(
        "u1",
        _cand("temp.pref", "short", expires_at=now - timedelta(hours=1)),
        now=now - timedelta(days=1),
    )
    repo.create_memory(
        "u1",
        _cand("perm.pref", "concise", expires_at=now + timedelta(days=5)),
        now=now - timedelta(days=1),
    )

    active = repo.list_memories("u1", include_expired=False, now=now)
    assert [m.canonical_key for m in active] == ["perm.pref"]
    assert len(repo.list_memories("u1", include_expired=True, now=now)) == 2

    purged = repo.purge_expired("u1", now=now)
    assert purged == 1
    assert len(repo.list_memories("u1", include_expired=True, now=now)) == 1
