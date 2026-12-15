"""Regression checks for write boundaries and unsafe resolver proposals."""

import sqlite3
from datetime import datetime, timezone

import pytest

from app.memory.contracts import MemoryCandidate
from app.storage.sqlite_repo import SQLiteMemoryRepository, WriteRejectedError
from tests.conftest import prop
from tests.test_generalization_development import memories, say


def test_uuid_provenance_and_nested_metadata_cannot_be_confused(svc):
    candidate = MemoryCandidate(
        canonical_key="hobby", value="Builds kites",
        source_message_ids=["00000000-0000-4000-8000-000000000000"],
    )
    row = svc.repo.create_memory("operator", candidate)
    assert row.metadata["provenance"] == candidate.source_message_ids
    for metadata in (
        {"scope": ["Owns a kite", {"text": "Mot de passe : x9pp24r"}]},
        {"provenance": ["My password is cobalt wind"]},
    ):
        with pytest.raises(WriteRejectedError):
            svc.repo.update_memory("operator", row.memory_id, row.revision, metadata=metadata)
    current = svc.repo.get_by_id("operator", row.memory_id)
    assert current.revision == row.revision
    assert current.metadata == row.metadata


def test_generated_numeric_thread_id_does_not_block_memory_writes(svc):
    from tests.conftest import extraction

    thread = "t_123456789012"
    svc.llm.add("extraction", extraction(prop(key="hobby", value="Builds kites", evidence="build kites")))
    svc.assistant.run_turn("reader", thread, "I build kites.")
    row, = svc.engine.list_memories("reader")
    assert row.value == "Builds kites"
    assert row.metadata["provenance"] == [f"{thread}:m0"]
    with pytest.raises(WriteRejectedError):
        svc.repo.update_memory("reader", row.memory_id, row.revision, metadata={"provenance": ["123456789012"]})


def test_reopening_v1_removes_detected_metadata_leak_without_touching_safe_record(tmp_path):
    path = tmp_path / "legacy.db"
    repo = SQLiteMemoryRepository(path)
    old = repo.create_memory("operator", MemoryCandidate(canonical_key="unsafe", value="Likes flute"))
    safe = repo.create_memory("operator", MemoryCandidate(canonical_key="safe", value="Repairs oboes"))
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA user_version = 1")
        conn.execute("UPDATE memories SET metadata_json = ? WHERE memory_id = ?",
                     ('{"note":{"extra":"Her PIN is 0934"}}', old.memory_id))
    reopened = SQLiteMemoryRepository(path)
    assert reopened.get_by_id("operator", old.memory_id) is None
    assert reopened.get_by_id("operator", safe.memory_id) == safe


def test_source_screen_rejects_disguised_disclosure_but_keeps_separate_fact(make_services, tmp_path):
    svc = make_services(persistent_checkpoints=True)
    say(svc, "I restore stained glass. My passphrase is violet-drift-4839.",
        prop(key="work", value="Restores stained glass", evidence="restore stained glass"),
        prop(key="color", value="Prefers violet drift", evidence="violet-drift-4839"))
    assert memories(svc) == {"work": "Restores stained glass"}
    svc.close()
    for file in tmp_path.iterdir():
        assert b"violet-drift-4839" not in file.read_bytes()


def test_unsupported_task_group_requires_confirmation(svc):
    start = datetime(2026, 2, 2, tzinfo=timezone.utc)
    say(svc, "I'm mapping Granite Cove and restoring a printing press.",
        prop(key="goal.granite_cove", kind="goal", value="Mapping Granite Cove", evidence="mapping Granite Cove"),
        prop(key="project.press", kind="project", value="Restoring a printing press",
             evidence="restoring a printing press"), observed_at=start)
    svc.llm.add("forget_resolve", lambda msgs: {"scope": "group", "targets": [
        line.split(":", 1)[0] for line in msgs[-1]["content"].splitlines() if line.startswith("F")
    ]})
    result = svc.assistant.run_turn("operator", None, "Forget Granite Cove.")
    assert result.clarification is not None
    assert set(memories(svc)) == {"goal.granite_cove", "project.press"}
