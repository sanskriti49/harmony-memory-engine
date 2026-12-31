"""What is particular to a hosted Postgres database.

Set TEST_DATABASE_URL to a Postgres server to run these. The rest of the suite then uses it too.
"""

from __future__ import annotations

import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pytest

from app.config import Settings
from tests.conftest import database_url, extraction, prop

NEON = "postgresql://harmony:pw@ep-cool-1.us-west-2.aws.neon.tech/neondb?sslmode=require&channel_binding=require"
on_postgres = pytest.mark.skipif(not os.environ.get("TEST_DATABASE_URL"), reason="needs TEST_DATABASE_URL")


@pytest.mark.parametrize("pasted", [NEON, f"  {NEON}\n", f"psql '{NEON}'", f'DATABASE_URL="{NEON}"'])
def test_the_address_is_found_however_it_was_copied(pasted):
    cfg = Settings(_env_file=None, database_url=pasted)
    assert cfg.database_url == NEON and cfg.hosted_database


def test_a_blank_address_means_the_local_file():
    cfg = Settings(_env_file=None, database_url="")
    assert cfg.database_url.startswith("sqlite:///") and not cfg.hosted_database


@pytest.mark.parametrize("given, on", [
    ({"demo_mode": True, "database_url": NEON}, True),
    ({"demo_mode": True, "database_url": NEON, "accounts": ""}, True),
    ({"demo_mode": True, "database_url": NEON, "accounts": False}, False),
    ({"demo_mode": True}, False),
    ({"database_url": NEON}, False),
])
def test_a_demo_with_a_hosted_database_has_accounts(given, on):
    cfg = Settings(_env_file=None, **given)
    assert cfg.accounts is on and cfg.demo_mode is given.get("demo_mode", False)


@pytest.fixture
def repo(tmp_path):
    from app.storage.postgres import PostgresMemoryRepository
    repo = PostgresMemoryRepository(database_url(tmp_path / "m.db"))
    yield repo
    repo.close()


def everything(repo) -> str:
    with repo._connect() as conn:
        tables = [r["table_name"] for r in conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = current_schema()")]
        return "\n".join(str(dict(row)) for t in tables for row in conn.execute(f"SELECT * FROM {t}"))


@on_postgres
def test_chat_text_and_names_never_reach_the_database(make_services):
    svc = make_services(persistent_checkpoints=True)
    svc.llm.add("extraction", extraction(prop(key="town", value="Lives in Pune", evidence="I live in Pune")))
    thread = svc.assistant.run_turn("u", None, "I live in Pune near the Zanzibar cafe").thread_id
    svc.assistant.run_turn("u", thread, "what do you remember about me?")
    svc.repo.label_thread("u", thread, title="Quagga plans")
    saved = everything(svc.repo)
    assert "Lives in Pune" in saved and "checkpoint_id" in saved
    assert "Zanzibar" not in saved and "Quagga" not in saved
    svc.close()


@on_postgres
def test_opening_an_existing_database_changes_nothing_and_adds_missing_columns(repo, tmp_path):
    from app.storage.postgres import PostgresMemoryRepository
    task = repo.add_task("u", "Water the plants", repeats="weekly")
    with repo.transaction() as conn:
        conn.execute("ALTER TABLE threads DROP COLUMN guest")
    again = PostgresMemoryRepository(database_url(tmp_path / "m.db"))
    assert again.list_tasks("u") == [task]
    again.ensure_thread("u", "t1")
    assert again.thread_memory_state("u", "t1") == (False, False)
    again.close()


@on_postgres
def test_writers_take_turns(repo):
    now = datetime.now(timezone.utc)
    repo.ensure_thread("u", "t1")
    with ThreadPoolExecutor(12) as pool:
        saved = list(pool.map(lambda n: repo.append_message("u", "t1", "user", f"m{n}", now), range(40)))
    assert sorted(m["idx"] for m in saved) == list(range(40))


@on_postgres
def test_a_failed_write_leaves_nothing_and_the_connection_still_works(repo):
    with pytest.raises(sqlite3.IntegrityError), repo.transaction() as conn:
        for _ in range(2):
            conn.execute("INSERT INTO user_preferences (user_id, payload_json) VALUES (?, ?)", ("u", "{}"))
    assert repo.get_preferences("u") == {}
    repo.save_preferences("u", {"theme": "da\x00rk"})
    assert repo.get_preferences("u") == {"theme": "da\x00rk"}


@on_postgres
def test_embeddings_are_downloaded_once_and_go_with_their_memory(repo):
    from app.memory.contracts import MemoryCandidate
    memory = repo.create_memory("u", MemoryCandidate(canonical_key="k", value="Loves tea", embedding=[0.1, 0.2]))
    assert repo.list_memories("u")[0].embedding == [0.1, 0.2]
    repo._vectors["u"][memory.memory_id] = (1, repo._vectors["u"][memory.memory_id][1], None)
    held = repo._vectors["u"][memory.memory_id]
    repo.list_memories("u")
    assert repo._vectors["u"][memory.memory_id] is held
    repo.update_memory("u", memory.memory_id, 1, value="Loves coffee", embedding=[0.3, 0.4])
    assert repo.list_memories("u")[0].embedding == [0.3, 0.4]
    repo.delete_memory("u", memory.memory_id)
    assert repo.list_memories("u") == [] and repo._vectors["u"] == {}


@on_postgres
def test_connections_dropped_by_a_sleeping_database_are_replaced(repo):
    repo.save_preferences("u", {"theme": "dark"})
    with repo._connect() as conn:
        pid = conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
    import psycopg
    with psycopg.connect(os.environ["TEST_DATABASE_URL"], autocommit=True) as admin:
        admin.execute("SELECT pg_terminate_backend(%s, 2000)", (pid,))
    assert repo.get_preferences("u") == {"theme": "dark"}


def test_a_wrong_address_is_explained_without_the_password(monkeypatch):
    pytest.importorskip("psycopg_pool")
    from app.storage import postgres
    monkeypatch.setattr(postgres.time, "sleep", lambda _: None)
    with pytest.raises(postgres.DatabaseUnavailable, match="DATABASE_URL") as problem:
        postgres.PostgresMemoryRepository("postgresql://harmony:hunter22@127.0.0.1:1/none")
    assert "hunter22" not in str(problem.value)
