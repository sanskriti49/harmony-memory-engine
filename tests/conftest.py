"""Shared fixtures. Integration tests use the ScriptedLLM (no intelligence) and an
explicitly selected HashingEmbedder; real-model evaluation lives in evaluation/."""

from __future__ import annotations

import hashlib
import os

import pytest

from app.config import Settings
from app.llm.mock import ScriptedLLM
from app.memory.embeddings import HashingEmbedder
from app.service import build_services


def prop(action="add", key="k", value="v", evidence="", target=None, kind="fact",
         applies_when="", sensitive=None, durability="persistent", valid_until=None, task_ref=""):
    return {"action": action, "key": key, "value": value, "evidence": evidence, "target": target,
            "kind": kind, "applies_when": applies_when, "sensitive": sensitive or [],
            "durability": durability, "valid_until": valid_until, "task_ref": task_ref}


def extraction(*props):
    return {"memories": list(props)}


def database_url(path) -> str:
    """A SQLite file, or with TEST_DATABASE_URL a Postgres schema of its own, so the suite can run on either."""
    server = os.environ.get("TEST_DATABASE_URL", "")
    if not server:
        return f"sqlite:///{path}"
    import psycopg

    schema = "t_" + hashlib.sha256(str(path).encode()).hexdigest()[:20]
    with psycopg.connect(server, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
    return f"{server}{'&' if '?' in server else '?'}options=-csearch_path%3D{schema}"


sqlite_only = pytest.mark.skipif(bool(os.environ.get("TEST_DATABASE_URL")),
                                 reason="reads the SQLite file itself; test_postgres.py has the Postgres version")


@pytest.fixture
def make_services(tmp_path):
    def _make(mode="sync", llm=None, embedder=None, db_name="m.db", persistent_checkpoints=False):
        cfg = Settings(database_url=database_url(tmp_path / db_name),
                       checkpoint_db_path=str(tmp_path / (db_name + ".ckpt")),
                       llm_provider="mock", extraction_mode=mode)
        return build_services(cfg, llm=llm or ScriptedLLM(), embedder=embedder or HashingEmbedder(),
                              in_memory_checkpoints=not persistent_checkpoints)
    return _make


@pytest.fixture
def svc(make_services):
    s = make_services()
    yield s
    s.engine.shutdown()
