"""The same repository on a hosted Postgres database, for servers whose own disk doesn't last.

Every query is shared with SQLiteMemoryRepository. This module supplies the connection, one writer at a time
(what SQLite's BEGIN IMMEDIATE gives), and a schema derived from the SQLite one, so there is a single definition.
Embeddings are kept in process memory once read, because free databases limit how much may be downloaded.
"""

from __future__ import annotations

import selectors
import sqlite3
import tempfile
import time
from collections import OrderedDict
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Iterable, Iterator

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.storage.sqlite_repo import SQLiteMemoryRepository

_WRITER = 7_427_466_391  # any constant: whoever holds this advisory lock is the only writer
_BEGIN = (f"BEGIN; SET LOCAL lock_timeout = '10s'; SET LOCAL idle_in_transaction_session_timeout = '30s'; "
          f"SELECT pg_advisory_xact_lock({_WRITER})")
_VECTORS = ("embedding_json", "aux_embedding_json")
USERS_WITH_VECTORS = 50
WAIT_S = 8  # a sleeping database usually wakes in under a second
_TRUST_FOR_S = 30  # a connection idle for longer is checked first, as the database may have gone to sleep

_TRIGGERS = """
CREATE OR REPLACE FUNCTION keep_memory_version() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN
    INSERT INTO memory_versions (memory_id, revision, value, updated_at)
    VALUES (OLD.memory_id, OLD.revision, OLD.value, OLD.updated_at)
    ON CONFLICT (memory_id, revision) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at;
    RETURN NULL;
END $$;
CREATE OR REPLACE TRIGGER keep_memory_version AFTER UPDATE OF value ON memories
    FOR EACH ROW WHEN (OLD.value <> NEW.value) EXECUTE FUNCTION keep_memory_version();
CREATE OR REPLACE FUNCTION erase_memory_versions() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN
    DELETE FROM memory_versions WHERE memory_id = OLD.memory_id;
    RETURN NULL;
END $$;
CREATE OR REPLACE TRIGGER erase_memory_versions AFTER DELETE ON memories
    FOR EACH ROW EXECUTE FUNCTION erase_memory_versions();
"""


class DatabaseUnavailable(RuntimeError):
    """The database couldn't be opened at startup, worded for whoever runs the server."""


@contextmanager
def _as_sqlite_errors() -> Iterator[None]:
    """The rest of the app handles storage problems as sqlite3 errors, whichever database is behind it."""
    try:
        yield
    except psycopg.IntegrityError as exc:
        raise sqlite3.IntegrityError(type(exc).__name__) from exc
    except psycopg.Error as exc:
        raise sqlite3.OperationalError(type(exc).__name__) from exc


def _clean(params: Iterable[Any]) -> list[Any]:
    return [p.replace("\x00", "") if isinstance(p, str) else p for p in params]  # Postgres text can't hold NUL


class _Connection:
    """The small part of sqlite3.Connection that the repository uses."""

    def __init__(self, raw: psycopg.Connection) -> None:
        self.raw = raw

    def execute(self, sql: str, params: Iterable[Any] = ()) -> psycopg.Cursor:
        with _as_sqlite_errors():
            return self.raw.execute(sql.replace("?", "%s"), _clean(params), binary=True)

    def executemany(self, sql: str, rows: Iterable[Iterable[Any]]) -> None:
        with _as_sqlite_errors(), self.raw.cursor() as cursor:
            cursor.executemany(sql.replace("?", "%s"), [_clean(row) for row in rows])


class _PooledConnection(psycopg.Connection):
    last_used = 0.0


def _check(conn: _PooledConnection) -> None:
    """Asking the database costs a round trip, so do it only if it may have hung up."""
    with selectors.DefaultSelector() as waiting:
        waiting.register(conn, selectors.EVENT_READ)
        said_something = waiting.select(0)  # an idle database only speaks to say goodbye
    if said_something or time.monotonic() - conn.last_used > _TRUST_FOR_S:
        ConnectionPool.check_connection(conn)


def _mark_used(conn: _PooledConnection) -> None:
    conn.last_used = time.monotonic()


def open_pool(url: str) -> ConnectionPool:
    """Connections open when needed and close soon after, so a free database can go to sleep."""
    # Prepared statements stay off because hosted databases often sit behind a transaction pooler.
    settings = {"autocommit": True, "prepare_threshold": None, "row_factory": dict_row, "connect_timeout": WAIT_S,
                "application_name": "harmony"}
    for tries_left in (2, 1, 0):
        try:
            psycopg.connect(url, **settings).close()
            break
        except psycopg.Error as exc:
            if not tries_left:
                raise DatabaseUnavailable(f"Couldn't open the database in DATABASE_URL. {exc}") from None
            time.sleep(2)
    return ConnectionPool(url, connection_class=_PooledConnection, kwargs=settings, min_size=0, max_size=8,
                          max_idle=120, timeout=WAIT_S, reconnect_timeout=WAIT_S, check=_check, configure=_mark_used, reset=_mark_used, open=True)


def _schema() -> str:
    """The SQLite schema in Postgres's words. Columns added in later releases are added to existing tables too."""
    def words(sql: str) -> str:
        # COLLATE "C" compares timestamps byte by byte, as SQLite does.
        return sql.replace(" TEXT", ' TEXT COLLATE "C"')

    with tempfile.TemporaryDirectory() as folder:
        with SQLiteMemoryRepository(Path(folder) / "schema.db")._connect() as conn:
            made = conn.execute("SELECT type, name, sql FROM sqlite_master WHERE type IN ('table', 'index') "
                                "AND sql IS NOT NULL ORDER BY type DESC").fetchall()
            columns = {row["name"]: conn.execute(f"PRAGMA table_info({row['name']})").fetchall()
                       for row in made if row["type"] == "table"}
    statements = []
    for row in made:
        sql = words(row["sql"])
        for vector in _VECTORS:
            sql = sql.replace(f'{vector} TEXT COLLATE "C"', f"{vector} BYTEA")
        statements.append(sql.replace("CREATE TABLE ", "CREATE TABLE IF NOT EXISTS ", 1)
                             .replace("CREATE INDEX ", "CREATE INDEX IF NOT EXISTS ", 1))
        for column in columns.get(row["name"], ()):
            kind = "BYTEA" if column["name"] in _VECTORS else words(f" {column['type']}")
            default = f" DEFAULT {column['dflt_value']}" if column["dflt_value"] is not None else ""
            required = " NOT NULL" if column["notnull"] and default else ""
            statements.append(f"ALTER TABLE {row['name']} ADD COLUMN IF NOT EXISTS {column['name']} {kind}{default}{required}")
    return ";\n".join(statements) + ";\n" + _TRIGGERS


class PostgresMemoryRepository(SQLiteMemoryRepository):
    _FOLD = 'lower({} COLLATE "default")'

    def __init__(self, url: str) -> None:
        self.pool = open_pool(url)
        self._vectors: OrderedDict[str, dict[str, tuple[int, Any, Any]]] = OrderedDict()
        try:
            super().__init__(":memory:")
        except BaseException:
            self.pool.close()
            raise

    def close(self) -> None:
        self.pool.close()

    @contextmanager
    def _borrow(self) -> Iterator[psycopg.Connection]:
        with _as_sqlite_errors():
            raw = self.pool.getconn()
        try:
            yield raw
        finally:
            self.pool.putconn(raw)

    @contextmanager
    def _connect(self) -> Iterator[Any]:
        with self._borrow() as raw:
            yield _Connection(raw)

    @contextmanager
    def transaction(self) -> Iterator[Any]:
        """All or nothing, one writer at a time across every server using this database."""
        with self._borrow() as raw:
            with _as_sqlite_errors():
                raw.execute(_BEGIN)
            try:
                yield _Connection(raw)
                with _as_sqlite_errors():
                    raw.execute("COMMIT")
            except BaseException:
                with suppress(psycopg.Error):
                    raw.rollback()
                raise

    def _init_schema(self) -> None:
        with self.transaction() as conn, _as_sqlite_errors():
            conn.raw.execute(_schema())
            self._columns = ", ".join(
                row["column_name"] for row in conn.execute(
                    "SELECT column_name FROM information_schema.columns WHERE table_schema = current_schema() "
                    "AND table_name = 'memories' ORDER BY ordinal_position")
                if row["column_name"] not in _VECTORS)

    def _tables_with_users(self, conn: Any) -> list[str]:
        return [row["table_name"] for row in conn.execute(
            "SELECT table_name FROM information_schema.columns WHERE table_schema = current_schema() AND column_name = 'user_id'")]

    def _memory_rows(self, conn: Any, which: str, params: tuple) -> list[Any]:
        """Rows without their embeddings, which are downloaded only for memories that are new or changed."""
        user_id = params[0]
        rows = conn.execute(f"SELECT {self._columns} FROM memories {which}", params).fetchall()
        known = self._vectors.get(user_id, {})
        missing = [r["memory_id"] for r in rows if known.get(r["memory_id"], (None,))[0] != r["revision"]]
        fresh = {}
        if missing:
            marks = ",".join("?" * len(missing))
            fresh = {r["memory_id"]: (r["revision"], r["embedding_json"], r["aux_embedding_json"]) for r in conn.execute(
                f"""SELECT memory_id, revision, embedding_json, aux_embedding_json FROM memories
                    WHERE user_id = ? AND memory_id IN ({marks})""", (user_id, *missing))}
        # Only what was just listed is kept, so a forgotten memory's embedding goes too.
        current = {r["memory_id"]: fresh.get(r["memory_id"]) or known.get(r["memory_id"]) or (0, None, None) for r in rows}
        with self._transcript_lock:
            self._vectors[user_id] = current
            self._vectors.move_to_end(user_id)
            while len(self._vectors) > USERS_WITH_VECTORS:
                self._vectors.popitem(last=False)
        return [r | {"embedding_json": current[r["memory_id"]][1], "aux_embedding_json": current[r["memory_id"]][2]} for r in rows]
