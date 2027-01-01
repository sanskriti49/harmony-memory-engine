"""Accounts for a shared server: a username, a password, and a workspace that is kept.

Guests and accounts use the same kind of workspace. Signing up claims the guest's workspace instead of
copying it, so nothing has to move and nothing is lost. From then on only the account can open it.
Passwords are stored as salted scrypt hashes, and sign-in cookies only as SHA-256 hashes.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Optional

SESSION_DAYS = 60
FAILURES, FAILURE_WINDOW_S = 10, 15 * 60
SIGN_UPS_PER_HOUR = 60
_USERNAME = re.compile(r"[a-z0-9][a-z0-9._+@-]{2,63}")
_OBVIOUS = {"password", "password1", "12345678", "123456789", "1234567890", "qwertyuiop", "iloveyou", "11111111", "harmony123"}
_N, _R, _P = 2**14, 8, 5  # 16 MB a time, so a small server can do it

_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS accounts (
        account_id TEXT PRIMARY KEY,
        username TEXT NOT NULL UNIQUE,
        password TEXT NOT NULL,
        workspace TEXT NOT NULL UNIQUE,
        profiles TEXT NOT NULL DEFAULT '[]',
        created_at DOUBLE PRECISION NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS sessions (
        token_hash TEXT PRIMARY KEY,
        account_id TEXT NOT NULL REFERENCES accounts(account_id) ON DELETE CASCADE,
        expires_at DOUBLE PRECISION NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS guests (
        workspace TEXT PRIMARY KEY,
        seen_at DOUBLE PRECISION NOT NULL
    )""",
]


class AccountError(ValueError):
    """A sign-in problem, worded for the person signing in."""

    def __init__(self, message: str, status: int = 422) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Account:
    account_id: str
    username: str
    workspace: str
    profiles: list[str] = field(default_factory=list)


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=n, r=r, p=p, maxmem=256 * n * r, dklen=32)


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Accounts:
    def __init__(self, repo: Any) -> None:
        self.repo = repo
        self._hashing = threading.Semaphore(2)
        self._lock = threading.Lock()
        self._failures: OrderedDict[str, deque[float]] = OrderedDict()
        self._sign_ups: deque[float] = deque()
        with repo.transaction() as conn:
            for statement in _SCHEMA:
                conn.execute(statement)
            conn.execute("DELETE FROM sessions WHERE expires_at < ?", (time.time(),))
        self._decoy = self._hash(secrets.token_hex(16))

    # --- passwords ---

    def _hash(self, password: str) -> str:
        salt = secrets.token_bytes(16)
        with self._hashing:
            return f"{_N}${_R}${_P}${salt.hex()}${_scrypt(password, salt, _N, _R, _P).hex()}"

    def _matches(self, password: str, stored: str) -> bool:
        n, r, p, salt, wanted = stored.split("$")
        with self._hashing:
            found = _scrypt(password, bytes.fromhex(salt), int(n), int(r), int(p))
        return hmac.compare_digest(found, bytes.fromhex(wanted))

    @staticmethod
    def _check_new_password(password: str, username: str) -> None:
        if len(password) < 8:
            raise AccountError("Use at least 8 characters for the password.")
        if password.lower() in _OBVIOUS or password.lower() == username:
            raise AccountError("That password is too easy to guess. Try a few unrelated words.")

    def _verify(self, username: str, password: str) -> Any:
        """The account's row if the password is right. Repeated failures for one name have to wait."""
        now = time.monotonic()
        with self._lock:
            recent = self._failures.get(username, deque())
            while recent and now - recent[0] > FAILURE_WINDOW_S:
                recent.popleft()
            if len(recent) >= FAILURES:
                raise AccountError("Too many tries. Wait 15 minutes, then try again.", 429)
            # Counted before checking, so many tries at the same moment can't slip past the limit.
            recent.append(now)
            self._failures[username] = recent
            self._failures.move_to_end(username)
            while len(self._failures) > 5000:
                self._failures.popitem(last=False)
        with self.repo._connect() as conn:
            row = conn.execute("SELECT * FROM accounts WHERE username = ?", (username,)).fetchone()
        # An unknown name does the same work as a known one, so timing doesn't show which names exist.
        if self._matches(password, row["password"] if row else self._decoy) and row:
            with self._lock:
                self._failures.pop(username, None)
            return row
        raise AccountError("That username and password don't match.", 401)

    # --- signing up and in ---

    def sign_up(self, username: str, password: str, workspace: str, profiles: list[str]) -> str:
        """Create an account around the workspace this person is already using. Returns a sign-in token."""
        name = username.strip().lower()
        if not _USERNAME.fullmatch(name):
            raise AccountError("Use 3 or more letters or numbers for the username. Dots, dashes and underscores are fine too.")
        self._check_new_password(password, name)
        now = time.monotonic()
        with self._lock:
            while self._sign_ups and now - self._sign_ups[0] > 3600:
                self._sign_ups.popleft()
            if len(self._sign_ups) >= SIGN_UPS_PER_HOUR:
                raise AccountError("Lots of people are signing up right now. Try again in a little while.", 429)
            self._sign_ups.append(now)
        hashed, account_id = self._hash(password), str(uuid.uuid4())
        with self.repo.transaction() as conn:
            if conn.execute("SELECT 1 FROM accounts WHERE username = ?", (name,)).fetchone():
                raise AccountError("That username is taken. Try another, or sign in if it's yours.", 409)
            if not workspace or conn.execute("SELECT 1 FROM accounts WHERE workspace = ?", (workspace,)).fetchone():
                workspace = secrets.token_hex(12)
            conn.execute("INSERT INTO accounts VALUES (?, ?, ?, ?, ?, ?)",
                         (account_id, name, hashed, workspace, json.dumps(profiles), time.time()))
            return self._new_session(conn, account_id)

    def sign_in(self, username: str, password: str) -> str:
        row = self._verify(username.strip().lower(), password)
        with self.repo.transaction() as conn:
            return self._new_session(conn, row["account_id"])

    @staticmethod
    def _new_session(conn: Any, account_id: str) -> str:
        token = secrets.token_urlsafe(32)
        conn.execute("INSERT INTO sessions VALUES (?, ?, ?)", (_digest(token), account_id, time.time() + SESSION_DAYS * 86400))
        return token

    def sign_out(self, token: str) -> None:
        with self.repo.transaction() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_digest(token),))

    # --- who is asking ---

    def signed_in(self, token: str) -> Optional[Account]:
        if not token:
            return None
        with self.repo._connect() as conn:
            row = conn.execute("SELECT a.* FROM sessions s JOIN accounts a USING (account_id) WHERE s.token_hash = ? AND s.expires_at > ?",
                               (_digest(token), time.time())).fetchone()
        return Account(row["account_id"], row["username"], row["workspace"], json.loads(row["profiles"])) if row else None

    def claimed(self, workspace: str) -> bool:
        with self.repo._connect() as conn:
            return conn.execute("SELECT 1 FROM accounts WHERE workspace = ?", (workspace,)).fetchone() is not None

    def workspaces(self) -> set[str]:
        with self.repo._connect() as conn:
            return {row["workspace"] for row in conn.execute("SELECT workspace FROM accounts")}

    # --- guests, who are remembered for a while even if the server restarts ---

    def guest_seen(self, workspace: str) -> None:
        with self.repo.transaction() as conn:
            conn.execute("""INSERT INTO guests (workspace, seen_at) VALUES (?, ?)
                            ON CONFLICT(workspace) DO UPDATE SET seen_at = excluded.seen_at""", (workspace, time.time()))

    def forget_guest(self, workspace: str) -> None:
        with self.repo.transaction() as conn:
            conn.execute("DELETE FROM guests WHERE workspace = ?", (workspace,))

    def recent_guests(self) -> set[str]:
        with self.repo._connect() as conn:
            return {row["workspace"] for row in conn.execute("SELECT workspace FROM guests")}

    def drop_old_guests(self, away_s: float, limit: int) -> None:
        with self.repo.transaction() as conn:
            conn.execute("DELETE FROM guests WHERE seen_at < ?", (time.time() - away_s,))
            conn.execute("DELETE FROM guests WHERE workspace NOT IN (SELECT workspace FROM guests ORDER BY seen_at DESC LIMIT ?)", (limit,))

    # --- looking after an account ---

    def save_profiles(self, account: Account, profiles: list[str]) -> None:
        with self.repo.transaction() as conn:
            conn.execute("UPDATE accounts SET profiles = ? WHERE account_id = ?", (json.dumps(profiles), account.account_id))

    def change_password(self, account: Account, current: str, new: str) -> str:
        """Also signs out every other device. Returns a new token for this one."""
        self._verify(account.username, current)
        self._check_new_password(new, account.username)
        return self._set_password(account.account_id, new)

    def _set_password(self, account_id: str, new: str) -> str:
        hashed = self._hash(new)
        with self.repo.transaction() as conn:
            conn.execute("UPDATE accounts SET password = ? WHERE account_id = ?", (hashed, account_id))
            conn.execute("DELETE FROM sessions WHERE account_id = ?", (account_id,))
            conn.execute("DELETE FROM push_devices WHERE user_id LIKE (SELECT 'demo-' || workspace || ? FROM accounts WHERE account_id = ?)",
                         ("-%", account_id))  # a device that is signed out stops getting reminders
            return self._new_session(conn, account_id)

    def reset_password(self, username: str, new: str) -> None:
        """For whoever runs the server, when someone has forgotten theirs."""
        name = username.strip().lower()
        with self.repo._connect() as conn:
            row = conn.execute("SELECT account_id FROM accounts WHERE username = ?", (name,)).fetchone()
        if row is None:
            raise AccountError(f"There is no account called {name}.")
        self._check_new_password(new, name)
        self.sign_out(self._set_password(row["account_id"], new))
        with self._lock:
            self._failures.pop(name, None)

    def close_account(self, account: Account, password: str) -> None:
        self._verify(account.username, password)
        with self.repo.transaction() as conn:
            conn.execute("DELETE FROM accounts WHERE account_id = ?", (account.account_id,))
