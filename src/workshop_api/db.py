"""SQLite storage (WAL mode). The service is one asyncio process, so one connection is enough.

Every statement here is small and indexed; they run on the event loop thread and finish in
well under a millisecond, which is simpler and faster than a thread pool for this load.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    username   TEXT PRIMARY KEY,
    table_no   INTEGER NOT NULL,
    name       TEXT NOT NULL,
    token      TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS files (
    id         TEXT PRIMARY KEY,
    owner      TEXT NOT NULL,
    filename   TEXT NOT NULL,
    bytes      INTEGER NOT NULL,
    lines      INTEGER NOT NULL,
    problem    TEXT,              -- first reason the file is not usable for training, or NULL
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS files_owner ON files(owner);
CREATE TABLE IF NOT EXISTS jobs (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    owner       TEXT NOT NULL,
    table_no    INTEGER NOT NULL,
    status      TEXT NOT NULL,
    queue_seq   REAL,             -- order in the queue (lower runs first); NULL when not queued
    file_id     TEXT NOT NULL,
    recipe      TEXT NOT NULL,    -- JSON
    progress    TEXT NOT NULL,    -- JSON
    worker      TEXT,
    created_at  TEXT NOT NULL,
    started_at  TEXT,
    finished_at TEXT,
    adapter     TEXT,
    error       TEXT,
    log_tail    TEXT NOT NULL,    -- JSON list
    requeues    INTEGER NOT NULL DEFAULT 0,
    attempt     INTEGER NOT NULL DEFAULT 0, -- how many times the job was claimed (stale reports are refused)
    updated_at  REAL NOT NULL     -- unix time of the last change (progress, claim, ...)
);
CREATE INDEX IF NOT EXISTS jobs_owner ON jobs(owner, created_at);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, queue_seq);
CREATE TABLE IF NOT EXISTS adapters (
    id         TEXT PRIMARY KEY,  -- "<owner>/<name>" or "shared/<name>"
    owner      TEXT NOT NULL,     -- username or "shared"
    table_no   INTEGER,           -- NULL for shared adapters
    job_id     TEXT,
    recipe     TEXT NOT NULL,     -- JSON
    metrics    TEXT NOT NULL,     -- JSON
    path       TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS adapters_table ON adapters(table_no);
CREATE TABLE IF NOT EXISTS leaderboard (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user       TEXT NOT NULL,
    table_no   INTEGER NOT NULL,
    name       TEXT NOT NULL,
    model      TEXT NOT NULL,
    recipe     TEXT NOT NULL,
    metrics    TEXT NOT NULL,     -- JSON
    notes      TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS leaderboard_table ON leaderboard(table_no);
CREATE TABLE IF NOT EXISTS predictions (
    user       TEXT NOT NULL,
    question   TEXT NOT NULL,
    table_no   INTEGER NOT NULL,
    answer     TEXT NOT NULL,     -- JSON: a string or a number
    created_at TEXT NOT NULL,
    PRIMARY KEY (user, question)
);
CREATE INDEX IF NOT EXISTS predictions_question ON predictions(question);
CREATE TABLE IF NOT EXISTS claude_cache (
    key        TEXT PRIMARY KEY,
    response   TEXT NOT NULL,     -- JSON
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS room_data (
    key        TEXT PRIMARY KEY,  -- e.g. "design_space": what the organisers posted for the room view
    value      TEXT NOT NULL,     -- JSON
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS claude_usage (
    user          TEXT PRIMARY KEY,
    requests      INTEGER NOT NULL DEFAULT 0,
    cache_hits    INTEGER NOT NULL DEFAULT 0,
    input_tokens  INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    errors        INTEGER NOT NULL DEFAULT 0
);
"""


class Database:
    """A thin wrapper over one sqlite3 connection with dict rows."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.conn = sqlite3.connect(str(path), isolation_level=None, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.conn.executescript(SCHEMA)
        self._migrate()
        try:
            path.chmod(0o600)  # the users table holds bearer tokens
        except OSError:
            pass

    def _migrate(self) -> None:
        """Add columns introduced after a database was first created."""
        columns = {r["name"] for r in self.conn.execute("PRAGMA table_info(jobs)").fetchall()}
        if "attempt" not in columns:
            self.conn.execute("ALTER TABLE jobs ADD COLUMN attempt INTEGER NOT NULL DEFAULT 0")
        # Training cache: the key of a run's inputs, whether it was answered from the cache, and the
        # identical earlier run it waits for (single-flight). Adapters keep the key and the adapter
        # vLLM actually serves for them (NULL: themselves).
        # Continued training: an adapter keeps the adapter it started from (`parent`, lineage), and a
        # shared adapter without a training key keeps its archive's checksum (its identity in cache keys).
        # A job that continues an adapter keeps the checksum of the start's archive when it was queued
        # (`init_sha256`); the worker checks the archive it downloads against it.
        added = {
            "jobs": {"train_key": "TEXT", "cached": "INTEGER NOT NULL DEFAULT 0", "follows": "TEXT",
                     "init_sha256": "TEXT"},
            "adapters": {"train_key": "TEXT", "serve_id": "TEXT", "parent": "TEXT", "archive_sha256": "TEXT"},
            "files": {"sha256": "TEXT"},
        }
        for table, wanted in added.items():
            have = {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})").fetchall()}
            for column, kind in wanted.items():
                if column not in have:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
        self.conn.execute("CREATE INDEX IF NOT EXISTS jobs_train_key ON jobs(train_key, status)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS jobs_follows ON jobs(follows)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS adapters_train_key ON adapters(train_key)")

    def close(self) -> None:
        self.conn.close()

    def one(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        """Return the first row as a dict, or None."""
        row = self.conn.execute(sql, params).fetchone()
        return dict(row) if row is not None else None

    def all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """Return every row as a dict."""
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def run(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        """Execute a write and return the number of rows changed."""
        return self.conn.execute(sql, params).rowcount

    def insert(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        """Execute an INSERT and return the new rowid."""
        cur = self.conn.execute(sql, params)
        return int(cur.lastrowid or 0)

    def scalar(self, sql: str, params: tuple[Any, ...] = ()) -> Any:
        """Return the first column of the first row, or None."""
        row = self.conn.execute(sql, params).fetchone()
        return row[0] if row is not None else None


def dumps(value: Any) -> str:
    """Compact, stable JSON for storage."""
    return json.dumps(value, separators=(",", ":"), sort_keys=True)
