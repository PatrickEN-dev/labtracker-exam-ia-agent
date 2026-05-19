"""Database connection management.

Keeps responsibility limited to: open/close the psycopg connection, expose a
thread-safe lock for write paths, and run SQL migrations from the project's
sql/ directory.
"""

from __future__ import annotations

import threading
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from src.config import get_settings
from src.utils.logging import logger


class ConnectionManager:
    """Owns the single psycopg connection used across the app.

    psycopg connections are not thread-safe for concurrent writes/reads on the
    same cursor, so we serialise actual DB calls with a re-entrant lock. The
    lock is exposed via `with manager.lock():` for callers that need to wrap
    a multi-statement critical section.
    """

    def __init__(self, dsn: str | None = None) -> None:
        self._dsn = dsn or get_settings().database_url
        self._conn: psycopg.Connection | None = None
        self._lock = threading.RLock()

    def connect(self) -> "ConnectionManager":
        if self._conn is None:
            self._conn = psycopg.connect(
                self._dsn, row_factory=dict_row, autocommit=True
            )
            logger.info("Connected to database")
        return self

    @property
    def conn(self) -> psycopg.Connection:
        if self._conn is None:
            self.connect()
        assert self._conn is not None
        return self._conn

    def lock(self) -> threading.RLock:
        return self._lock

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def run_migrations(self, sql_dir: Path | None = None) -> None:
        sql_dir = sql_dir or get_settings().sql_dir
        if not sql_dir.exists():
            logger.warning("SQL dir not found: %s", sql_dir)
            return
        files = sorted(sql_dir.glob("*.sql"))
        for f in files:
            logger.info("Running migration: %s", f.name)
            self.conn.execute(f.read_text(encoding="utf-8"))
        logger.info("All migrations applied")
