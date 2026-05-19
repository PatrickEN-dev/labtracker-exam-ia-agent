"""Tracks which files have been ingested and metadata such as the active
embedding model. Backed by the `ingest_log` table.
"""

from __future__ import annotations

from src.db.connection import ConnectionManager
from src.utils.logging import logger

EMBEDDING_MODEL_KEY = "__embedding_model__"


class IngestLogRepository:
    def __init__(self, conn: ConnectionManager) -> None:
        self._conn = conn

    def file_already_ingested(self, file_hash: str) -> bool:
        row = self._conn.conn.execute(
            "SELECT id FROM ingest_log WHERE file_hash = %s", (file_hash,)
        ).fetchone()
        return row is not None

    def record_ingest(self, file_name: str, file_hash: str, row_count: int) -> None:
        self._conn.conn.execute(
            "INSERT INTO ingest_log (file_name, file_hash, row_count) "
            "VALUES (%s, %s, %s) ON CONFLICT (file_hash) DO NOTHING",
            (file_name, file_hash, row_count),
        )

    def get_embedding_signature(self) -> str | None:
        try:
            with self._conn.lock():
                row = self._conn.conn.execute(
                    "SELECT file_name FROM ingest_log WHERE file_hash = %s LIMIT 1",
                    (EMBEDDING_MODEL_KEY,),
                ).fetchone()
            return row["file_name"] if row else None
        except Exception as exc:
            logger.warning("[ingest_log] failed to read embedding signature: %s", exc)
            return None

    def set_embedding_signature(self, signature: str) -> None:
        try:
            with self._conn.lock():
                self._conn.conn.execute(
                    "INSERT INTO ingest_log (file_name, file_hash, row_count) "
                    "VALUES (%s, %s, 0) "
                    "ON CONFLICT (file_hash) DO UPDATE SET file_name = EXCLUDED.file_name",
                    (signature, EMBEDDING_MODEL_KEY),
                )
        except Exception as exc:
            logger.warning("[ingest_log] failed to record embedding signature: %s", exc)
