"""Database facade that composes the focused repositories.

Keeps the public surface used by older callers stable while delegating
work to ConnectionManager + repository classes:

  - questions.upsert(), .pending_embeddings(), .hybrid_search(), ...
  - theme_stats.get_exact(), .find_best_fts(), .semantic_search(), ...
  - ingest_log.file_already_ingested(), .record_ingest(), ...

New code should depend on the individual repositories directly; this facade
exists for HTTP/CLI handlers that want a single entry point.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Any, TYPE_CHECKING

import psycopg

from src.db.connection import ConnectionManager
from src.db.repositories import (
    IngestLogRepository,
    QuestionsRepository,
    ThemeStatsRepository,
)

if TYPE_CHECKING:
    from src.retriever.theme_stats_catalog import ThemeStatsCatalog


class DBClient:
    def __init__(
        self,
        dsn: str | None = None,
        *,
        connection: ConnectionManager | None = None,
    ) -> None:
        self._connection = connection or ConnectionManager(dsn)
        self.questions = QuestionsRepository(self._connection)
        self.theme_stats = ThemeStatsRepository(self._connection)
        self.ingest_log = IngestLogRepository(self._connection)

    # -- connection lifecycle -------------------------------------------------

    def connect(self) -> "DBClient":
        self._connection.connect()
        return self

    def close(self) -> None:
        self._connection.close()
        self.clear_cache()

    @property
    def conn(self) -> psycopg.Connection:
        return self._connection.conn

    @property
    def _lock(self) -> threading.RLock:
        """Exposed for legacy callers; new code should not reach in here."""
        return self._connection.lock()

    @property
    def connection(self) -> ConnectionManager:
        return self._connection

    def run_migrations(self) -> None:
        self._connection.run_migrations()

    def clear_cache(self) -> None:
        if hasattr(self.theme_stats, "clear_cache"):
            self.theme_stats.clear_cache()

    @contextmanager
    def use_theme_stats(self, lookup):
        """Temporarily swap the theme_stats repo for an alternative lookup.

        Used by ReconcileService to install an in-memory ThemeStatsCatalog
        for the duration of a reconciliation, so the matcher cascade hits
        RAM instead of Postgres. Restores the original repo on exit.
        """
        original = self.theme_stats
        self.theme_stats = lookup
        try:
            yield
        finally:
            self.theme_stats = original

    # -- questions -------------------------------------------------------------

    def upsert_questions(self, questions: list[dict[str, Any]]) -> int:
        return self.questions.upsert(questions)

    def get_questions_without_embeddings(self) -> list[dict]:
        return self.questions.pending_embeddings()

    def update_embedding(self, question_id: int, embedding: list[float]) -> None:
        self.questions.update_embedding(question_id, embedding)

    def hybrid_search(
        self,
        query_embedding: list[float],
        query_text: str,
        top_k: int = 5,
        alpha: float = 0.7,
        beta: float = 0.3,
    ) -> list[dict]:
        return self.questions.hybrid_search(
            query_embedding, query_text, top_k, alpha, beta
        )

    # -- ingest log ------------------------------------------------------------

    def file_already_ingested(self, file_hash: str) -> bool:
        return self.ingest_log.file_already_ingested(file_hash)

    def record_ingest(self, file_name: str, file_hash: str, row_count: int) -> None:
        self.ingest_log.record_ingest(file_name, file_hash, row_count)

    # -- theme stats -----------------------------------------------------------

    def upsert_theme_stats(self, rows: list[dict[str, Any]]) -> int:
        return self.theme_stats.upsert(rows)

    def get_theme_stat(
        self,
        tema: str,
        subtema: str | None = None,
        institution: str | None = None,
    ) -> dict | None:
        return self.theme_stats.get_exact(tema, subtema, institution)

    def find_best_theme_stat(
        self, query: str, institution: str | None = None
    ) -> dict | None:
        return self.theme_stats.find_best_fts(query, institution)

    def get_subtemas_for_tema(
        self, tema: str, institution: str | None = None
    ) -> list[dict]:
        return self.theme_stats.get_subtemas_for_tema(tema, institution)

    def search_theme_stats_fts(self, query: str, limit: int = 10) -> list[dict]:
        return self.theme_stats.search_fts(query, limit)

    def get_theme_stats_without_embeddings(self) -> list[dict]:
        return self.theme_stats.pending_embeddings()

    def update_theme_stat_embedding(
        self, stat_id: int, embedding: list[float]
    ) -> None:
        self.theme_stats.update_embedding(stat_id, embedding)

    def update_theme_stat_embeddings_batch(
        self, updates: list[tuple[int, list[float]]]
    ) -> None:
        self.theme_stats.update_embeddings_batch(updates)

    def semantic_search_theme_stats(
        self,
        query_embedding: list[float],
        query_text: str,
        top_k: int = 5,
        alpha: float = 0.7,
        beta: float = 0.3,
    ) -> list[dict]:
        return self.theme_stats.semantic_search(
            query_embedding, query_text, top_k, alpha, beta
        )

    def get_questions_by_institution(
        self, tema: str, subtema: str | None = None
    ) -> dict[str, int]:
        return self.theme_stats.get_questions_by_institution(tema, subtema)

    def get_all_theme_stats(self) -> list[dict]:
        return self.theme_stats.get_all()
