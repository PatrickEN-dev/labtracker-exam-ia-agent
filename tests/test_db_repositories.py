"""Tests for the focused DB repository classes.

The psycopg connection is replaced by a MagicMock so the tests do not need a
running Postgres instance.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.db.repositories.ingest_log import IngestLogRepository
from src.db.repositories.questions import QuestionsRepository
from src.db.repositories.theme_stats import ThemeStatsRepository


@pytest.fixture
def mock_conn():
    """A ConnectionManager-shaped mock that just exposes .conn and .lock()."""
    manager = MagicMock()
    manager.conn = MagicMock()
    manager.lock.return_value = _NoOpLock()
    return manager


class _NoOpLock:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


# --- IngestLogRepository ---------------------------------------------------


def test_file_already_ingested_returns_true_when_found(mock_conn):
    mock_conn.conn.execute.return_value.fetchone.return_value = {"id": 1}
    repo = IngestLogRepository(mock_conn)
    assert repo.file_already_ingested("hash123") is True


def test_file_already_ingested_returns_false_when_missing(mock_conn):
    mock_conn.conn.execute.return_value.fetchone.return_value = None
    repo = IngestLogRepository(mock_conn)
    assert repo.file_already_ingested("nope") is False


def test_get_embedding_signature_handles_no_row(mock_conn):
    mock_conn.conn.execute.return_value.fetchone.return_value = None
    repo = IngestLogRepository(mock_conn)
    assert repo.get_embedding_signature() is None


def test_get_embedding_signature_returns_stored_value(mock_conn):
    mock_conn.conn.execute.return_value.fetchone.return_value = {
        "file_name": "openai:big:1536"
    }
    repo = IngestLogRepository(mock_conn)
    assert repo.get_embedding_signature() == "openai:big:1536"


# --- QuestionsRepository ---------------------------------------------------


def test_upsert_questions_counts_rows(mock_conn):
    repo = QuestionsRepository(mock_conn)
    rows = [
        {
            "institution": "X",
            "year": 2024,
            "raw_text": "q1",
            "tema_normalized": "t",
            "subtema_normalized": "s",
            "source_file": "f.pdf",
        }
        for _ in range(3)
    ]
    count = repo.upsert(rows)
    assert count == 3


def test_update_embeddings_batch_skips_empty(mock_conn):
    repo = QuestionsRepository(mock_conn)
    repo.update_embeddings_batch([])
    mock_conn.conn.cursor.assert_not_called()


# --- ThemeStatsRepository --------------------------------------------------


def test_get_exact_caches_results(mock_conn):
    repo = ThemeStatsRepository(mock_conn)
    mock_conn.conn.execute.return_value.fetchone.return_value = {
        "tema": "Trauma",
        "subtema": None,
        "institution": "X",
    }

    first = repo.get_exact("Trauma")
    second = repo.get_exact("trauma")  # case-insensitive cache hit

    assert first == second
    assert mock_conn.conn.execute.call_count == 1


def test_find_best_fts_returns_none_when_no_match(mock_conn):
    repo = ThemeStatsRepository(mock_conn)
    mock_conn.conn.execute.return_value.fetchone.return_value = None
    assert repo.find_best_fts("unknown topic") is None


def test_get_all_caches_and_falls_back(mock_conn):
    repo = ThemeStatsRepository(mock_conn)
    fetched_rows = [{"tema": "T", "subtema": None, "num_questions": 5, "cor_hex": "#000"}]
    mock_conn.conn.execute.return_value.fetchall.return_value = fetched_rows

    first = repo.get_all()
    second = repo.get_all()

    assert first == second
    assert mock_conn.conn.execute.call_count == 1


def test_clear_cache_drops_state(mock_conn):
    repo = ThemeStatsRepository(mock_conn)
    mock_conn.conn.execute.return_value.fetchone.return_value = {"tema": "T"}
    repo.get_exact("T")
    repo.clear_cache()

    mock_conn.conn.execute.return_value.fetchone.return_value = None
    assert repo.get_exact("T") is None
