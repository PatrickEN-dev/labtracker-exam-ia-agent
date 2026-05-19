"""Unit tests for the service layer."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.services.embedding_service import EmbeddingService
from src.services.ingest_service import IngestService
from src.services.reconcile_service import ReconcileInputError, ReconcileService


# --- EmbeddingService -------------------------------------------------------


def _make_db_for_embeddings(stored_signature="local:test-model:384"):
    db = MagicMock()
    db.ingest_log.get_embedding_signature.return_value = stored_signature
    db.theme_stats.pending_embeddings.return_value = []
    db.theme_stats.all_for_embedding.return_value = []
    db.questions.all_for_embedding.return_value = []
    db.questions.pending_embeddings.return_value = []
    return db


def _mock_embedder():
    emb = MagicMock()
    emb.embed_batch.side_effect = lambda texts: [[0.1] * 4 for _ in texts]
    return emb


def test_ensure_theme_stats_embeddings_no_change_no_pending(monkeypatch):
    from src.services import embedding_service

    db = _make_db_for_embeddings("local:all-MiniLM-L6-v2:384")
    embedder = _mock_embedder()
    monkeypatch.setattr(
        embedding_service,
        "get_settings",
        lambda: type("S", (), {"embedding_signature": "local:all-MiniLM-L6-v2:384"})(),
    )
    svc = EmbeddingService(db, embedder)
    svc.ensure_theme_stats_embeddings()

    db.theme_stats.pending_embeddings.assert_called_once()
    db.theme_stats.all_for_embedding.assert_not_called()
    embedder.embed_batch.assert_not_called()


def test_ensure_theme_stats_embeddings_only_fills_pending(monkeypatch):
    from src.services import embedding_service

    db = _make_db_for_embeddings("local:test:384")
    db.theme_stats.pending_embeddings.return_value = [
        {"id": 1, "tema": "Trauma", "subtema": "Choque"},
        {"id": 2, "tema": "Asma", "subtema": None},
    ]
    monkeypatch.setattr(
        embedding_service,
        "get_settings",
        lambda: type("S", (), {"embedding_signature": "local:test:384"})(),
    )

    embedder = _mock_embedder()
    svc = EmbeddingService(db, embedder)
    svc.ensure_theme_stats_embeddings()

    embedder.embed_batch.assert_called_once()
    db.theme_stats.update_embeddings_batch.assert_called_once()


def test_ensure_theme_stats_embeddings_full_reembed_on_model_change(monkeypatch):
    from src.services import embedding_service

    db = _make_db_for_embeddings("local:old-model:384")
    db.theme_stats.all_for_embedding.return_value = [
        {"id": 1, "tema": "T", "subtema": None}
    ]
    db.questions.all_for_embedding.return_value = [
        {"id": 10, "raw_text": "q", "tema_normalized": "T", "subtema_normalized": None}
    ]
    monkeypatch.setattr(
        embedding_service,
        "get_settings",
        lambda: type("S", (), {"embedding_signature": "openai:new-model:768"})(),
    )

    embedder = _mock_embedder()
    svc = EmbeddingService(db, embedder)
    svc.ensure_theme_stats_embeddings()

    db.theme_stats.all_for_embedding.assert_called_once()
    db.questions.all_for_embedding.assert_called_once()
    db.ingest_log.set_embedding_signature.assert_called_once_with(
        "openai:new-model:768"
    )


def test_ensure_question_embeddings_for_pending_skips_when_none():
    db = _make_db_for_embeddings()
    embedder = _mock_embedder()
    svc = EmbeddingService(db, embedder)
    count = svc.ensure_question_embeddings_for_pending()

    assert count == 0
    embedder.embed_batch.assert_not_called()


def test_ensure_question_embeddings_for_pending_updates_batch():
    db = _make_db_for_embeddings()
    db.questions.pending_embeddings.return_value = [
        {
            "id": 5,
            "raw_text": "What is X?",
            "tema_normalized": "Tema",
            "subtema_normalized": "Subtema",
        }
    ]
    embedder = _mock_embedder()
    svc = EmbeddingService(db, embedder)
    count = svc.ensure_question_embeddings_for_pending()

    assert count == 1
    db.questions.update_embeddings_batch.assert_called_once()


# --- IngestService ----------------------------------------------------------


def test_ingest_questions_skips_when_hash_known(tmp_path, monkeypatch):
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"not really a pdf")

    db = MagicMock()
    db.ingest_log.file_already_ingested.return_value = True

    embeddings = MagicMock()
    svc = IngestService(db, embeddings)

    result = svc.ingest_questions_pdf(pdf, institution="ACME")

    assert result.skipped
    db.questions.upsert.assert_not_called()
    embeddings.ensure_question_embeddings_for_pending.assert_not_called()


def test_ingest_questions_extracts_and_records(tmp_path, monkeypatch):
    from src.services import ingest_service

    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"not really a pdf")

    db = MagicMock()
    db.ingest_log.file_already_ingested.return_value = False
    db.questions.upsert.return_value = 3

    monkeypatch.setattr(ingest_service, "file_hash", lambda p: "abc123")
    monkeypatch.setattr(
        ingest_service,
        "extract_questions",
        lambda path, institution, year: [{"raw_text": "q"}],
    )

    embeddings = MagicMock()
    svc = IngestService(db, embeddings)

    result = svc.ingest_questions_pdf(pdf, institution="ACME", year=2024)

    assert not result.skipped
    assert result.rows_added == 3
    embeddings.ensure_question_embeddings_for_pending.assert_called_once()
    db.ingest_log.record_ingest.assert_called_once_with("x.pdf", "abc123", 3)


def test_ingest_stats_extracts_and_records(tmp_path, monkeypatch):
    from src.services import ingest_service

    pdf = tmp_path / "stats.pdf"
    pdf.write_bytes(b"not really a pdf")

    db = MagicMock()
    db.ingest_log.file_already_ingested.return_value = False
    db.theme_stats.upsert.return_value = 5

    monkeypatch.setattr(ingest_service, "file_hash", lambda p: "h")
    monkeypatch.setattr(
        ingest_service,
        "extract_theme_stats",
        lambda path, institution: [{"tema": "T"}],
    )

    embeddings = MagicMock()
    svc = IngestService(db, embeddings)
    result = svc.ingest_theme_stats_pdf(pdf, institution="ACME")

    assert result.rows_added == 5
    embeddings.ensure_theme_stats_embeddings.assert_called_once()


# --- ReconcileService -------------------------------------------------------


def test_reconcile_workbook_raises_on_invalid_input(tmp_path, monkeypatch):
    from src.services import reconcile_service

    monkeypatch.setattr(
        reconcile_service,
        "read_excel",
        lambda p: (_ for _ in ()).throw(ValueError("no tema column")),
    )

    db = MagicMock()
    embedder = MagicMock()
    embeddings = MagicMock()
    svc = ReconcileService(db, embedder, embeddings)

    bad = tmp_path / "bad.xlsx"
    bad.write_bytes(b"")
    with pytest.raises(ReconcileInputError):
        svc.reconcile_workbook(bad)


def test_reconcile_workbook_writes_output(tmp_path, monkeypatch):
    from src.services import reconcile_service

    monkeypatch.setattr(reconcile_service, "read_excel", lambda p: [{"tema": "X"}])
    monkeypatch.setattr(reconcile_service, "reconcile_all", lambda *a, **kw: [])
    monkeypatch.setattr(reconcile_service, "reverse_coverage", lambda *a, **kw: [])

    written: dict = {}

    def fake_write(rows, out_path, also_csv=False, reverse_rows=None):
        written["path"] = Path(out_path)
        return Path(out_path)

    monkeypatch.setattr(reconcile_service, "write_excel", fake_write)

    db = MagicMock()
    embedder = MagicMock()
    embeddings = MagicMock()
    svc = ReconcileService(db, embedder, embeddings)

    input_path = tmp_path / "in.xlsx"
    input_path.write_bytes(b"")
    output = tmp_path / "ranking.xlsx"

    result = svc.reconcile_workbook(input_path, output_path=output)

    assert result.output_path == output
    embeddings.ensure_theme_stats_embeddings.assert_called_once()
    embeddings.get_catalog.assert_called_once()
    assert written["path"] == output


def test_reconcile_prewarms_embedder_with_unique_queries(tmp_path, monkeypatch):
    """The pre-warm should embed each unique query exactly once."""
    from src.services import reconcile_service

    rows = [
        {"tema": "Trauma", "subtema": "Abordagem inicial", "equivalencia": None},
        {"tema": "Trauma", "subtema": "Abordagem inicial", "equivalencia": None},
        {"tema": "Diabetes", "subtema": None, "equivalencia": "Diabetes mellitus"},
    ]
    monkeypatch.setattr(reconcile_service, "read_excel", lambda p: rows)
    monkeypatch.setattr(reconcile_service, "reconcile_all", lambda *a, **kw: [])
    monkeypatch.setattr(reconcile_service, "reverse_coverage", lambda *a, **kw: [])
    monkeypatch.setattr(reconcile_service, "write_excel", lambda *a, **kw: tmp_path / "out.xlsx")

    embedder = MagicMock()
    embedder.embed_batch.return_value = [[0.0]] * 50

    db = MagicMock()
    embeddings = MagicMock()
    svc = ReconcileService(db, embedder, embeddings)

    input_path = tmp_path / "in.xlsx"
    input_path.write_bytes(b"")
    svc.reconcile_workbook(input_path, output_path=tmp_path / "out.xlsx")

    embedder.embed_batch.assert_called_once()
    queries = embedder.embed_batch.call_args[0][0]
    # No duplicates
    assert len(queries) == len(set(queries))
    # Contains the equivalencia signal
    assert any("Diabetes mellitus" in q for q in queries)


def test_reconcile_installs_catalog_during_pipeline(tmp_path, monkeypatch):
    """Inside the pipeline call, db.theme_stats must point to the catalog."""
    from src.services import reconcile_service

    observed = {"theme_stats_was_catalog": False}
    sentinel_catalog = MagicMock(name="catalog")

    def fake_reconcile_all(rows, embedder, db, llm_judge=None):
        observed["theme_stats_was_catalog"] = db.theme_stats is sentinel_catalog
        return []

    monkeypatch.setattr(reconcile_service, "read_excel", lambda p: [{"tema": "X"}])
    monkeypatch.setattr(reconcile_service, "reconcile_all", fake_reconcile_all)
    monkeypatch.setattr(reconcile_service, "reverse_coverage", lambda *a, **kw: [])
    monkeypatch.setattr(reconcile_service, "write_excel", lambda *a, **kw: tmp_path / "out.xlsx")

    # Use a real DBClient-like object so use_theme_stats actually swaps.
    class _FakeDB:
        def __init__(self):
            self.theme_stats = MagicMock(name="original-repo")

        def use_theme_stats(self, lookup):
            from contextlib import contextmanager

            @contextmanager
            def _ctx():
                orig = self.theme_stats
                self.theme_stats = lookup
                try:
                    yield
                finally:
                    self.theme_stats = orig

            return _ctx()

    db = _FakeDB()
    embedder = MagicMock()
    embedder.embed_batch.return_value = []
    embeddings = MagicMock()
    embeddings.get_catalog.return_value = sentinel_catalog
    svc = ReconcileService(db, embedder, embeddings)

    input_path = tmp_path / "in.xlsx"
    input_path.write_bytes(b"")
    svc.reconcile_workbook(input_path, output_path=tmp_path / "out.xlsx")

    assert observed["theme_stats_was_catalog"] is True
    # And the original repo is restored after the pipeline exits.
    assert db.theme_stats is not sentinel_catalog
