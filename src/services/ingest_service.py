"""High-level PDF ingestion service.

Wraps the parser → upsert → embed sequence so both HTTP and CLI entry points
have a single call to make.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from src.ingest.pdf_parser import (
    extract_questions,
    extract_theme_stats,
    file_hash,
)
from src.utils.logging import logger

if TYPE_CHECKING:
    from src.db.client import DBClient
    from src.services.embedding_service import EmbeddingService


@dataclass
class IngestResult:
    skipped: bool
    file_name: str
    rows_added: int = 0
    message: str = ""


class IngestService:
    def __init__(self, db: "DBClient", embeddings: "EmbeddingService") -> None:
        self._db = db
        self._embeddings = embeddings

    def ingest_questions_pdf(
        self,
        path: Path,
        *,
        original_filename: str | None = None,
        institution: str = "unknown",
        year: int | None = None,
    ) -> IngestResult:
        file_name = original_filename or path.name
        fhash = file_hash(path)
        if self._db.ingest_log.file_already_ingested(fhash):
            logger.info("[ingest] file already ingested: %s", file_name)
            return IngestResult(
                skipped=True,
                file_name=file_name,
                message=f"File '{file_name}' already ingested",
            )

        questions = extract_questions(path, institution=institution, year=year)
        count = self._db.questions.upsert(questions)
        self._embeddings.ensure_question_embeddings_for_pending()
        self._db.ingest_log.record_ingest(file_name, fhash, count)
        # Questions ingest doesn't write to theme_stats but caches that depend
        # on questions metadata (e.g. embedding signature) may have changed.
        self._embeddings.invalidate_catalog()
        return IngestResult(skipped=False, file_name=file_name, rows_added=count)

    def ingest_theme_stats_pdf(
        self,
        path: Path,
        *,
        original_filename: str | None = None,
        institution: str = "unknown",
    ) -> IngestResult:
        file_name = original_filename or path.name
        fhash = file_hash(path)
        if self._db.ingest_log.file_already_ingested(fhash):
            logger.info("[ingest] file already ingested: %s", file_name)
            return IngestResult(
                skipped=True,
                file_name=file_name,
                message=f"File '{file_name}' already ingested",
            )

        stats = extract_theme_stats(path, institution=institution)
        count = self._db.theme_stats.upsert(stats)
        self._embeddings.ensure_theme_stats_embeddings()
        self._db.ingest_log.record_ingest(file_name, fhash, count)
        # theme_stats rows changed — drop the in-memory catalog so the next
        # /reconcile rebuilds it with the new data.
        self._embeddings.invalidate_catalog()
        return IngestResult(skipped=False, file_name=file_name, rows_added=count)
