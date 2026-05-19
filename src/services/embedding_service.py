"""Embedding maintenance — generate/refresh vectors for theme_stats & questions.

Centralises:
  - detecting when the embedding model has changed since last ingest
  - filling in NULL embeddings for new rows
  - regenerating ALL embeddings when the model changed
  - batched updates to avoid loading the whole table at once
  - building / invalidating the in-memory ThemeStatsCatalog
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from src.config import get_settings
from src.retriever.theme_stats_catalog import ThemeStatsCatalog
from src.utils.logging import logger

if TYPE_CHECKING:
    from src.db.client import DBClient
    from src.embeddings.embedder import BaseEmbedder

_QUESTION_BATCH_SIZE = 100


class EmbeddingService:
    """Coordinates embedding upkeep across theme_stats and questions.

    Also owns the lifecycle of the in-memory ThemeStatsCatalog so callers
    don't have to think about cache invalidation themselves.
    """

    def __init__(self, db: "DBClient", embedder: "BaseEmbedder") -> None:
        self._db = db
        self._embedder = embedder
        self._catalog: ThemeStatsCatalog | None = None
        self._catalog_lock = threading.Lock()

    # -- public API ------------------------------------------------------------

    def ensure_theme_stats_embeddings(self) -> None:
        """Make sure every theme_stat has a current-model embedding.

        Triggers a full re-embed when the configured model differs from the
        one that produced the stored vectors (embeddings from different
        models live in incompatible vector spaces).
        """
        if self._model_changed():
            logger.warning(
                "[embeddings] model changed since last run — regenerating all"
            )
            self.reembed_all()
            return

        pending = self._db.theme_stats.pending_embeddings()
        if not pending:
            return
        logger.info(
            "[embeddings] generating embeddings for %d new theme_stats", len(pending)
        )
        self._embed_theme_stats(pending)
        self.invalidate_catalog()

    def reembed_all(self) -> dict[str, int]:
        """Drop existing embeddings and regenerate for every row."""
        stats = self._db.theme_stats.all_for_embedding()
        if stats:
            logger.info("[reembed] regenerating %d theme_stats vectors", len(stats))
            self._embed_theme_stats(stats)

        questions = self._db.questions.all_for_embedding()
        if questions:
            logger.info("[reembed] regenerating %d question vectors", len(questions))
            self._embed_questions_batched(questions)

        self._db.clear_cache()
        self.invalidate_catalog()
        self._db.ingest_log.set_embedding_signature(get_settings().embedding_signature)
        logger.info(
            "[reembed] complete: %d theme_stats + %d questions",
            len(stats),
            len(questions),
        )
        return {
            "theme_stats_updated": len(stats),
            "questions_updated": len(questions),
        }

    def ensure_question_embeddings_for_pending(self) -> int:
        """Fill in NULL embeddings for newly-ingested questions only."""
        pending = self._db.questions.pending_embeddings()
        if not pending:
            return 0
        texts = [
            self._question_text(q["tema_normalized"], q["subtema_normalized"], q["raw_text"])
            for q in pending
        ]
        embeddings = self._embedder.embed_batch(texts)
        updates = [(q["id"], emb) for q, emb in zip(pending, embeddings)]
        self._db.questions.update_embeddings_batch(updates)
        return len(updates)

    # -- catalog management ----------------------------------------------------

    def get_catalog(self) -> ThemeStatsCatalog:
        """Return the in-memory catalog, building it on first use."""
        if self._catalog is None:
            with self._catalog_lock:
                if self._catalog is None:
                    logger.info("[catalog] building in-memory theme_stats index")
                    self._catalog = ThemeStatsCatalog.build(self._db.theme_stats)
        return self._catalog

    def invalidate_catalog(self) -> None:
        """Drop the cached catalog. Call this after any write to theme_stats."""
        with self._catalog_lock:
            self._catalog = None

    # -- internal helpers ------------------------------------------------------

    def _model_changed(self) -> bool:
        stored = self._db.ingest_log.get_embedding_signature()
        if stored is None:
            return True
        return stored != get_settings().embedding_signature

    @staticmethod
    def _stat_text(tema: str, subtema: str | None) -> str:
        return f"{tema} {subtema or ''}".strip()

    @staticmethod
    def _question_text(
        tema: str | None, subtema: str | None, raw_text: str
    ) -> str:
        return f"{tema or ''} {subtema or ''} {raw_text}".strip()

    def _embed_theme_stats(self, rows: list[dict]) -> None:
        texts = [self._stat_text(r["tema"], r.get("subtema")) for r in rows]
        embeddings = self._embedder.embed_batch(texts)
        updates = [(r["id"], emb) for r, emb in zip(rows, embeddings)]
        self._db.theme_stats.update_embeddings_batch(updates)

    def _embed_questions_batched(self, rows: list[dict]) -> None:
        for i in range(0, len(rows), _QUESTION_BATCH_SIZE):
            chunk = rows[i : i + _QUESTION_BATCH_SIZE]
            texts = [
                self._question_text(
                    r.get("tema_normalized"),
                    r.get("subtema_normalized"),
                    r["raw_text"],
                )
                for r in chunk
            ]
            embeddings = self._embedder.embed_batch(texts)
            updates = [(r["id"], emb) for r, emb in zip(chunk, embeddings)]
            self._db.questions.update_embeddings_batch(updates)
            logger.info(
                "[reembed] questions batch %d-%d done",
                i,
                min(i + _QUESTION_BATCH_SIZE, len(rows)),
            )
