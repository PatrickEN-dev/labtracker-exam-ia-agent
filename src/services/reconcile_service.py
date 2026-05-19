"""Reconciliation workflow: input rows → ranked Excel.

Composes the existing aggregator pipeline + Excel exporter so the FastAPI
endpoint and the CLI share one implementation.

Two performance levers applied here:
  1. Builds a ThemeStatsCatalog once per reconcile and installs it as
     `db.theme_stats` for the duration — every match call hits RAM.
  2. Pre-embeds the input queries in a single batched call so the matchers
     see warm embedder cache entries instead of issuing one API call per row.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TYPE_CHECKING

from src.aggregator.consolidate import reconcile_all, reverse_coverage
from src.aggregator.models import ReconciledRow, ReverseRow
from src.config import get_settings
from src.exporters.excel_writer import write_excel
from src.ingest.excel_reader import read_excel
from src.normalize.normalizer import normalize_tema_subtema
from src.utils.logging import logger

if TYPE_CHECKING:
    from src.db.client import DBClient
    from src.embeddings.embedder import BaseEmbedder
    from src.llm.judge import LLMJudge
    from src.services.embedding_service import EmbeddingService


@dataclass
class ReconcileOutput:
    output_path: Path
    rows: list[ReconciledRow]
    reverse_rows: list[ReverseRow]


class ReconcileService:
    def __init__(
        self,
        db: "DBClient",
        embedder: "BaseEmbedder",
        embeddings: "EmbeddingService",
    ) -> None:
        self._db = db
        self._embedder = embedder
        self._embeddings = embeddings

    def reconcile_workbook(
        self,
        input_path: Path,
        *,
        output_path: Path | None = None,
        also_csv: bool = False,
        llm_judge: "LLMJudge | None" = None,
    ) -> ReconcileOutput:
        input_rows = self._read_input(input_path)
        self._embeddings.ensure_theme_stats_embeddings()

        # Hot path: install the in-memory catalog and pre-warm the embedder
        # cache so per-row matching is allocation-only (no DB, no API).
        catalog = self._embeddings.get_catalog()
        self._prewarm_embeddings(input_rows)

        with self._db.use_theme_stats(catalog):
            results, reverse_rows = self._run_pipeline(
                input_rows, llm_judge=llm_judge
            )

        out_path = self._resolve_output_path(output_path)
        write_excel(results, out_path, also_csv=also_csv, reverse_rows=reverse_rows)
        return ReconcileOutput(
            output_path=out_path,
            rows=results,
            reverse_rows=reverse_rows,
        )

    # -- internals -------------------------------------------------------------

    def _read_input(self, path: Path) -> list[dict[str, Any]]:
        try:
            logger.info("[reconcile] reading input from %s", path.name)
            rows = read_excel(path)
            logger.info("[reconcile] parsed %d rows", len(rows))
            return rows
        except Exception as exc:
            logger.exception("[reconcile] failed to read input %s", path.name)
            raise ReconcileInputError(str(exc)) from exc

    def _prewarm_embeddings(self, rows: list[dict[str, Any]]) -> None:
        """Embed every query variant we are likely to need in one batched call.

        Without this the matcher cascade does N embed-then-search round-trips;
        the embedder's internal cache (BaseEmbedder._cache, keyed by lowercased
        text) absorbs them all here so each cascade step downstream is a
        memory lookup.
        """
        texts: set[str] = set()
        for row in rows:
            tema = str(row.get("tema") or "").strip()
            subtema = row.get("subtema")
            equivalencia = row.get("equivalencia")
            norm_tema, norm_sub = normalize_tema_subtema(
                tema, subtema if isinstance(subtema, str) else None
            )

            for candidate in (
                tema,
                norm_tema,
                norm_sub,
                str(subtema or "").strip(),
                str(equivalencia or "").strip(),
            ):
                if candidate:
                    texts.add(candidate)

            if norm_tema and norm_sub:
                texts.add(f"{norm_tema} {norm_sub}")
            if tema and subtema:
                texts.add(f"{tema} {subtema}")

        sanitised = [t for t in texts if t and t.lower() not in ("nan", "none")]
        if not sanitised:
            return
        logger.info(
            "[reconcile] pre-warming embedder cache: %d unique queries", len(sanitised)
        )
        self._embedder.embed_batch(sanitised)

    def _run_pipeline(
        self,
        rows: list[dict[str, Any]],
        *,
        llm_judge: "LLMJudge | None",
    ) -> tuple[list[ReconciledRow], list[ReverseRow]]:
        logger.info("[reconcile] running reconciliation pipeline")
        results = reconcile_all(rows, self._embedder, self._db, llm_judge=llm_judge)
        logger.info(
            "[reconcile] reconciled %d rows; computing reverse coverage", len(results)
        )
        reverse = reverse_coverage(results, self._embedder, self._db)
        logger.info("[reconcile] reverse coverage: %d rows", len(reverse))
        return results, reverse

    def _resolve_output_path(self, output_path: Path | None) -> Path:
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            return output_path
        settings = get_settings()
        settings.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return settings.output_dir / f"ranking_output_{timestamp}.xlsx"


class ReconcileInputError(ValueError):
    """Raised when the input Excel cannot be parsed."""
