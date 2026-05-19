"""Command-line entry points. Mirrors the HTTP API via the same service layer."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.db.client import DBClient
from src.embeddings.embedder import Embedder
from src.services.embedding_service import EmbeddingService
from src.services.ingest_service import IngestService
from src.services.llm_judge_factory import create_llm_judge
from src.services.reconcile_service import ReconcileService
from src.utils.logging import logger


def _build_services() -> tuple[DBClient, EmbeddingService, IngestService, ReconcileService]:
    db = DBClient().connect()
    embedder = Embedder.create()
    embeddings = EmbeddingService(db, embedder)
    ingest = IngestService(db, embeddings)
    reconcile = ReconcileService(db, embedder, embeddings)
    return db, embeddings, ingest, reconcile


def cmd_migrate(_args: argparse.Namespace) -> None:
    db = DBClient().connect()
    db.run_migrations()
    db.close()
    logger.info("Migrations applied successfully")


def cmd_ingest_pdf(args: argparse.Namespace) -> None:
    db, _, ingest, _ = _build_services()
    try:
        result = ingest.ingest_questions_pdf(
            Path(args.file),
            institution=args.institution,
            year=args.year,
        )
        if result.skipped:
            logger.info("File already ingested, skipping: %s", args.file)
        else:
            logger.info("Ingested %d questions from %s", result.rows_added, args.file)
    finally:
        db.close()


def cmd_ingest_stats(args: argparse.Namespace) -> None:
    db, _, ingest, _ = _build_services()
    try:
        result = ingest.ingest_theme_stats_pdf(
            Path(args.file),
            institution=args.institution,
        )
        if result.skipped:
            logger.info("File already ingested, skipping: %s", args.file)
        else:
            logger.info(
                "Ingested %d theme stats from %s", result.rows_added, args.file
            )
    finally:
        db.close()


def cmd_reconcile(args: argparse.Namespace) -> None:
    db, _, _, reconcile_service = _build_services()
    try:
        llm_judge = create_llm_judge() if args.use_llm else None
        if args.use_llm and llm_judge:
            logger.info("[reconcile] LLM judge enabled")

        output = reconcile_service.reconcile_workbook(
            Path(args.input),
            output_path=Path(args.output) if args.output else None,
            also_csv=args.csv,
            llm_judge=llm_judge,
        )
        logger.info("Output written to %s", output.output_path)
    finally:
        db.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="exam-cli", description="Exam Reconciler CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("migrate")

    p_ingest = sub.add_parser("ingest-pdf")
    p_ingest.add_argument("--file", required=True)
    p_ingest.add_argument("--institution", default="unknown")
    p_ingest.add_argument("--year", type=int, default=None)

    p_stats = sub.add_parser("ingest-stats")
    p_stats.add_argument("--file", required=True)
    p_stats.add_argument("--institution", default="unknown")

    p_rec = sub.add_parser("reconcile")
    p_rec.add_argument("--input", required=True)
    p_rec.add_argument("--output", default=None)
    p_rec.add_argument("--csv", action="store_true")
    p_rec.add_argument(
        "--use-llm",
        action="store_true",
        help="Enable LLM-as-Judge for low-confidence matches (requires OPENAI_API_KEY)",
    )

    return parser


COMMANDS = {
    "migrate": cmd_migrate,
    "ingest-pdf": cmd_ingest_pdf,
    "ingest-stats": cmd_ingest_stats,
    "reconcile": cmd_reconcile,
}


def main() -> None:
    args = build_parser().parse_args()
    COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
