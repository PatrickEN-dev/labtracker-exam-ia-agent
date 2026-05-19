"""Centralised logger for the project.

The level is read from `LOG_LEVEL` at first import. Call `configure_logging()`
to re-apply the level later (e.g. when settings change at startup).

Importantly, we do NOT call `logging.basicConfig` with DEBUG at module load
because that turns on debug logging for every dependency (psycopg, urllib3,
openai, etc.) and floods the output. Instead we configure only our own
logger and add a stream handler if none exists.
"""

from __future__ import annotations

import logging
import os
import sys

_LOGGER_NAME = "exam_reconciler"
_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


def _parse_level(name: str | None) -> int:
    if not name:
        return logging.INFO
    try:
        return getattr(logging, name.upper())
    except AttributeError:
        return logging.INFO


def configure_logging(level: str | None = None) -> logging.Logger:
    """Configure the project logger. Idempotent.

    Args:
        level: optional level name (DEBUG/INFO/WARNING/ERROR). Falls back to
            the LOG_LEVEL env var when omitted.
    """
    resolved = _parse_level(level or os.getenv("LOG_LEVEL"))
    project_logger = logging.getLogger(_LOGGER_NAME)
    project_logger.setLevel(resolved)

    if not project_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_FORMAT))
        project_logger.addHandler(handler)
        project_logger.propagate = False

    return project_logger


logger = configure_logging()
