"""FastAPI dependency providers.

Lazily build and cache the heavy singletons (DB connection, embedder model)
so test code can override them via `app.dependency_overrides`.
"""

from __future__ import annotations

from functools import lru_cache

from src.db.client import DBClient
from src.embeddings.embedder import BaseEmbedder, Embedder
from src.services.embedding_service import EmbeddingService
from src.services.ingest_service import IngestService
from src.services.reconcile_service import ReconcileService


@lru_cache(maxsize=1)
def get_db() -> DBClient:
    # Lazy: actual psycopg.connect() happens on first .conn access. This keeps
    # request-time dep resolution cheap and avoids reaching the DB for requests
    # that fail validation before the handler runs.
    return DBClient()


@lru_cache(maxsize=1)
def get_embedder() -> BaseEmbedder:
    return Embedder.create()


def get_embedding_service() -> EmbeddingService:
    return EmbeddingService(get_db(), get_embedder())


def get_ingest_service() -> IngestService:
    return IngestService(get_db(), get_embedding_service())


def get_reconcile_service() -> ReconcileService:
    return ReconcileService(get_db(), get_embedder(), get_embedding_service())


def reset_singletons() -> None:
    """Drop all cached singletons (tests + reload scenarios)."""
    get_db.cache_clear()
    get_embedder.cache_clear()
