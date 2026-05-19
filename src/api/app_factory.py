"""FastAPI app factory.

Keeps `main.py` minimal — it only re-exports `app` for `uvicorn src.main:app`.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.exception_handlers import register_exception_handlers
from src.api.middleware import RequestLoggingMiddleware
from src.api.routers import embeddings, health, ingest, reconcile
from src.config import get_settings
from src.utils.logging import configure_logging, logger


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        logger.info("Starting Exam Reconciler API")
        logger.info(
            "Embeddings provider: %s | DB: %s",
            settings.embeddings_provider,
            "supabase" if settings.use_supabase else "direct-postgres",
        )
        yield

    app = FastAPI(title="Exam Reconciler", version="0.2.0", lifespan=lifespan)
    app.add_middleware(RequestLoggingMiddleware)
    register_exception_handlers(app)

    app.include_router(health.router)
    app.include_router(ingest.router)
    app.include_router(reconcile.router)
    app.include_router(embeddings.router)

    return app
