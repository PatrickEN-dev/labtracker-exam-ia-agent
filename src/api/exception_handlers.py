"""Custom exception handlers wired up in app factory."""

from __future__ import annotations

from fastapi import FastAPI, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.utils.logging import logger


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def _validation_handler(request, exc: RequestValidationError):
        logger.error(
            "request validation failed: %s | method=%s path=%s content-type=%s",
            exc,
            request.method,
            request.url.path,
            request.headers.get("content-type", "none"),
        )
        for error in exc.errors():
            logger.error("  validation error: %s", error)
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": exc.errors()},
        )
