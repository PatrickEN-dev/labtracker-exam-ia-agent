"""HTTP middleware."""

from __future__ import annotations

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from src.utils.logging import logger


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Logs incoming method + path + content-type at INFO."""

    async def dispatch(self, request: Request, call_next):
        method = request.method
        path = request.url.path
        content_type = request.headers.get("content-type", "none")
        logger.info("[REQUEST] %s %s | content-type=%s", method, path, content_type)
        return await call_next(request)
