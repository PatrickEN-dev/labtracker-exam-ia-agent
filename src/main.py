"""ASGI entry point used by `uvicorn src.main:app`.

Keeps zero business logic — see `src.api.app_factory` for the wiring.
"""

from __future__ import annotations

from src.api.app_factory import create_app

app = create_app()
