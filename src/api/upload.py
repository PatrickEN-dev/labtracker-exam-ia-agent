"""Shared upload helpers for the API routers."""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import HTTPException, UploadFile

from src.config import get_settings


async def save_upload(file: UploadFile, suffix: str) -> Path:
    """Persist an UploadFile to a temp path, enforcing the size limit."""
    max_bytes = get_settings().max_upload_bytes
    content = await file.read()
    if len(content) > max_bytes:
        max_mb = get_settings().max_upload_mb
        raise HTTPException(
            status_code=413, detail=f"File too large (max {max_mb}MB)"
        )
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp.write(content)
    tmp.close()
    return Path(tmp.name)
