"""Endpoints that maintain the embedding indexes."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.dependencies import get_embedding_service
from src.services.embedding_service import EmbeddingService

router = APIRouter(tags=["embeddings"])


@router.post("/reembed")
async def reembed_all(
    service: EmbeddingService = Depends(get_embedding_service),
):
    """Regenerate ALL embeddings using the active model.

    Required after switching providers/models — vectors from different models
    live in incompatible spaces.
    """
    counts = service.reembed_all()
    return {"message": "Re-embedding complete", **counts}
