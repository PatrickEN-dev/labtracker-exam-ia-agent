"""PDF ingestion endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.responses import JSONResponse

from src.api.dependencies import get_ingest_service
from src.api.upload import save_upload
from src.services.ingest_service import IngestService

router = APIRouter(prefix="/ingest", tags=["ingest"])


@router.post("/pdf")
async def ingest_pdf(
    file: UploadFile = File(...),
    institution: str = "unknown",
    year: int | None = None,
    service: IngestService = Depends(get_ingest_service),
):
    tmp_path = await save_upload(file, ".pdf")
    try:
        result = service.ingest_questions_pdf(
            tmp_path,
            original_filename=file.filename,
            institution=institution,
            year=year,
        )
        if result.skipped:
            return JSONResponse({"message": result.message, "skipped": True})
        return {
            "message": "Ingested successfully",
            "questions_added": result.rows_added,
        }
    finally:
        tmp_path.unlink(missing_ok=True)


@router.post("/stats")
async def ingest_stats(
    file: UploadFile = File(...),
    institution: str = "unknown",
    service: IngestService = Depends(get_ingest_service),
):
    tmp_path = await save_upload(file, ".pdf")
    try:
        result = service.ingest_theme_stats_pdf(
            tmp_path,
            original_filename=file.filename,
            institution=institution,
        )
        if result.skipped:
            return JSONResponse({"message": result.message, "skipped": True})
        return {
            "message": "Theme stats ingested",
            "stats_added": result.rows_added,
        }
    finally:
        tmp_path.unlink(missing_ok=True)
