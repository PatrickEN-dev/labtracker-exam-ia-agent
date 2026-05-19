"""Reconciliation endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from src.api.dependencies import get_reconcile_service
from src.api.upload import save_upload
from src.services.llm_judge_factory import create_llm_judge
from src.services.reconcile_service import ReconcileInputError, ReconcileService
from src.utils.logging import logger

_XLSX_MEDIA = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

router = APIRouter(tags=["reconcile"])


@router.post("/reconcile")
async def reconcile(
    file: UploadFile = File(...),
    use_llm: bool = False,
    service: ReconcileService = Depends(get_reconcile_service),
):
    logger.info("/reconcile called with file: %s (use_llm=%s)", file.filename, use_llm)
    tmp_path = await save_upload(file, ".xlsx")

    try:
        llm_judge = create_llm_judge() if use_llm else None
        if use_llm and llm_judge:
            logger.info("[reconcile] LLM judge enabled")

        try:
            output = service.reconcile_workbook(tmp_path, llm_judge=llm_judge)
        except ReconcileInputError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"could not parse excel file: {exc}",
            ) from exc

        return FileResponse(
            path=str(output.output_path),
            filename=output.output_path.name,
            media_type=_XLSX_MEDIA,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
