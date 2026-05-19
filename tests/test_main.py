from __future__ import annotations

import io
import logging

import pandas as pd
from fastapi.testclient import TestClient

from src.api.dependencies import get_reconcile_service
from src.main import app

client = TestClient(app)


def _make_excel(df: pd.DataFrame) -> io.BytesIO:
    buf = io.BytesIO()
    df.to_excel(buf, index=False, engine="openpyxl")
    buf.seek(0)
    return buf


def test_reconcile_missing_file_returns_422(caplog):
    caplog.set_level(logging.ERROR)
    response = client.post("/reconcile", data={})
    assert response.status_code == 422
    assert "field required" in response.text.lower()


def test_reconcile_invalid_excel_returns_400(monkeypatch):
    """An xlsx without the 'tema' column must return 400 with a clear detail."""
    from src.api.routers import reconcile as reconcile_router

    class _StubService:
        def reconcile_workbook(self, *args, **kwargs):
            from src.services.reconcile_service import ReconcileInputError

            raise ReconcileInputError("Excel file bad.xlsx must have a 'tema' column")

    app.dependency_overrides[get_reconcile_service] = lambda: _StubService()

    try:
        df = pd.DataFrame({"foo": [1, 2, 3]})
        buf = _make_excel(df)
        files = {
            "file": (
                "bad.xlsx",
                buf,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        }
        resp = client.post("/reconcile", files=files)
        assert resp.status_code == 400
        assert "could not parse excel" in resp.json()["detail"].lower()
    finally:
        app.dependency_overrides.pop(get_reconcile_service, None)


def test_reconcile_valid_file_success(tmp_path, caplog):
    from src.services.reconcile_service import ReconcileOutput

    out = tmp_path / "ranking.xlsx"
    out.write_bytes(b"FAKEXLSX")

    class _StubService:
        def reconcile_workbook(self, *args, **kwargs):
            return ReconcileOutput(output_path=out, rows=[], reverse_rows=[])

    app.dependency_overrides[get_reconcile_service] = lambda: _StubService()

    try:
        df = pd.DataFrame({"tema": ["A", "B"]})
        buf = _make_excel(df)
        files = {
            "file": (
                "good.xlsx",
                buf,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        }
        caplog.set_level(logging.INFO)
        resp = client.post("/reconcile", files=files)
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith(
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    finally:
        app.dependency_overrides.pop(get_reconcile_service, None)
