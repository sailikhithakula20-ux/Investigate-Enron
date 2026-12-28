"""Isolation Forest anomaly detection API routes."""

from typing import Any, Dict, Optional
from fastapi import APIRouter, HTTPException, Query

from backend.data_loader import FINDINGS_DIR, TABLES_DIR, get_json_artifact, read_csv_cached
from backend.schemas.anomaly import AnomalyPredictRequest, AnomalyPredictResponse
from src.modeling.anomaly_detection import predict_single_record

router = APIRouter(prefix="/anomalies", tags=["Anomaly Detection"])


@router.get("")
def get_anomalies(
    only_flagged: bool = Query(default=True, description="Return only flagged anomalous records"),
    year_month: Optional[str] = Query(default=None, description="Filter by YYYY-MM"),
    limit: int = Query(default=200, ge=1, le=2000),
) -> Dict[str, Any]:
    """Return anomaly summary and employee-month anomaly records."""
    summary = get_json_artifact(
        FINDINGS_DIR,
        "anomaly_summary.json",
        default={"total_records": 0, "flagged_anomalies": 0},
    )
    rows = read_csv_cached(str(TABLES_DIR / "anomaly_results.csv"))
    if only_flagged:
        rows = [
            r for r in rows
            if r.get("is_anomaly") is True or str(r.get("is_anomaly")).lower() == "true"
        ]
    if year_month:
        rows = [r for r in rows if str(r.get("year_month", "")) == year_month]

    return {
        "summary": summary,
        "records": rows[:limit],
    }


@router.get("/employee/{employee_email}")
def get_employee_anomalies(employee_email: str) -> Dict[str, Any]:
    """Return all monthly anomaly scores for a specific employee."""
    target = employee_email.strip().lower()
    rows = read_csv_cached(str(TABLES_DIR / "anomaly_results.csv"))
    emp_rows = [r for r in rows if str(r.get("employee", "")).lower() == target]
    if not emp_rows:
        raise HTTPException(status_code=404, detail=f"No anomaly records found for '{employee_email}'.")
    return {"employee": target, "records": emp_rows}


@router.post("/predict", response_model=AnomalyPredictResponse)
def predict_anomaly(payload: AnomalyPredictRequest) -> AnomalyPredictResponse:
    """Score a custom employee-month behavioral feature vector using the saved Isolation Forest."""
    try:
        result = predict_single_record(payload.model_dump())
        return AnomalyPredictResponse(**result)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="Trained Isolation Forest model is not available yet. Run the modeling pipeline first.",
        ) from exc
