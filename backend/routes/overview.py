"""General health, overview, and temporal analysis API routes."""

from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Query

from backend.data_loader import FINDINGS_DIR, TABLES_DIR, get_json_artifact, read_csv_cached
from backend.schemas.email import HealthResponse

router = APIRouter(tags=["Overview & Temporal"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return API health status and whether precomputed findings exist."""
    eda_exists = (FINDINGS_DIR / "eda_summary.json").exists()
    return HealthResponse(
        status="ok",
        service="Investigate Enron API",
        data_available=eda_exists,
    )


@router.get("/overview")
def get_overview() -> Dict[str, Any]:
    """Return combined dataset overview, temporal summary, network summary, and anomaly summary."""
    eda = get_json_artifact(FINDINGS_DIR, "eda_summary.json", default={})
    temporal = get_json_artifact(FINDINGS_DIR, "temporal_summary.json", default={})
    network = get_json_artifact(FINDINGS_DIR, "network_summary.json", default={})
    anomaly = get_json_artifact(FINDINGS_DIR, "anomaly_summary.json", default={})
    top_senders = read_csv_cached(str(TABLES_DIR / "top_senders.csv"))[:10]
    monthly = read_csv_cached(str(TABLES_DIR / "temporal_monthly.csv"))

    return {
        "eda": eda,
        "temporal": temporal,
        "network": network,
        "anomaly": anomaly,
        "top_senders": top_senders,
        "monthly_activity": monthly,
    }


@router.get("/temporal/monthly")
def get_temporal_monthly(
    start_month: Optional[str] = Query(default=None, description="Filter YYYY-MM start"),
    end_month: Optional[str] = Query(default=None, description="Filter YYYY-MM end"),
) -> List[Dict[str, Any]]:
    """Return monthly email counts with optional date range filtering."""
    rows = read_csv_cached(str(TABLES_DIR / "temporal_monthly.csv"))
    if start_month:
        rows = [r for r in rows if str(r.get("year_month", "")) >= start_month]
    if end_month:
        rows = [r for r in rows if str(r.get("year_month", "")) <= end_month]
    return rows


@router.get("/temporal/yearly")
def get_temporal_yearly() -> List[Dict[str, Any]]:
    """Return yearly email counts."""
    return read_csv_cached(str(TABLES_DIR / "temporal_yearly.csv"))


@router.get("/temporal/daily")
def get_temporal_daily(limit: int = Query(default=1000, ge=1, le=5000)) -> List[Dict[str, Any]]:
    """Return daily email counts."""
    return read_csv_cached(str(TABLES_DIR / "temporal_daily.csv"))[:limit]


@router.get("/temporal/hourly")
def get_temporal_hourly() -> List[Dict[str, Any]]:
    """Return hourly email counts (UTC)."""
    return read_csv_cached(str(TABLES_DIR / "temporal_hourly.csv"))
