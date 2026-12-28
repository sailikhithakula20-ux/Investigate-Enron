"""Email statistics and employee lookup API routes."""

from typing import Any, Dict, List
from fastapi import APIRouter, HTTPException, Query

from backend.data_loader import FINDINGS_DIR, TABLES_DIR, get_json_artifact, read_csv_cached

router = APIRouter(tags=["Email Analysis"])


@router.get("/emails/stats")
def get_email_stats() -> Dict[str, Any]:
    """Return corpus email statistics, top subjects, and top recipients."""
    eda = get_json_artifact(FINDINGS_DIR, "eda_summary.json", default={})
    top_subjects = read_csv_cached(str(TABLES_DIR / "top_subjects.csv"))[:20]
    top_recipients = read_csv_cached(str(TABLES_DIR / "top_recipients.csv"))[:20]
    return {
        "summary": eda,
        "top_subjects": top_subjects,
        "top_recipients": top_recipients,
    }


@router.get("/employees/top")
def get_top_employees(
    limit: int = Query(default=20, ge=1, le=100),
) -> Dict[str, List[Dict[str, Any]]]:
    """Return top email senders and top recipients."""
    senders = read_csv_cached(str(TABLES_DIR / "top_senders.csv"))[:limit]
    recipients = read_csv_cached(str(TABLES_DIR / "top_recipients.csv"))[:limit]
    return {"top_senders": senders, "top_recipients": recipients}


@router.get("/employees/search")
def search_employees(
    q: str = Query(..., min_length=1, description="Substring to match employee email"),
    limit: int = Query(default=25, ge=1, le=100),
) -> List[Dict[str, Any]]:
    """Search employees across network and sender tables."""
    query = q.strip().lower()
    net_rows = read_csv_cached(str(TABLES_DIR / "network_node_metrics.csv"))
    matches = [r for r in net_rows if query in str(r.get("employee", "")).lower()]
    if not matches:
        sender_rows = read_csv_cached(str(TABLES_DIR / "top_senders.csv"))
        matches = [
            {"employee": r.get("email"), "sent_count": r.get("sent_count", 0)}
            for r in sender_rows
            if query in str(r.get("email", "")).lower()
        ]
    return matches[:limit]


@router.get("/employees/{employee_email}")
def get_employee_profile(employee_email: str) -> Dict[str, Any]:
    """Return combined sender, network, and anomaly profile for a single employee."""
    target = employee_email.strip().lower()
    senders = {r.get("email", "").lower(): r.get("sent_count", 0) for r in read_csv_cached(str(TABLES_DIR / "top_senders.csv"))}
    recipients = {r.get("email", "").lower(): r.get("received_count", 0) for r in read_csv_cached(str(TABLES_DIR / "top_recipients.csv"))}
    net_rows = read_csv_cached(str(TABLES_DIR / "network_node_metrics.csv"))
    net_info = next((r for r in net_rows if str(r.get("employee", "")).lower() == target), None)

    anom_rows = read_csv_cached(str(TABLES_DIR / "anomaly_results.csv"))
    emp_anomalies = [r for r in anom_rows if str(r.get("employee", "")).lower() == target]
    flagged_count = sum(1 for r in emp_anomalies if str(r.get("is_anomaly")).lower() == "true" or r.get("is_anomaly") is True)

    if target not in senders and target not in recipients and net_info is None and not emp_anomalies:
        raise HTTPException(status_code=404, detail=f"Employee '{employee_email}' not found in precomputed results.")

    return {
        "email": target,
        "sent_count": int(senders.get(target, 0)),
        "received_count": int(recipients.get(target, 0)),
        "network_metrics": net_info,
        "anomalies_flagged": flagged_count,
        "monthly_records": len(emp_anomalies),
    }
