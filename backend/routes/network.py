"""Network analysis API routes."""

from typing import Any, Dict
from fastapi import APIRouter, HTTPException, Query

from backend.data_loader import FINDINGS_DIR, NETWORK_GRAPHS_DIR, TABLES_DIR, get_json_artifact, read_csv_cached

router = APIRouter(prefix="/network", tags=["Network Analysis"])


@router.get("/summary")
def get_network_summary() -> Dict[str, Any]:
    """Return global graph statistics (nodes, edges, density, communities)."""
    return get_json_artifact(
        FINDINGS_DIR,
        "network_summary.json",
        default={"nodes": 0, "edges": 0, "density": 0.0, "communities": 0},
    )


@router.get("/top")
def get_network_top(limit: int = Query(default=25, ge=1, le=100)) -> Dict[str, Any]:
    """Return top connected employees, top communication pairs, and interactive subgraph."""
    node_metrics = read_csv_cached(str(TABLES_DIR / "network_node_metrics.csv"))[:limit]
    top_pairs = read_csv_cached(str(TABLES_DIR / "network_top_pairs.csv"))[:limit]
    subgraph = get_json_artifact(
        NETWORK_GRAPHS_DIR,
        "top_communication_subgraph.json",
        default={"nodes": [], "edges": []},
    )
    return {
        "top_nodes": node_metrics,
        "top_pairs": top_pairs,
        "subgraph": subgraph,
    }


@router.get("/employee/{employee_email}")
def get_employee_network(employee_email: str) -> Dict[str, Any]:
    """Return centrality metrics and top communication partners for a specific employee."""
    target = employee_email.strip().lower()
    node_metrics = read_csv_cached(str(TABLES_DIR / "network_node_metrics.csv"))
    emp_metrics = next((r for r in node_metrics if str(r.get("employee", "")).lower() == target), None)
    if emp_metrics is None:
        raise HTTPException(status_code=404, detail=f"Employee '{employee_email}' not found in network.")

    pairs = read_csv_cached(str(TABLES_DIR / "network_top_pairs.csv"))
    outgoing = [p for p in pairs if str(p.get("sender", "")).lower() == target][:15]
    incoming = [p for p in pairs if str(p.get("recipient", "")).lower() == target][:15]

    return {
        "employee": target,
        "metrics": emp_metrics,
        "top_outgoing": outgoing,
        "top_incoming": incoming,
    }
