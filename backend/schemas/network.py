"""Pydantic schemas for network analysis endpoints."""

from typing import Any, Dict, List
from pydantic import BaseModel


class NetworkSummaryResponse(BaseModel):
    nodes: int = 0
    edges: int = 0
    density: float = 0.0
    communities: int = 0
    top_subgraph_nodes: int = 0
    top_subgraph_edges: int = 0


class EmployeeNetworkResponse(BaseModel):
    employee: str
    metrics: Dict[str, Any]
    top_outgoing: List[Dict[str, Any]]
    top_incoming: List[Dict[str, Any]]
