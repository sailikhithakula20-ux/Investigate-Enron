"""Pydantic schemas for email and overview endpoints."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    service: str
    data_available: bool


class TopEmployeeItem(BaseModel):
    email: str
    sent_count: int = 0
    received_count: int = 0


class EmployeeProfileResponse(BaseModel):
    email: str
    sent_count: int = 0
    received_count: int = 0
    network_metrics: Optional[Dict[str, Any]] = None
    anomalies_flagged: int = 0
