"""Pydantic schemas for anomaly detection endpoints."""

from typing import Optional
from pydantic import BaseModel, Field


class AnomalyPredictRequest(BaseModel):
    email_count: float = Field(..., ge=0, description="Monthly email count")
    avg_recipients: float = Field(..., ge=0, description="Average recipients per email")
    unique_recipients: float = Field(..., ge=0, description="Unique recipients in the month")
    after_hours_pct: float = Field(..., ge=0, le=100, description="After-hours email percentage (0-100)")
    avg_body_length: float = Field(..., ge=0, description="Average email body length in characters")


class AnomalyPredictResponse(BaseModel):
    anomaly_score: float
    is_anomaly: bool
    explanation: str
    note: str
