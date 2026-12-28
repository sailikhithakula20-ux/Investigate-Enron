"""Descriptive statistical utilities for email communication metrics."""

from typing import Dict
import numpy as np
import pandas as pd


def compute_series_summary(values: pd.Series) -> Dict[str, float]:
    """Compute descriptive statistics (count, mean, median, std, min, max, p95) for a numeric Series."""
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if clean.empty:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "p95": 0.0,
        }
    return {
        "count": int(len(clean)),
        "mean": round(float(clean.mean()), 2),
        "median": round(float(clean.median()), 2),
        "std": round(float(clean.std(ddof=1)) if len(clean) > 1 else 0.0, 2),
        "min": round(float(clean.min()), 2),
        "max": round(float(clean.max()), 2),
        "p95": round(float(np.percentile(clean, 95)), 2),
    }
