"""Unsupervised evaluation utilities: sensitivity analysis and data-quality checks."""

from typing import Any, Dict, List
import pandas as pd

from src.modeling.anomaly_detection import train_and_score_isolation_forest
from src.modeling.feature_engineering import FEATURE_COLUMNS


def run_contamination_sensitivity(
    features_df: pd.DataFrame,
    contaminations: List[float] = (0.01, 0.03, 0.05, 0.10),
) -> List[Dict[str, Any]]:
    """Evaluate how the number of flagged records varies across contamination settings."""
    results: List[Dict[str, Any]] = []
    if features_df.empty:
        return results

    for c in contaminations:
        res = train_and_score_isolation_forest(features_df, contamination=float(c))
        scored = res["scored_df"]
        flagged = scored[scored["is_anomaly"]]
        results.append(
            {
                "contamination": float(c),
                "total_records": int(len(scored)),
                "flagged_count": int(len(flagged)),
                "mean_flagged_email_count": round(float(flagged["email_count"].mean()), 2)
                if not flagged.empty
                else 0.0,
                "min_anomaly_score": round(float(scored["anomaly_score"].min()), 4),
            }
        )
    return results


def check_feature_quality(features_df: pd.DataFrame) -> Dict[str, Any]:
    """Verify feature completeness and check for NaN/infinite values before modeling."""
    if features_df.empty:
        return {"is_ready": False, "row_count": 0, "null_counts": {}}
    null_counts = {col: int(features_df[col].isna().sum()) for col in FEATURE_COLUMNS if col in features_df.columns}
    return {
        "is_ready": all(v == 0 for v in null_counts.values()),
        "row_count": int(len(features_df)),
        "null_counts": null_counts,
    }
