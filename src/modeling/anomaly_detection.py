"""Unsupervised anomaly detection using StandardScaler and Isolation Forest."""

from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.modeling.feature_engineering import FEATURE_COLUMNS, build_employee_month_features
from src.utils.helpers import get_logger, save_json
from src.utils.paths import CLEANED_DIR, CONFIG, FIGURES_DIR, FINDINGS_DIR, ISOLATION_FOREST_DIR, TABLES_DIR

logger = get_logger(__name__)


def _explain_row_zscores(z_row: np.ndarray, feature_names: List[str], top_k: int = 3) -> str:
    """Return a human-readable explanation of the features with largest absolute z-scores."""
    order = np.argsort(np.abs(z_row))[::-1][:top_k]
    parts = [f"{feature_names[i]} (z={z_row[i]:+.2f})" for i in order]
    return ", ".join(parts)


def train_and_score_isolation_forest(
    features_df: pd.DataFrame,
    contamination: float = 0.05,
    n_estimators: int = 200,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Fit StandardScaler + IsolationForest and return scored DataFrame and model artifacts."""
    if features_df.empty:
        return {"scored_df": features_df.copy(), "scaler": None, "model": None}

    X = features_df[FEATURE_COLUMNS].fillna(0.0).to_numpy(dtype=float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        contamination=contamination,
        n_estimators=n_estimators,
        random_state=random_state,
    )
    preds = model.fit_predict(X_scaled)
    # decision_function: higher = more normal, negative = more anomalous
    decision_scores = model.decision_function(X_scaled)

    scored = features_df.copy()
    scored["anomaly_score"] = np.round(decision_scores, 6)
    scored["is_anomaly"] = preds == -1
    scored["explanation"] = [
        _explain_row_zscores(X_scaled[i], FEATURE_COLUMNS) for i in range(len(scored))
    ]
    scored = scored.sort_values("anomaly_score", ascending=True).reset_index(drop=True)
    return {"scored_df": scored, "scaler": scaler, "model": model}


def predict_single_record(
    record: Dict[str, float],
    models_dir: Path = ISOLATION_FOREST_DIR,
) -> Dict[str, Any]:
    """Score a single employee-month feature vector using persisted scaler and Isolation Forest."""
    scaler_path = models_dir / "scaler.joblib"
    model_path = models_dir / "isolation_forest.joblib"
    if not scaler_path.exists() or not model_path.exists():
        raise FileNotFoundError("Trained Isolation Forest model artifacts not found.")

    scaler: StandardScaler = joblib.load(scaler_path)
    model: IsolationForest = joblib.load(model_path)

    x = np.array([[float(record.get(col, 0.0)) for col in FEATURE_COLUMNS]], dtype=float)
    x_scaled = scaler.transform(x)
    pred = int(model.predict(x_scaled)[0])
    score = float(model.decision_function(x_scaled)[0])

    return {
        "anomaly_score": round(score, 6),
        "is_anomaly": pred == -1,
        "explanation": _explain_row_zscores(x_scaled[0], FEATURE_COLUMNS),
        "note": "Statistical pattern indicator only; not evidence of misconduct.",
    }


def run_anomaly_detection(
    cleaned_dir: Path = CLEANED_DIR,
    models_dir: Path = ISOLATION_FOREST_DIR,
    tables_dir: Path = TABLES_DIR,
    figures_dir: Path = FIGURES_DIR,
    findings_dir: Path = FINDINGS_DIR,
    contamination: Optional[float] = None,
) -> Dict[str, Any]:
    """Run feature engineering, train Isolation Forest, persist models and results."""
    models_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    findings_dir.mkdir(parents=True, exist_ok=True)

    anom_cfg = CONFIG.get("anomaly_detection", {})
    if contamination is None:
        contamination = float(anom_cfg.get("contamination", 0.05))
    n_estimators = int(anom_cfg.get("n_estimators", 200))
    random_state = int(anom_cfg.get("random_state", 42))

    feat_df = build_employee_month_features(cleaned_dir=cleaned_dir, tables_dir=tables_dir)
    if feat_df.empty:
        summary = {"total_records": 0, "flagged_anomalies": 0, "contamination": contamination}
        save_json(summary, findings_dir / "anomaly_summary.json")
        return summary

    res = train_and_score_isolation_forest(
        feat_df,
        contamination=contamination,
        n_estimators=n_estimators,
        random_state=random_state,
    )
    scored_df: pd.DataFrame = res["scored_df"]
    joblib.dump(res["scaler"], models_dir / "scaler.joblib")
    joblib.dump(res["model"], models_dir / "isolation_forest.joblib")

    scored_df.to_csv(tables_dir / "anomaly_results.csv", index=False)

    flagged = scored_df[scored_df["is_anomaly"]]
    summary = {
        "total_records": int(len(scored_df)),
        "flagged_anomalies": int(len(flagged)),
        "contamination": contamination,
        "unique_flagged_employees": int(flagged["employee"].nunique()) if not flagged.empty else 0,
        "disclaimer": (
            "Isolation Forest identifies statistically unusual communication volume or timing "
            "patterns for further investigation; it does not establish fraud or wrongdoing."
        ),
    }
    save_json(summary, findings_dir / "anomaly_summary.json")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(scored_df["anomaly_score"], bins=40, color="#38bdf8", edgecolor="#0f172a")
    ax.axvline(0.0, color="#f43f5e", linestyle="--", label="Decision Boundary (0.0)")
    ax.set_title("Isolation Forest Anomaly Score Distribution")
    ax.set_xlabel("Anomaly Score (lower = more unusual)")
    ax.set_ylabel("Employee-Month Records")
    ax.legend()
    plt.tight_layout()
    fig.savefig(figures_dir / "anomaly_score_distribution.png", dpi=150)
    plt.close(fig)

    logger.info("Anomaly detection complete: %s", summary)
    return summary
