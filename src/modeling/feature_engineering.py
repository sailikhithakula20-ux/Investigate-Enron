"""Employee-month behavioral feature engineering for unsupervised anomaly detection."""

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set
import pandas as pd

from src.data.storage import iter_parquet_batches
from src.utils.helpers import get_logger
from src.utils.paths import CLEANED_DIR, CONFIG, TABLES_DIR

logger = get_logger(__name__)

FEATURE_COLUMNS: List[str] = [
    "email_count",
    "avg_recipients",
    "unique_recipients",
    "after_hours_pct",
    "avg_body_length",
]


def build_employee_month_features_from_df(
    df: pd.DataFrame,
    after_hours_start: int = 19,
    after_hours_end: int = 7,
) -> pd.DataFrame:
    """Aggregate a cleaned email DataFrame into employee-month behavioral features."""
    if df.empty:
        return pd.DataFrame(columns=["employee", "year_month"] + FEATURE_COLUMNS)

    work = df.dropna(subset=["date_utc"]).copy()
    work = work[work["from_email"].fillna("") != ""]
    if work.empty:
        return pd.DataFrame(columns=["employee", "year_month"] + FEATURE_COLUMNS)

    work["year_month"] = pd.to_datetime(work["date_utc"], utc=True).dt.strftime("%Y-%m")
    work["is_after_hours"] = (
        (work["hour"] >= after_hours_start) | (work["hour"] < after_hours_end)
    ).astype(int)

    agg_state: Dict[tuple, Dict[str, Any]] = defaultdict(
        lambda: {
            "email_count": 0,
            "total_recipients": 0,
            "unique_rec_set": set(),
            "after_hours_count": 0,
            "total_body_length": 0,
        }
    )

    for row in work.itertuples(index=False):
        key = (row.from_email, row.year_month)
        st = agg_state[key]
        st["email_count"] += 1
        st["total_recipients"] += int(row.recipient_count or 0)
        st["after_hours_count"] += int(row.is_after_hours)
        st["total_body_length"] += int(row.body_length or 0)
        for col_vals in (row.to_emails, row.cc_emails, row.bcc_emails):
            if col_vals is not None:
                st["unique_rec_set"].update(col_vals)

    rows = []
    for (emp, ym), st in sorted(agg_state.items()):
        cnt = st["email_count"]
        rows.append(
            {
                "employee": emp,
                "year_month": ym,
                "email_count": int(cnt),
                "avg_recipients": round(st["total_recipients"] / cnt, 3),
                "unique_recipients": len(st["unique_rec_set"]),
                "after_hours_pct": round((st["after_hours_count"] / cnt) * 100.0, 2),
                "avg_body_length": round(st["total_body_length"] / cnt, 2),
            }
        )
    return pd.DataFrame(rows)


def build_employee_month_features(
    cleaned_dir: Path = CLEANED_DIR,
    tables_dir: Path = TABLES_DIR,
) -> pd.DataFrame:
    """Stream all cleaned Parquet batches and compute corpus-wide employee-month features."""
    anom_cfg = CONFIG.get("anomaly_detection", {})
    ah_start = int(anom_cfg.get("after_hours_start", 19))
    ah_end = int(anom_cfg.get("after_hours_end", 7))
    min_year = int(CONFIG.get("cleaning", {}).get("min_year", 1997))
    max_year = int(CONFIG.get("cleaning", {}).get("max_year", 2003))

    agg_state: Dict[tuple, Dict[str, Any]] = defaultdict(
        lambda: {
            "email_count": 0,
            "total_recipients": 0,
            "unique_rec_set": set(),
            "after_hours_count": 0,
            "total_body_length": 0,
        }
    )

    cols = [
        "date_utc", "year", "hour", "from_email",
        "to_emails", "cc_emails", "bcc_emails",
        "recipient_count", "body_length",
    ]
    for batch_df in iter_parquet_batches(cleaned_dir, prefix="cleaned_emails", columns=cols):
        valid = batch_df.dropna(subset=["date_utc", "year"]).copy()
        valid = valid[(valid["year"] >= min_year) & (valid["year"] <= max_year)]
        valid = valid[valid["from_email"].fillna("") != ""]
        if valid.empty:
            continue

        valid["year_month"] = pd.to_datetime(valid["date_utc"], utc=True).dt.strftime("%Y-%m")
        valid["is_after_hours"] = (
            (valid["hour"] >= ah_start) | (valid["hour"] < ah_end)
        ).astype(int)

        for row in valid.itertuples(index=False):
            key = (row.from_email, row.year_month)
            st = agg_state[key]
            st["email_count"] += 1
            st["total_recipients"] += int(row.recipient_count or 0)
            st["after_hours_count"] += int(row.is_after_hours)
            st["total_body_length"] += int(row.body_length or 0)
            for col_vals in (row.to_emails, row.cc_emails, row.bcc_emails):
                if col_vals is not None:
                    st["unique_rec_set"].update(col_vals)

    rows = []
    for (emp, ym), st in sorted(agg_state.items()):
        cnt = st["email_count"]
        rows.append(
            {
                "employee": emp,
                "year_month": ym,
                "email_count": int(cnt),
                "avg_recipients": round(st["total_recipients"] / cnt, 3),
                "unique_recipients": len(st["unique_rec_set"]),
                "after_hours_pct": round((st["after_hours_count"] / cnt) * 100.0, 2),
                "avg_body_length": round(st["total_body_length"] / cnt, 2),
            }
        )

    feat_df = pd.DataFrame(rows, columns=["employee", "year_month"] + FEATURE_COLUMNS)
    tables_dir.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(tables_dir / "employee_month_features.csv", index=False)
    logger.info("Built %d employee-month feature rows", len(feat_df))
    return feat_df
