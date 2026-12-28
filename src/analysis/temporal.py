"""Temporal communication trend analysis over cleaned Enron Parquet batches."""

from pathlib import Path
from typing import Any, Dict, Optional
import pandas as pd
import plotly.express as px

from src.data.storage import iter_parquet_batches
from src.utils.helpers import get_logger, save_json
from src.utils.paths import CLEANED_DIR, CONFIG, FIGURES_DIR, FINDINGS_DIR, TABLES_DIR

logger = get_logger(__name__)


def run_temporal_analysis(
    cleaned_dir: Path = CLEANED_DIR,
    tables_dir: Path = TABLES_DIR,
    figures_dir: Path = FIGURES_DIR,
    findings_dir: Path = FINDINGS_DIR,
    min_year: Optional[int] = None,
    max_year: Optional[int] = None,
) -> Dict[str, Any]:
    """Aggregate yearly, monthly, daily, and hourly email volumes and save tables/charts."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    findings_dir.mkdir(parents=True, exist_ok=True)

    if min_year is None:
        min_year = int(CONFIG.get("cleaning", {}).get("min_year", 1997))
    if max_year is None:
        max_year = int(CONFIG.get("cleaning", {}).get("max_year", 2003))

    yearly_counts: Dict[int, int] = {}
    monthly_counts: Dict[str, int] = {}
    daily_counts: Dict[str, int] = {}
    hourly_counts: Dict[int, int] = {h: 0 for h in range(24)}

    for batch_df in iter_parquet_batches(
        cleaned_dir, prefix="cleaned_emails", columns=["date_utc", "year", "month", "day", "hour"]
    ):
        valid = batch_df.dropna(subset=["date_utc", "year"]).copy()
        valid = valid[(valid["year"] >= min_year) & (valid["year"] <= max_year)]
        if valid.empty:
            continue

        for y, cnt in valid["year"].value_counts().items():
            yearly_counts[int(y)] = yearly_counts.get(int(y), 0) + int(cnt)

        ym_series = valid["date_utc"].dt.strftime("%Y-%m")
        for ym, cnt in ym_series.value_counts().items():
            monthly_counts[str(ym)] = monthly_counts.get(str(ym), 0) + int(cnt)

        ymd_series = valid["date_utc"].dt.strftime("%Y-%m-%d")
        for ymd, cnt in ymd_series.value_counts().items():
            daily_counts[str(ymd)] = daily_counts.get(str(ymd), 0) + int(cnt)

        for h, cnt in valid["hour"].dropna().value_counts().items():
            hourly_counts[int(h)] = hourly_counts.get(int(h), 0) + int(cnt)

    yearly_df = pd.DataFrame(
        sorted(yearly_counts.items()), columns=["year", "email_count"]
    )
    monthly_df = pd.DataFrame(
        sorted(monthly_counts.items()), columns=["year_month", "email_count"]
    )
    daily_df = pd.DataFrame(
        sorted(daily_counts.items()), columns=["date", "email_count"]
    )
    hourly_df = pd.DataFrame(
        sorted(hourly_counts.items()), columns=["hour", "email_count"]
    )

    yearly_df.to_csv(tables_dir / "temporal_yearly.csv", index=False)
    monthly_df.to_csv(tables_dir / "temporal_monthly.csv", index=False)
    daily_df.to_csv(tables_dir / "temporal_daily.csv", index=False)
    hourly_df.to_csv(tables_dir / "temporal_hourly.csv", index=False)

    if not monthly_df.empty:
        fig_m = px.line(
            monthly_df,
            x="year_month",
            y="email_count",
            markers=True,
            title="Monthly Email Volume Over Time",
        )
        fig_m.write_html(str(figures_dir / "temporal_monthly.html"))

    if not hourly_df.empty:
        fig_h = px.bar(
            hourly_df,
            x="hour",
            y="email_count",
            title="Hourly Email Activity (UTC)",
        )
        fig_h.write_html(str(figures_dir / "temporal_hourly.html"))

    peak_month = (
        monthly_df.sort_values("email_count", ascending=False).iloc[0].to_dict()
        if not monthly_df.empty
        else None
    )
    summary = {
        "years_covered": yearly_df["year"].tolist() if not yearly_df.empty else [],
        "total_in_range": int(yearly_df["email_count"].sum()) if not yearly_df.empty else 0,
        "peak_month": peak_month,
    }
    save_json(summary, findings_dir / "temporal_summary.json")
    logger.info("Temporal analysis complete: %s", summary)
    return summary
