"""Exploratory Data Analysis (EDA) pipeline over cleaned Enron Parquet batches."""

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns

from src.analysis.statistics import compute_series_summary
from src.data.storage import iter_parquet_batches
from src.utils.helpers import get_logger, save_json
from src.utils.paths import CLEANED_DIR, FIGURES_DIR, FINDINGS_DIR, TABLES_DIR

logger = get_logger(__name__)

_EDA_COLUMNS = [
    "message_id",
    "date_utc",
    "from_email",
    "to_emails",
    "cc_emails",
    "bcc_emails",
    "recipient_count",
    "subject",
    "body_length",
    "is_duplicate_message_id",
]


def run_eda(
    cleaned_dir: Path = CLEANED_DIR,
    tables_dir: Path = TABLES_DIR,
    figures_dir: Path = FIGURES_DIR,
    findings_dir: Path = FINDINGS_DIR,
    top_n: int = 25,
) -> Dict[str, Any]:
    """Compute corpus-wide EDA metrics, save tables and visualizations, and return summary."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    findings_dir.mkdir(parents=True, exist_ok=True)

    total_emails = 0
    duplicate_count = 0
    sender_counts: Counter = Counter()
    recipient_counts: Counter = Counter()
    subject_counts: Counter = Counter()
    body_lengths: List[int] = []
    recipient_per_email: List[int] = []
    missing_counts: Counter = Counter()
    min_date = None
    max_date = None

    for batch_df in iter_parquet_batches(cleaned_dir, prefix="cleaned_emails", columns=_EDA_COLUMNS):
        n = len(batch_df)
        total_emails += n
        if "is_duplicate_message_id" in batch_df.columns:
            duplicate_count += int(batch_df["is_duplicate_message_id"].sum())

        valid_dates = batch_df["date_utc"].dropna()
        if not valid_dates.empty:
            b_min, b_max = valid_dates.min(), valid_dates.max()
            min_date = b_min if min_date is None or b_min < min_date else min_date
            max_date = b_max if max_date is None or b_max > max_date else max_date
        missing_counts["date_utc"] += int(batch_df["date_utc"].isna().sum())

        senders = batch_df["from_email"].fillna("")
        missing_counts["from_email"] += int((senders == "").sum())
        sender_counts.update(s for s in senders if s)

        for col in ("to_emails", "cc_emails", "bcc_emails"):
            for rec_list in batch_df[col]:
                if rec_list is not None and len(rec_list) > 0:
                    recipient_counts.update(rec_list)

        subjects = batch_df["subject"].fillna("")
        missing_counts["subject"] += int((subjects == "").sum())
        subject_counts.update(s for s in subjects if s)

        body_lengths.extend(batch_df["body_length"].dropna().astype(int).tolist())
        recipient_per_email.extend(batch_df["recipient_count"].dropna().astype(int).tolist())

    top_senders_df = pd.DataFrame(
        sender_counts.most_common(top_n), columns=["email", "sent_count"]
    )
    least_active_senders_df = pd.DataFrame(
        sender_counts.most_common()[-top_n:][::-1], columns=["email", "sent_count"]
    )
    top_recipients_df = pd.DataFrame(
        recipient_counts.most_common(top_n), columns=["email", "received_count"]
    )
    top_subjects_df = pd.DataFrame(
        subject_counts.most_common(top_n), columns=["subject", "count"]
    )

    top_senders_df.to_csv(tables_dir / "top_senders.csv", index=False)
    least_active_senders_df.to_csv(tables_dir / "least_active_senders.csv", index=False)
    top_recipients_df.to_csv(tables_dir / "top_recipients.csv", index=False)
    top_subjects_df.to_csv(tables_dir / "top_subjects.csv", index=False)

    body_len_stats = compute_series_summary(pd.Series(body_lengths, dtype="float64"))
    rec_stats = compute_series_summary(pd.Series(recipient_per_email, dtype="float64"))

    summary: Dict[str, Any] = {
        "total_emails": total_emails,
        "unique_senders": len(sender_counts),
        "unique_recipients": len(recipient_counts),
        "duplicate_message_ids": duplicate_count,
        "date_range": {
            "start": min_date.isoformat() if min_date is not None else None,
            "end": max_date.isoformat() if max_date is not None else None,
        },
        "missing_values": dict(missing_counts),
        "body_length_stats": body_len_stats,
        "recipient_count_stats": rec_stats,
    }
    save_json(summary, findings_dir / "eda_summary.json")

    _generate_eda_figures(
        top_senders_df=top_senders_df,
        top_recipients_df=top_recipients_df,
        body_lengths=body_lengths,
        figures_dir=figures_dir,
    )
    logger.info("EDA complete: total_emails=%d, unique_senders=%d", total_emails, len(sender_counts))
    return summary


def _generate_eda_figures(
    top_senders_df: pd.DataFrame,
    top_recipients_df: pd.DataFrame,
    body_lengths: List[int],
    figures_dir: Path,
) -> None:
    """Save Matplotlib/Seaborn and Plotly EDA figures."""
    sns.set_theme(style="darkgrid")

    if not top_senders_df.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        plot_df = top_senders_df.head(15).iloc[::-1]
        ax.barh(plot_df["email"], plot_df["sent_count"], color="#38bdf8")
        ax.set_title("Top 15 Most Active Email Senders")
        ax.set_xlabel("Emails Sent")
        plt.tight_layout()
        fig.savefig(figures_dir / "top_senders.png", dpi=150)
        plt.close(fig)

        px_fig = px.bar(
            top_senders_df.head(15),
            x="sent_count",
            y="email",
            orientation="h",
            title="Top 15 Most Active Email Senders",
        )
        px_fig.write_html(str(figures_dir / "top_senders.html"))

    if not top_recipients_df.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        plot_df = top_recipients_df.head(15).iloc[::-1]
        ax.barh(plot_df["email"], plot_df["received_count"], color="#818cf8")
        ax.set_title("Top 15 Most Active Email Recipients")
        ax.set_xlabel("Emails Received")
        plt.tight_layout()
        fig.savefig(figures_dir / "top_recipients.png", dpi=150)
        plt.close(fig)

    if body_lengths:
        clipped = pd.Series(body_lengths).clip(upper=10000)
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.histplot(clipped, bins=40, kde=True, color="#0ea5e9", ax=ax)
        ax.set_title("Email Body Length Distribution (clipped at 10,000 chars)")
        ax.set_xlabel("Body Length (characters)")
        plt.tight_layout()
        fig.savefig(figures_dir / "body_length_distribution.png", dpi=150)
        plt.close(fig)
