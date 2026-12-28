"""Reusable data-cleaning and feature-creation pipeline for extracted Enron emails."""

import argparse
from email.utils import getaddresses, parsedate_to_datetime
from pathlib import Path
import re
from typing import Any, Dict, List, Optional
import pandas as pd

from src.data.storage import iter_parquet_batches, write_parquet_batch
from src.utils.helpers import get_logger, save_json
from src.utils.paths import CLEANED_DIR, CONFIG, INTERIM_DIR, PROCESSED_DIR

logger = get_logger(__name__)

_EMAIL_RE = re.compile(r"^[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}$")
_WHITESPACE_RE = re.compile(r"\s+")


def is_valid_email(address: str) -> bool:
    """Return True if address matches a standard email format."""
    return bool(address and _EMAIL_RE.match(address))


def normalize_single_email(raw_value: Any) -> str:
    """Extract and normalize a single email address to lowercase."""
    if not raw_value or not isinstance(raw_value, str):
        return ""
    parsed = getaddresses([raw_value])
    for _, addr in parsed:
        cleaned = addr.strip().lower()
        if is_valid_email(cleaned):
            return cleaned
    candidate = raw_value.strip().strip("<>").lower()
    return candidate if is_valid_email(candidate) else ""


def normalize_email_list(raw_value: Any) -> List[str]:
    """Extract and deduplicate a list of valid lowercase email addresses."""
    if not raw_value or not isinstance(raw_value, str):
        return []
    parsed = getaddresses([raw_value])
    seen = set()
    result: List[str] = []
    for _, addr in parsed:
        cleaned = addr.strip().lower()
        if is_valid_email(cleaned) and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def parse_date_utc(date_raw: Any) -> Optional[pd.Timestamp]:
    """Parse an RFC-2822 date string into a UTC pandas Timestamp, or None."""
    if not date_raw or not isinstance(date_raw, str):
        return None
    try:
        dt = parsedate_to_datetime(date_raw.strip())
        ts = pd.Timestamp(dt)
        if ts.tzinfo is None:
            return ts.tz_localize("UTC")
        return ts.tz_convert("UTC")
    except Exception:
        try:
            ts = pd.to_datetime(date_raw, utc=True, errors="coerce")
            return None if pd.isna(ts) else ts
        except Exception:
            return None


def clean_whitespace(text: Any) -> str:
    """Collapse excessive whitespace while preserving readable text."""
    if not text or not isinstance(text, str):
        return ""
    return _WHITESPACE_RE.sub(" ", text).strip()


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all cleaning, normalization, and feature engineering steps to a batch DataFrame."""
    if df.empty:
        return df.copy()

    cleaned = pd.DataFrame()
    cleaned["message_id"] = df["message_id"].fillna("").astype(str).str.strip()
    cleaned["date_utc"] = pd.to_datetime(
        df["date_raw"].apply(parse_date_utc), utc=True, errors="coerce"
    )

    cleaned["year"] = cleaned["date_utc"].dt.year.astype("Int32")
    cleaned["month"] = cleaned["date_utc"].dt.month.astype("Int32")
    cleaned["day"] = cleaned["date_utc"].dt.day.astype("Int32")
    cleaned["hour"] = cleaned["date_utc"].dt.hour.astype("Int32")

    cleaned["from_email"] = df["from_raw"].apply(normalize_single_email)
    cleaned["to_emails"] = df["to_raw"].apply(normalize_email_list)
    cleaned["cc_emails"] = df["cc_raw"].apply(normalize_email_list)
    cleaned["bcc_emails"] = df["bcc_raw"].apply(normalize_email_list)

    def _count_unique_recipients(row_idx: int) -> int:
        unique = (
            set(cleaned["to_emails"].iat[row_idx])
            | set(cleaned["cc_emails"].iat[row_idx])
            | set(cleaned["bcc_emails"].iat[row_idx])
        )
        return len(unique)

    cleaned["recipient_count"] = [
        _count_unique_recipients(i) for i in range(len(cleaned))
    ]

    cleaned["subject"] = df["subject"].apply(clean_whitespace)
    cleaned["body"] = df["body"].apply(clean_whitespace)
    cleaned["body_length"] = cleaned["body"].str.len().astype("int64")

    cleaned["mailbox_owner"] = df["mailbox_owner"].fillna("").astype(str)
    cleaned["mailbox_folder"] = df["mailbox_folder"].fillna("").astype(str)
    cleaned["source_file"] = df["source_file"].fillna("").astype(str)
    return cleaned


def run_cleaning(
    input_dir: Path = PROCESSED_DIR,
    output_dir: Path = CLEANED_DIR,
    stats_dir: Path = INTERIM_DIR,
) -> Dict[str, Any]:
    """Clean all extracted Parquet batches and track duplicate Message-IDs across the corpus."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)

    seen_message_ids = set()
    total_rows = 0
    duplicate_count = 0
    invalid_date_count = 0
    missing_sender_count = 0
    batch_files_written: List[str] = []

    for idx, batch_df in enumerate(iter_parquet_batches(input_dir, prefix="emails")):
        cleaned_df = clean_dataframe(batch_df)

        is_dup: List[bool] = []
        for mid in cleaned_df["message_id"]:
            if mid and mid in seen_message_ids:
                is_dup.append(True)
                duplicate_count += 1
            else:
                is_dup.append(False)
                if mid:
                    seen_message_ids.add(mid)
        cleaned_df["is_duplicate_message_id"] = is_dup

        total_rows += len(cleaned_df)
        invalid_date_count += int(cleaned_df["date_utc"].isna().sum())
        missing_sender_count += int((cleaned_df["from_email"] == "").sum())

        out_path = write_parquet_batch(
            cleaned_df.to_dict(orient="records"),
            output_dir,
            idx,
            prefix="cleaned_emails",
        )
        batch_files_written.append(str(out_path))

    summary = {
        "total_records": total_rows,
        "unique_message_ids": len(seen_message_ids),
        "duplicate_message_ids": duplicate_count,
        "invalid_or_missing_dates": invalid_date_count,
        "missing_or_invalid_senders": missing_sender_count,
        "batches_written": len(batch_files_written),
        "min_year_configured": CONFIG.get("cleaning", {}).get("min_year", 1997),
        "max_year_configured": CONFIG.get("cleaning", {}).get("max_year", 2003),
    }
    save_json(summary, stats_dir / "cleaning_stats.json")
    logger.info("Cleaning complete: %s", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean extracted Enron email Parquet batches.")
    parser.parse_args()
    run_cleaning()


if __name__ == "__main__":
    main()
