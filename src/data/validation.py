"""Data validation checks for extracted and cleaned email datasets."""

from typing import Any, Dict, List
import pandas as pd

REQUIRED_CLEANED_COLUMNS: List[str] = [
    "message_id",
    "date_utc",
    "year",
    "month",
    "day",
    "hour",
    "from_email",
    "to_emails",
    "cc_emails",
    "bcc_emails",
    "recipient_count",
    "subject",
    "body",
    "body_length",
    "mailbox_owner",
    "mailbox_folder",
    "source_file",
]


def validate_cleaned_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate schema, missingness, and basic invariants on a cleaned email DataFrame."""
    missing_cols = [c for c in REQUIRED_CLEANED_COLUMNS if c not in df.columns]
    row_count = len(df)

    missing_rates: Dict[str, float] = {}
    if row_count > 0:
        for col in df.columns:
            if col in ("to_emails", "cc_emails", "bcc_emails"):
                empty_count = int(df[col].apply(lambda x: not bool(x)).sum())
            elif pd.api.types.is_string_dtype(df[col]):
                empty_count = int((df[col].fillna("") == "").sum())
            else:
                empty_count = int(df[col].isna().sum())
            missing_rates[col] = round(empty_count / row_count, 4)

    negative_lengths = int((df["body_length"] < 0).sum()) if "body_length" in df.columns else 0
    negative_recipients = (
        int((df["recipient_count"] < 0).sum()) if "recipient_count" in df.columns else 0
    )

    is_valid = len(missing_cols) == 0 and negative_lengths == 0 and negative_recipients == 0
    return {
        "is_valid": is_valid,
        "row_count": row_count,
        "missing_columns": missing_cols,
        "negative_body_lengths": negative_lengths,
        "negative_recipient_counts": negative_recipients,
        "missing_rates": missing_rates,
    }
