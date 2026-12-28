"""Unit tests for data cleaning, email normalization, UTC dates, and validation."""

import pandas as pd

from src.data.cleaning import clean_dataframe, normalize_email_list, normalize_single_email, parse_date_utc
from src.data.validation import validate_cleaned_dataframe


def test_email_normalization():
    assert normalize_single_email("  Phillip.Allen@ENRON.com ") == "phillip.allen@enron.com"
    assert normalize_single_email("invalid-email") == ""
    assert normalize_email_list("A@enron.com, b@enron.com, A@enron.com") == ["a@enron.com", "b@enron.com"]


def test_parse_date_utc():
    ts = parse_date_utc("Mon, 14 May 2001 16:39:00 -0700 (PDT)")
    assert ts is not None
    assert ts.tzinfo is not None
    assert ts.year == 2001
    assert parse_date_utc("not a valid date") is None


def test_clean_dataframe_and_validation():
    raw_df = pd.DataFrame(
        [
            {
                "message_id": " <m1@enron.com> ",
                "date_raw": "Mon, 14 May 2001 16:39:00 -0700",
                "from_raw": "Sender@Enron.COM",
                "to_raw": "r1@enron.com, r2@enron.com",
                "cc_raw": "r2@enron.com, r3@enron.com",
                "bcc_raw": "",
                "subject": "  Quarterly   Report ",
                "body": "Hello   world\n\n!",
                "mailbox_owner": "sender",
                "mailbox_folder": "sent",
                "body_length": 15,
                "source_file": "sender/sent/1.",
            }
        ]
    )
    cleaned = clean_dataframe(raw_df)
    assert cleaned.loc[0, "from_email"] == "sender@enron.com"
    assert cleaned.loc[0, "recipient_count"] == 3
    assert cleaned.loc[0, "year"] == 2001
    assert cleaned.loc[0, "subject"] == "Quarterly Report"

    val = validate_cleaned_dataframe(cleaned)
    assert val["is_valid"] is True
    assert val["row_count"] == 1
