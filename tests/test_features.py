"""Unit tests for employee-month behavioral feature engineering."""

import pandas as pd

from src.modeling.feature_engineering import FEATURE_COLUMNS, build_employee_month_features_from_df


def test_build_employee_month_features():
    df = pd.DataFrame(
        [
            {
                "date_utc": pd.Timestamp("2001-05-14 21:00:00+00:00"),
                "hour": 21,
                "from_email": "alice@enron.com",
                "to_emails": ["bob@enron.com", "carol@enron.com"],
                "cc_emails": [],
                "bcc_emails": [],
                "recipient_count": 2,
                "body_length": 200,
            },
            {
                "date_utc": pd.Timestamp("2001-05-15 10:00:00+00:00"),
                "hour": 10,
                "from_email": "alice@enron.com",
                "to_emails": ["bob@enron.com"],
                "cc_emails": ["dave@enron.com"],
                "bcc_emails": [],
                "recipient_count": 2,
                "body_length": 400,
            },
        ]
    )
    feat = build_employee_month_features_from_df(df)
    assert len(feat) == 1
    row = feat.iloc[0]
    assert row["employee"] == "alice@enron.com"
    assert row["year_month"] == "2001-05"
    assert row["email_count"] == 2
    assert row["unique_recipients"] == 3
    assert row["after_hours_pct"] == 50.0
    assert row["avg_body_length"] == 300.0
    for col in FEATURE_COLUMNS:
        assert col in feat.columns
