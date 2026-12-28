"""Unit tests for NLP preprocessing, TF-IDF, NMF topic modeling, and Isolation Forest."""

import pandas as pd

from src.modeling.anomaly_detection import train_and_score_isolation_forest
from src.nlp.preprocessing import preprocess_text
from src.nlp.tfidf import extract_bow_and_tfidf
from src.nlp.topic_modeling import fit_nmf_topics


def test_nlp_preprocessing_strips_quotes_and_urls():
    raw = (
        "Please review the energy contract at https://enron.com/docs.\n"
        "-----Original Message-----\n"
        "From: someone@enron.com\n"
        "Quoted text that should be stripped."
    )
    cleaned = preprocess_text(raw)
    assert "energy" in cleaned
    assert "contract" in cleaned
    assert "https" not in cleaned
    assert "quoted" not in cleaned


def test_tfidf_and_nmf_on_synthetic_corpus():
    docs = [
        "natural gas pipeline capacity contract schedule",
        "power trading electricity california market price",
        "gas storage pipeline transport agreement",
        "electricity market trading desk energy price",
        "quarterly financial audit report meeting",
        "board meeting financial budget review",
    ]
    res = extract_bow_and_tfidf(docs, max_features=50, min_df=1, max_df=1.0)
    assert len(res["top_tfidf"]) > 0
    assert len(res["top_bow"]) > 0

    nmf_res = fit_nmf_topics(docs, n_topics=2, top_words=3, max_features=50, min_df=1, max_df=1.0)
    assert len(nmf_res["topics"]) == 2
    assert len(nmf_res["doc_topics"]) == len(docs)


def test_isolation_forest_scoring():
    df = pd.DataFrame(
        [
            {"employee": f"u{i}@enron.com", "year_month": "2001-05", "email_count": 20 + i, "avg_recipients": 2.0, "unique_recipients": 10, "after_hours_pct": 10.0, "avg_body_length": 400.0}
            for i in range(15)
        ]
        + [
            {"employee": "outlier@enron.com", "year_month": "2001-05", "email_count": 900, "avg_recipients": 25.0, "unique_recipients": 200, "after_hours_pct": 95.0, "avg_body_length": 5000.0}
        ]
    )
    res = train_and_score_isolation_forest(df, contamination=0.1, n_estimators=50)
    scored = res["scored_df"]
    assert "anomaly_score" in scored.columns
    assert "explanation" in scored.columns
    assert scored.iloc[0]["employee"] == "outlier@enron.com"
    assert bool(scored.iloc[0]["is_anomaly"]) is True
