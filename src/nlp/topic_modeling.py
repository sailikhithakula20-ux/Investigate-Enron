"""Topic modeling using Non-negative Matrix Factorization (NMF) on TF-IDF features."""

from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from src.nlp.preprocessing import preprocess_text
from src.nlp.tfidf import load_nlp_sample
from src.utils.helpers import get_logger, save_json
from src.utils.paths import CLEANED_DIR, CONFIG, FIGURES_DIR, FINDINGS_DIR, NLP_MODELS_DIR, TABLES_DIR

logger = get_logger(__name__)


def fit_nmf_topics(
    texts: List[str],
    n_topics: int = 8,
    top_words: int = 10,
    max_features: int = 5000,
    min_df: int = 5,
    max_df: float = 0.85,
) -> Dict[str, Any]:
    """Fit TF-IDF + NMF and return topics, document-topic assignments, and fitted objects."""
    processed = [preprocess_text(t) for t in texts]
    valid_indices = [i for i, p in enumerate(processed) if p]
    clean_docs = [processed[i] for i in valid_indices]

    if len(clean_docs) < max(2, n_topics):
        return {"topics": [], "doc_topics": [], "valid_indices": valid_indices, "vectorizer": None, "nmf": None}

    effective_min_df = min(min_df, max(1, len(clean_docs) // 10))
    effective_max_df = max_df if len(clean_docs) > 5 else 1.0

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=effective_min_df,
        max_df=effective_max_df,
    )
    tfidf_matrix = vectorizer.fit_transform(clean_docs)

    actual_topics = min(n_topics, tfidf_matrix.shape[0], tfidf_matrix.shape[1])
    nmf = NMF(n_components=actual_topics, random_state=42, max_iter=300)
    doc_topic_matrix = nmf.fit_transform(tfidf_matrix)

    feature_names = vectorizer.get_feature_names_out()
    topics: List[Dict[str, Any]] = []
    for topic_idx, weights in enumerate(nmf.components_):
        top_idx = weights.argsort()[::-1][:top_words]
        terms = [
            {"term": str(feature_names[i]), "weight": round(float(weights[i]), 4)}
            for i in top_idx
        ]
        topics.append(
            {
                "topic_id": topic_idx,
                "label": f"Topic {topic_idx}",
                "top_terms": [t["term"] for t in terms],
                "term_weights": terms,
            }
        )

    dominant_topics = np.argmax(doc_topic_matrix, axis=1).tolist()
    return {
        "topics": topics,
        "doc_topics": dominant_topics,
        "valid_indices": valid_indices,
        "vectorizer": vectorizer,
        "nmf": nmf,
    }


def run_topic_modeling(
    cleaned_dir: Path = CLEANED_DIR,
    models_dir: Path = NLP_MODELS_DIR,
    tables_dir: Path = TABLES_DIR,
    figures_dir: Path = FIGURES_DIR,
    findings_dir: Path = FINDINGS_DIR,
    n_topics: Optional[int] = None,
) -> Dict[str, Any]:
    """Fit NMF topic model on sampled emails, persist models, and save topic distributions."""
    models_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    findings_dir.mkdir(parents=True, exist_ok=True)

    nlp_cfg = CONFIG.get("nlp", {})
    if n_topics is None:
        n_topics = int(nlp_cfg.get("n_topics", 8))

    df = load_nlp_sample(cleaned_dir=cleaned_dir)
    if df.empty:
        summary = {"n_topics": 0, "topics": [], "distribution": []}
        save_json(summary, findings_dir / "nmf_topics.json")
        return summary

    texts = (df["subject"].fillna("") + " " + df["body"].fillna("")).tolist()
    res = fit_nmf_topics(
        texts,
        n_topics=n_topics,
        top_words=int(nlp_cfg.get("top_words_per_topic", 10)),
        max_features=int(nlp_cfg.get("max_features", 5000)),
        min_df=int(nlp_cfg.get("min_df", 5)),
        max_df=float(nlp_cfg.get("max_df", 0.85)),
    )

    if res["nmf"] is not None:
        joblib.dump(res["vectorizer"], models_dir / "tfidf_vectorizer.joblib")
        joblib.dump(res["nmf"], models_dir / "nmf_model.joblib")

    valid_df = df.iloc[res["valid_indices"]].copy()
    valid_df["topic_id"] = res["doc_topics"]

    dist_counts = (
        valid_df["topic_id"].value_counts().sort_index().reset_index()
        if not valid_df.empty
        else pd.DataFrame(columns=["topic_id", "count"])
    )
    dist_counts.columns = ["topic_id", "count"]
    dist_list = dist_counts.to_dict(orient="records")

    # Topic distribution over time
    if "date_utc" in valid_df.columns and not valid_df["date_utc"].dropna().empty:
        valid_df["year_month"] = pd.to_datetime(valid_df["date_utc"], utc=True, errors="coerce").dt.strftime("%Y-%m")
        time_dist = (
            valid_df.dropna(subset=["year_month"])
            .groupby(["year_month", "topic_id"])
            .size()
            .reset_index(name="count")
        )
        time_dist.to_csv(tables_dir / "topic_distribution_over_time.csv", index=False)

    summary = {
        "n_topics": len(res["topics"]),
        "documents_modeled": len(valid_df),
        "topics": res["topics"],
        "distribution": dist_list,
    }
    save_json(summary, findings_dir / "nmf_topics.json")

    if not dist_counts.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(dist_counts["topic_id"].astype(str), dist_counts["count"], color="#38bdf8")
        ax.set_title("NMF Topic Distribution Across Sampled Emails")
        ax.set_xlabel("Topic ID")
        ax.set_ylabel("Email Count")
        plt.tight_layout()
        fig.savefig(figures_dir / "nmf_topic_distribution.png", dpi=150)
        plt.close(fig)

    logger.info("Topic modeling complete: %d topics across %d docs", len(res["topics"]), len(valid_df))
    return summary
