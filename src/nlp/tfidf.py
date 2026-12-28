"""Bag of Words and TF-IDF keyword/phrase extraction using Scikit-learn."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from src.data.storage import iter_parquet_batches
from src.nlp.preprocessing import preprocess_text
from src.utils.helpers import get_logger, save_json
from src.utils.paths import CLEANED_DIR, CONFIG, FIGURES_DIR, FINDINGS_DIR, TABLES_DIR

logger = get_logger(__name__)


def load_nlp_sample(
    cleaned_dir: Path = CLEANED_DIR,
    sample_size: Optional[int] = None,
) -> pd.DataFrame:
    """Load a representative sample of non-empty cleaned emails for NLP analysis."""
    if sample_size is None:
        sample_size = int(CONFIG.get("nlp", {}).get("sample_size", 25000))

    collected: List[pd.DataFrame] = []
    total = 0
    cols = ["date_utc", "from_email", "subject", "body"]

    for batch_df in iter_parquet_batches(cleaned_dir, prefix="cleaned_emails", columns=cols):
        non_empty = batch_df[batch_df["body"].fillna("").str.len() > 20].copy()
        if non_empty.empty:
            continue
        remaining = sample_size - total
        if remaining <= 0:
            break
        chunk = non_empty.head(remaining)
        collected.append(chunk)
        total += len(chunk)

    if not collected:
        return pd.DataFrame(columns=cols)
    return pd.concat(collected, ignore_index=True)


def extract_bow_and_tfidf(
    texts: List[str],
    max_features: int = 5000,
    ngram_range: Tuple[int, int] = (1, 2),
    min_df: int = 2,
    max_df: float = 0.85,
) -> Dict[str, Any]:
    """Compute Bag-of-Words term frequencies and TF-IDF top keywords/phrases."""
    processed = [preprocess_text(t) for t in texts]
    processed = [p for p in processed if p]
    if not processed:
        return {"top_bow": [], "top_tfidf": [], "vectorizer": None, "tfidf_matrix": None}

    effective_min_df = min(min_df, max(1, len(processed) // 10))
    effective_max_df = max_df if len(processed) > 5 else 1.0

    bow_vec = CountVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=effective_min_df,
        max_df=effective_max_df,
    )
    bow_matrix = bow_vec.fit_transform(processed)
    bow_sums = np.asarray(bow_matrix.sum(axis=0)).ravel()
    bow_terms = bow_vec.get_feature_names_out()
    top_bow = [
        {"term": str(bow_terms[i]), "count": int(bow_sums[i])}
        for i in bow_sums.argsort()[::-1][:50]
    ]

    tfidf_vec = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=effective_min_df,
        max_df=effective_max_df,
    )
    tfidf_matrix = tfidf_vec.fit_transform(processed)
    tfidf_means = np.asarray(tfidf_matrix.mean(axis=0)).ravel()
    tfidf_terms = tfidf_vec.get_feature_names_out()
    top_tfidf = [
        {"term": str(tfidf_terms[i]), "score": round(float(tfidf_means[i]), 6)}
        for i in tfidf_means.argsort()[::-1][:50]
    ]

    return {
        "top_bow": top_bow,
        "top_tfidf": top_tfidf,
        "vectorizer": tfidf_vec,
        "tfidf_matrix": tfidf_matrix,
        "processed_count": len(processed),
    }


def run_nlp_keyword_analysis(
    cleaned_dir: Path = CLEANED_DIR,
    tables_dir: Path = TABLES_DIR,
    figures_dir: Path = FIGURES_DIR,
    findings_dir: Path = FINDINGS_DIR,
) -> Dict[str, Any]:
    """Run BoW and TF-IDF keyword extraction and save results for API/dashboard."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    findings_dir.mkdir(parents=True, exist_ok=True)

    nlp_cfg = CONFIG.get("nlp", {})
    df = load_nlp_sample(cleaned_dir=cleaned_dir)
    if df.empty:
        summary = {"processed_count": 0, "top_tfidf": [], "top_bow": []}
        save_json(summary, findings_dir / "nlp_keywords.json")
        return summary

    combined_texts = (df["subject"].fillna("") + " " + df["body"].fillna("")).tolist()
    res = extract_bow_and_tfidf(
        combined_texts,
        max_features=int(nlp_cfg.get("max_features", 5000)),
        ngram_range=tuple(nlp_cfg.get("ngram_range", [1, 2])),
        min_df=int(nlp_cfg.get("min_df", 5)),
        max_df=float(nlp_cfg.get("max_df", 0.85)),
    )

    pd.DataFrame(res["top_tfidf"]).to_csv(tables_dir / "nlp_top_tfidf.csv", index=False)
    pd.DataFrame(res["top_bow"]).to_csv(tables_dir / "nlp_top_bow.csv", index=False)

    summary = {
        "processed_count": res["processed_count"],
        "top_tfidf": res["top_tfidf"],
        "top_bow": res["top_bow"],
    }
    save_json(summary, findings_dir / "nlp_keywords.json")

    if res["top_tfidf"]:
        top20 = pd.DataFrame(res["top_tfidf"][:20]).iloc[::-1]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(top20["term"], top20["score"], color="#22d3ee")
        ax.set_title("Top 20 TF-IDF Terms & Bigrams")
        ax.set_xlabel("Mean TF-IDF Score")
        plt.tight_layout()
        fig.savefig(figures_dir / "top_tfidf_keywords.png", dpi=150)
        plt.close(fig)

    logger.info("NLP keyword analysis complete on %d documents", res["processed_count"])
    return summary
