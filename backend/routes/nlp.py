"""NLP keywords and NMF topic modeling API routes."""

from typing import Any, Dict, List
from fastapi import APIRouter

from backend.data_loader import FINDINGS_DIR, TABLES_DIR, get_json_artifact, read_csv_cached

router = APIRouter(prefix="/nlp", tags=["NLP & Topic Modeling"])


@router.get("/keywords")
def get_nlp_keywords() -> Dict[str, Any]:
    """Return top TF-IDF and Bag-of-Words keywords/bigrams."""
    return get_json_artifact(
        FINDINGS_DIR,
        "nlp_keywords.json",
        default={"processed_count": 0, "top_tfidf": [], "top_bow": []},
    )


@router.get("/topics")
def get_nlp_topics() -> Dict[str, Any]:
    """Return NMF-discovered topics and their top terms."""
    return get_json_artifact(
        FINDINGS_DIR,
        "nmf_topics.json",
        default={"n_topics": 0, "documents_modeled": 0, "topics": [], "distribution": []},
    )


@router.get("/topic-distribution")
def get_topic_distribution() -> Dict[str, Any]:
    """Return overall topic distribution and topic trends over time."""
    nmf_data = get_json_artifact(
        FINDINGS_DIR,
        "nmf_topics.json",
        default={"distribution": []},
    )
    over_time: List[Dict[str, Any]] = read_csv_cached(str(TABLES_DIR / "topic_distribution_over_time.csv"))
    return {
        "overall": nmf_data.get("distribution", []),
        "over_time": over_time,
    }
