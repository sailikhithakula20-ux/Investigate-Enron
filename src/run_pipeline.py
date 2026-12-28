"""End-to-end analytical pipeline runner for Investigate Enron."""

import argparse
from typing import Optional

from src.analysis.eda import run_eda
from src.analysis.temporal import run_temporal_analysis
from src.data.cleaning import run_cleaning
from src.data.parser import run_extraction
from src.modeling.anomaly_detection import run_anomaly_detection
from src.network.network_metrics import run_network_analysis
from src.nlp.tfidf import run_nlp_keyword_analysis
from src.nlp.topic_modeling import run_topic_modeling
from src.utils.helpers import get_logger
from src.utils.paths import ensure_project_dirs

logger = get_logger(__name__)


def run_all(sample: Optional[int] = None, batch_size: Optional[int] = None) -> None:
    """Execute extraction, cleaning, EDA, temporal, network, NLP, NMF, and Isolation Forest."""
    ensure_project_dirs()
    logger.info("Starting Investigate Enron pipeline (sample=%s)", sample)
    run_extraction(batch_size=batch_size, limit=sample)
    run_cleaning()
    run_eda()
    run_temporal_analysis()
    run_network_analysis()
    run_nlp_keyword_analysis()
    run_topic_modeling()
    run_anomaly_detection()
    logger.info("Pipeline finished successfully.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Investigate Enron analytical pipeline.")
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Process only N emails for quick verification (e.g. --sample 2000).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override Parquet batch size (default from config.yaml).",
    )
    args = parser.parse_args()
    run_all(sample=args.sample, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
