"""Streamlit landing page for Investigate Enron."""

import sys
from pathlib import Path

# Add the project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from frontend.components.api_client import render_api_status_sidebar
from frontend.components.metrics import apply_custom_theme

st.set_page_config(
    page_title="Investigate Enron",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_theme()
render_api_status_sidebar()

st.title("Investigate Enron")
st.subheader("Analyzing Corporate Email Communications Using NLP, Machine Learning & Network Analysis")

st.markdown(
    """
    Welcome to the **Investigate Enron** analytical dashboard. This application explores the Enron
    corporate email corpus using traditional Data Science, Natural Language Processing (TF-IDF & NMF),
    NetworkX graph analytics, and unsupervised Isolation Forest anomaly detection.

    Use the sidebar navigation to explore the six investigation modules:
    - **01 Overview**: Corpus-level KPIs, activity summary, and key findings.
    - **02 Email Analysis**: Top senders, recipients, subjects, and employee profiles.
    - **03 Temporal Analysis**: Yearly, monthly, daily, and hourly communication trends.
    - **04 Network Analysis**: Internal communication graph, centrality, and communities.
    - **05 NLP Analysis**: TF-IDF keywords, phrases, and NMF-discovered topics.
    - **06 Anomaly Detection**: Isolation Forest scores, flagged employee-months, and feature explanations.
    """
)

st.info(
    "**Methodological Note:** All machine learning and statistical indicators in this dashboard "
    "identify unusual communication patterns for further review. They do **not** constitute "
    "evidence or proof of fraudulent behaviour."
)
