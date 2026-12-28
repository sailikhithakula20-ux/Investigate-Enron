"""Reusable KPI cards, styling, and empty-state UI components."""

import streamlit as st


def apply_custom_theme() -> None:
    """Inject subtle dark-navy investigation dashboard styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetric"] {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 14px 18px;
        }
        div[data-testid="stMetricValue"] {
            color: #0284c7;
        }
        .section-card {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 16px 20px;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(message: str) -> None:
    """Render a consistent informational empty-state banner."""
    st.info(
        f"{message}\n\n"
        "If you haven't processed the dataset yet, run the sample or full pipeline "
        "from the project root using `.venv\\Scripts\\python.exe -m src.run_pipeline --sample 2000`."
    )
