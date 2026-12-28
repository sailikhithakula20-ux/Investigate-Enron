"""Page 5: NLP & Topic Modeling Dashboard."""

import pandas as pd
import plotly.express as px
import streamlit as st

from frontend.components.api_client import APIClientError, api_get, render_api_status_sidebar
from frontend.components.charts import bar_chart, style_figure
from frontend.components.metrics import apply_custom_theme, render_empty_state

st.set_page_config(page_title="NLP Analysis • Investigate Enron", page_icon="📝", layout="wide")
apply_custom_theme()
render_api_status_sidebar()

st.title("05 • NLP & NMF Topic Modeling")

try:
    with st.spinner("Loading NLP keywords and NMF topics..."):
        kw = api_get("/nlp/keywords")
        topics_data = api_get("/nlp/topics")
        dist_data = api_get("/nlp/topic-distribution")
except APIClientError as exc:
    st.error(str(exc))
    st.stop()

if kw.get("processed_count", 0) == 0 and topics_data.get("n_topics", 0) == 0:
    render_empty_state("NLP and topic modeling outputs have not been generated yet.")
    st.stop()

c1, c2 = st.columns(2)
with c1:
    tfidf_df = pd.DataFrame(kw.get("top_tfidf", []))
    if not tfidf_df.empty:
        st.plotly_chart(
            bar_chart(
                tfidf_df.head(20).iloc[::-1],
                x="score",
                y="term",
                title="Top 20 TF-IDF Terms & Bigrams",
                orientation="h",
            ),
            use_container_width=True,
        )

with c2:
    bow_df = pd.DataFrame(kw.get("top_bow", []))
    if not bow_df.empty:
        st.plotly_chart(
            bar_chart(
                bow_df.head(20).iloc[::-1],
                x="count",
                y="term",
                title="Top 20 Bag-of-Words Terms",
                orientation="h",
                color_hex="#818cf8",
            ),
            use_container_width=True,
        )

st.subheader("NMF Discovered Topics")
topics = topics_data.get("topics", [])
if topics:
    topic_rows = [
        {"Topic": t["label"], "Top Terms": ", ".join(t["top_terms"])}
        for t in topics
    ]
    st.dataframe(pd.DataFrame(topic_rows), use_container_width=True, hide_index=True)

overall_dist = pd.DataFrame(dist_data.get("overall", []))
over_time = pd.DataFrame(dist_data.get("over_time", []))

t1, t2 = st.columns(2)
with t1:
    if not overall_dist.empty:
        overall_dist["topic_label"] = "Topic " + overall_dist["topic_id"].astype(str)
        st.plotly_chart(
            bar_chart(overall_dist, x="topic_label", y="count", title="Topic Distribution"),
            use_container_width=True,
        )

with t2:
    if not over_time.empty:
        over_time["topic_label"] = "Topic " + over_time["topic_id"].astype(str)
        fig_t = px.line(
            over_time,
            x="year_month",
            y="count",
            color="topic_label",
            title="Topic Prevalence Over Time",
        )
        st.plotly_chart(style_figure(fig_t), use_container_width=True)
