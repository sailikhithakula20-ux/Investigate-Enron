"""Page 2: Email Analysis Dashboard."""

import pandas as pd
import streamlit as st

from frontend.components.api_client import APIClientError, api_get, render_api_status_sidebar
from frontend.components.charts import bar_chart
from frontend.components.metrics import apply_custom_theme, render_empty_state

st.set_page_config(page_title="Email Analysis • Investigate Enron", page_icon="✉️", layout="wide")
apply_custom_theme()
render_api_status_sidebar()

st.title("02 • Email Analysis")

try:
    with st.spinner("Fetching email statistics..."):
        stats = api_get("/emails/stats")
        top_emp = api_get("/employees/top", params={"limit": 20})
except APIClientError as exc:
    st.error(str(exc))
    st.stop()

summary = stats.get("summary", {})
if not summary or summary.get("total_emails", 0) == 0:
    render_empty_state("Email statistics have not been generated yet.")
    st.stop()

body_stats = summary.get("body_length_stats", {})
rec_stats = summary.get("recipient_count_stats", {})

c1, c2, c3, c4 = st.columns(4)
c1.metric("Mean Body Length", f"{body_stats.get('mean', 0):,.0f} chars")
c2.metric("Median Body Length", f"{body_stats.get('median', 0):,.0f} chars")
c3.metric("Mean Recipients/Email", f"{rec_stats.get('mean', 0):.2f}")
c4.metric("Duplicate Message-IDs", f"{summary.get('duplicate_message_ids', 0):,}")

col1, col2 = st.columns(2)
with col1:
    senders_df = pd.DataFrame(top_emp.get("top_senders", []))
    if not senders_df.empty:
        st.plotly_chart(
            bar_chart(senders_df.head(15).iloc[::-1], x="sent_count", y="email", title="Top 15 Senders", orientation="h"),
            use_container_width=True,
        )

with col2:
    rec_df = pd.DataFrame(top_emp.get("top_recipients", []))
    if not rec_df.empty:
        st.plotly_chart(
            bar_chart(
                rec_df.head(15).iloc[::-1],
                x="received_count",
                y="email",
                title="Top 15 Recipients",
                orientation="h",
                color_hex="#818cf8",
            ),
            use_container_width=True,
        )

st.subheader("Most Common Subjects")
subjects_df = pd.DataFrame(stats.get("top_subjects", []))
if not subjects_df.empty:
    st.dataframe(subjects_df, use_container_width=True, hide_index=True)

st.subheader("Employee Lookup")
search_q = st.text_input("Search employee email (e.g. allen, lay, skilling)")
if search_q:
    try:
        matches = api_get("/employees/search", params={"q": search_q, "limit": 15})
        if matches:
            options = [m.get("employee") for m in matches if m.get("employee")]
            selected = st.selectbox("Select an employee to inspect", options)
            if selected:
                profile = api_get(f"/employees/{selected}")
                p1, p2, p3 = st.columns(3)
                p1.metric("Emails Sent (Top Table)", f"{profile.get('sent_count', 0):,}")
                p2.metric("Emails Received (Top Table)", f"{profile.get('received_count', 0):,}")
                p3.metric("Flagged Months", f"{profile.get('anomalies_flagged', 0)}")
                if profile.get("network_metrics"):
                    st.json(profile["network_metrics"])
        else:
            st.info("No matching employees found.")
    except APIClientError as exc:
        st.error(str(exc))
