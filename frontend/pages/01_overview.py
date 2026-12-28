"""Page 1: Corpus Overview Dashboard."""

import pandas as pd
import streamlit as st

from frontend.components.api_client import APIClientError, api_get, render_api_status_sidebar
from frontend.components.charts import bar_chart, line_chart
from frontend.components.metrics import apply_custom_theme, render_empty_state

st.set_page_config(page_title="Overview • Investigate Enron", page_icon="📊", layout="wide")
apply_custom_theme()
render_api_status_sidebar()

st.title("01 • Corpus Overview")

try:
    with st.spinner("Loading overview metrics..."):
        data = api_get("/overview")
except APIClientError as exc:
    st.error(str(exc))
    st.stop()

eda = data.get("eda", {})
if not eda or eda.get("total_emails", 0) == 0:
    render_empty_state("No processed email overview data is available yet.")
    st.stop()

date_range = eda.get("date_range", {})
start_str = (date_range.get("start") or "N/A")[:10]
end_str = (date_range.get("end") or "N/A")[:10]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Emails", f"{eda.get('total_emails', 0):,}")
c2.metric("Unique Senders", f"{eda.get('unique_senders', 0):,}")
c3.metric("Unique Recipients", f"{eda.get('unique_recipients', 0):,}")
c4.metric("Date Range", f"{start_str} → {end_str}")

col_left, col_right = st.columns(2)
with col_left:
    top_senders = pd.DataFrame(data.get("top_senders", []))
    if not top_senders.empty:
        fig = bar_chart(
            top_senders.iloc[::-1],
            x="sent_count",
            y="email",
            title="Most Active Email Senders",
            orientation="h",
        )
        st.plotly_chart(fig, use_container_width=True)

with col_right:
    monthly = pd.DataFrame(data.get("monthly_activity", []))
    if not monthly.empty:
        fig_m = line_chart(
            monthly,
            x="year_month",
            y="email_count",
            title="Overall Monthly Communication Activity",
        )
        st.plotly_chart(fig_m, use_container_width=True)

st.subheader("Key Investigation Summaries")
net = data.get("network", {})
anom = data.get("anomaly", {})
k1, k2, k3 = st.columns(3)
k1.metric("Network Nodes (Internal)", f"{net.get('nodes', 0):,}")
k2.metric("Network Communities", f"{net.get('communities', 0):,}")
k3.metric("Flagged Employee-Months", f"{anom.get('flagged_anomalies', 0):,}")
