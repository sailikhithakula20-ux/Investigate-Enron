"""Page 6: Isolation Forest Anomaly Detection Dashboard."""

import pandas as pd
import plotly.express as px
import streamlit as st

from frontend.components.api_client import APIClientError, api_get, api_post, render_api_status_sidebar
from frontend.components.charts import style_figure
from frontend.components.metrics import apply_custom_theme, render_empty_state

st.set_page_config(page_title="Anomaly Detection • Investigate Enron", page_icon="⚠️", layout="wide")
apply_custom_theme()
render_api_status_sidebar()

st.title("06 • Unsupervised Anomaly Detection (Isolation Forest)")

st.warning(
    "**Disclaimer:** Isolation Forest identifies statistically unusual employee-month communication "
    "patterns (volume, recipients, timing, length) for investigation. Flagged records do **not** "
    "prove fraudulent activity."
)

try:
    with st.spinner("Loading anomaly detection results..."):
        all_data = api_get("/anomalies", params={"only_flagged": False, "limit": 2000})
except APIClientError as exc:
    st.error(str(exc))
    st.stop()

summary = all_data.get("summary", {})
records_df = pd.DataFrame(all_data.get("records", []))

if records_df.empty:
    render_empty_state("No anomaly detection results available yet.")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Total Employee-Months", f"{summary.get('total_records', len(records_df)):,}")
c2.metric("Flagged Anomalies", f"{summary.get('flagged_anomalies', 0):,}")
c3.metric("Configured Contamination", f"{summary.get('contamination', 0.05):.2%}")

fig_hist = px.histogram(
    records_df,
    x="anomaly_score",
    color="is_anomaly",
    nbins=40,
    title="Anomaly Score Distribution (Lower = More Unusual)",
    color_discrete_map={True: "#f43f5e", False: "#38bdf8"},
)
st.plotly_chart(style_figure(fig_hist), use_container_width=True)

st.subheader("Filter Flagged Records")
f1, f2 = st.columns(2)
emp_filter = f1.text_input("Filter by employee email substring")
months = ["All"] + sorted(records_df["year_month"].astype(str).unique().tolist())
month_filter = f2.selectbox("Filter by Month", months)

flagged_df = records_df[records_df["is_anomaly"].astype(str).str.lower() == "true"].copy()
if emp_filter:
    flagged_df = flagged_df[flagged_df["employee"].str.contains(emp_filter.strip().lower(), na=False)]
if month_filter != "All":
    flagged_df = flagged_df[flagged_df["year_month"].astype(str) == month_filter]

st.dataframe(flagged_df, use_container_width=True, hide_index=True)

if not flagged_df.empty:
    monthly_flags = flagged_df.groupby("year_month").size().reset_index(name="flagged_count")
    fig_mf = px.bar(monthly_flags, x="year_month", y="flagged_count", title="Flagged Anomalies by Month")
    fig_mf.update_traces(marker_color="#f43f5e")
    st.plotly_chart(style_figure(fig_mf, height=340), use_container_width=True)

with st.expander("Test Custom Employee-Month Feature Vector (Live API Prediction)"):
    p1, p2, p3, p4, p5 = st.columns(5)
    ec = p1.number_input("Email Count", min_value=0.0, value=120.0)
    ar = p2.number_input("Avg Recipients", min_value=0.0, value=4.5)
    ur = p3.number_input("Unique Recipients", min_value=0.0, value=35.0)
    ah = p4.number_input("After-Hours %", min_value=0.0, max_value=100.0, value=45.0)
    bl = p5.number_input("Avg Body Length", min_value=0.0, value=1500.0)
    if st.button("Score Behavior"):
        try:
            pred = api_post(
                "/anomalies/predict",
                {
                    "email_count": ec,
                    "avg_recipients": ar,
                    "unique_recipients": ur,
                    "after_hours_pct": ah,
                    "avg_body_length": bl,
                },
            )
            st.json(pred)
        except APIClientError as exc:
            st.error(str(exc))
