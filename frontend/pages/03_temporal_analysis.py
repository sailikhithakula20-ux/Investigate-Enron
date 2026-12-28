"""Page 3: Temporal Analysis Dashboard."""

import pandas as pd
import streamlit as st

from frontend.components.api_client import APIClientError, api_get, render_api_status_sidebar
from frontend.components.charts import bar_chart, line_chart
from frontend.components.metrics import apply_custom_theme, render_empty_state

st.set_page_config(page_title="Temporal Analysis • Investigate Enron", page_icon="📅", layout="wide")
apply_custom_theme()
render_api_status_sidebar()

st.title("03 • Temporal Analysis")

try:
    with st.spinner("Loading temporal trends..."):
        yearly = pd.DataFrame(api_get("/temporal/yearly"))
        monthly = pd.DataFrame(api_get("/temporal/monthly"))
        daily = pd.DataFrame(api_get("/temporal/daily", params={"limit": 2000}))
        hourly = pd.DataFrame(api_get("/temporal/hourly"))
except APIClientError as exc:
    st.error(str(exc))
    st.stop()

if monthly.empty and yearly.empty:
    render_empty_state("Temporal analysis tables have not been generated yet.")
    st.stop()

if not monthly.empty:
    months_list = monthly["year_month"].tolist()
    c1, c2 = st.columns(2)
    start_m = c1.selectbox("Start Month", months_list, index=0)
    end_m = c2.selectbox("End Month", months_list, index=len(months_list) - 1)
    filtered_m = monthly[(monthly["year_month"] >= start_m) & (monthly["year_month"] <= end_m)]
    m1, m2, m3 = st.columns(3)
    m1.metric("Emails in Selected Range", f"{int(filtered_m['email_count'].sum()):,}")
    m2.metric("Monthly Average", f"{int(filtered_m['email_count'].mean()):,}" if not filtered_m.empty else "0")
    if not filtered_m.empty:
        peak_row = filtered_m.loc[filtered_m["email_count"].idxmax()]
        m3.metric("Peak Month", f"{peak_row['year_month']} ({int(peak_row['email_count']):,})")

    fig_m = line_chart(filtered_m, x="year_month", y="email_count", title="Monthly Email Volume", color_hex="#0284c7")
    fig_m.update_layout(hovermode="x unified")
    fig_m.update_xaxes(rangeslider_visible=True)
    st.plotly_chart(fig_m, use_container_width=True)

col_a, col_b = st.columns(2)
with col_a:
    if not yearly.empty:
        st.plotly_chart(
            bar_chart(yearly, x="year", y="email_count", title="Yearly Email Volume"),
            use_container_width=True,
        )

with col_b:
    if not hourly.empty:
        st.plotly_chart(
            bar_chart(hourly, x="hour", y="email_count", title="Hourly Email Activity (UTC)", color_hex="#22d3ee"),
            use_container_width=True,
        )

if not daily.empty:
    st.plotly_chart(
        line_chart(daily, x="date", y="email_count", title="Daily Email Volume", color_hex="#818cf8"),
        use_container_width=True,
    )

st.caption("Note: Peaks in email volume reflect organizational or operational events, not proof of wrongdoing.")
