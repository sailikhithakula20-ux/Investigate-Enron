"""Page 4: Network Analysis Dashboard."""

import pandas as pd
import streamlit as st

from frontend.components.api_client import APIClientError, api_get, render_api_status_sidebar
from frontend.components.charts import bar_chart, network_subgraph_figure
from frontend.components.metrics import apply_custom_theme, render_empty_state

st.set_page_config(page_title="Network Analysis • Investigate Enron", page_icon="🕸️", layout="wide")
apply_custom_theme()
render_api_status_sidebar()

st.title("04 • Network Analysis")

try:
    with st.spinner("Loading communication network metrics..."):
        summary = api_get("/network/summary")
        top_net = api_get("/network/top", params={"limit": 30})
except APIClientError as exc:
    st.error(str(exc))
    st.stop()

if summary.get("nodes", 0) == 0:
    render_empty_state("Network metrics have not been computed yet.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Internal Nodes", f"{summary.get('nodes', 0):,}")
c2.metric("Directed Edges", f"{summary.get('edges', 0):,}")
c3.metric("Graph Density", f"{summary.get('density', 0.0):.5f}")
c4.metric("Communities", f"{summary.get('communities', 0):,}")

subgraph = top_net.get("subgraph", {})
if subgraph.get("nodes"):
    st.plotly_chart(network_subgraph_figure(subgraph), use_container_width=True)

top_nodes_df = pd.DataFrame(top_net.get("top_nodes", []))
col1, col2 = st.columns(2)
with col1:
    if not top_nodes_df.empty:
        st.plotly_chart(
            bar_chart(
                top_nodes_df.head(15).iloc[::-1],
                x="degree_centrality",
                y="employee",
                title="Top 15 Employees by Degree Centrality",
                orientation="h",
            ),
            use_container_width=True,
        )

with col2:
    if not top_nodes_df.empty:
        betw_df = top_nodes_df.sort_values("betweenness_centrality", ascending=False).head(15).iloc[::-1]
        st.plotly_chart(
            bar_chart(
                betw_df,
                x="betweenness_centrality",
                y="employee",
                title="Top 15 Employees by Betweenness Centrality",
                orientation="h",
                color_hex="#22d3ee",
            ),
            use_container_width=True,
        )

st.subheader("Inspect Employee Network Relationships")
if not top_nodes_df.empty:
    selected_emp = st.selectbox("Select an employee", top_nodes_df["employee"].tolist())
    if selected_emp:
        try:
            emp_net = api_get(f"/network/employee/{selected_emp}")
            left, right = st.columns(2)
            with left:
                st.markdown("**Top Outgoing Partners**")
                st.dataframe(pd.DataFrame(emp_net.get("top_outgoing", [])), use_container_width=True, hide_index=True)
            with right:
                st.markdown("**Top Incoming Partners**")
                st.dataframe(pd.DataFrame(emp_net.get("top_incoming", [])), use_container_width=True, hide_index=True)
        except APIClientError as exc:
            st.error(str(exc))
