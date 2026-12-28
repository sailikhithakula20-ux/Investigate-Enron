"""Reusable Plotly chart builders for the Streamlit investigation dashboard."""

from typing import Any, Dict, List
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

_TEMPLATE = "plotly_white"
_PAPER_BG = "#ffffff"
_PLOT_BG = "#f8fafc"


def style_figure(fig: go.Figure, height: int = 420) -> go.Figure:
    """Apply consistent clean light styling to any Plotly figure."""
    fig.update_layout(
        template=_TEMPLATE,
        paper_bgcolor=_PAPER_BG,
        plot_bgcolor=_PLOT_BG,
        font=dict(color="#0f172a"),
        title_font=dict(color="#0f172a", size=16),
        hoverlabel=dict(bgcolor="#ffffff", font_color="#0f172a", bordercolor="#cbd5e1"),
        height=height,
        margin=dict(l=20, r=20, t=52, b=20),
    )
    fig.update_xaxes(gridcolor="#e2e8f0", zerolinecolor="#cbd5e1", tickfont=dict(color="#334155"))
    fig.update_yaxes(gridcolor="#e2e8f0", zerolinecolor="#cbd5e1", tickfont=dict(color="#334155"))
    return fig


def bar_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    orientation: str = "v",
    color_hex: str = "#38bdf8",
    height: int = 420,
) -> go.Figure:
    """Build a styled Plotly bar chart."""
    fig = px.bar(df, x=x, y=y, orientation=orientation, title=title)
    fig.update_traces(marker_color=color_hex)
    return style_figure(fig, height=height)


def line_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    color_hex: str = "#22d3ee",
    height: int = 420,
) -> go.Figure:
    """Build a styled Plotly line chart."""
    fig = px.line(df, x=x, y=y, markers=True, title=title)
    fig.update_traces(line=dict(color=color_hex, width=2.5))
    return style_figure(fig, height=height)


def network_subgraph_figure(subgraph: Dict[str, Any], title: str = "Top Internal Communication Subgraph") -> go.Figure:
    """Render an interactive Plotly network graph from precomputed node coordinates and edges."""
    nodes: List[Dict[str, Any]] = subgraph.get("nodes", [])
    edges: List[Dict[str, Any]] = subgraph.get("edges", [])
    node_map = {n["id"]: n for n in nodes}

    edge_x: List[Any] = []
    edge_y: List[Any] = []
    for e in edges:
        src = node_map.get(e["source"])
        tgt = node_map.get(e["target"])
        if src and tgt:
            edge_x.extend([src["x"], tgt["x"], None])
            edge_y.extend([src["y"], tgt["y"], None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=0.8, color="#475569"),
        hoverinfo="none",
        mode="lines",
    )

    node_x = [n["x"] for n in nodes]
    node_y = [n["y"] for n in nodes]
    node_text = [
        f"{n['id']}<br>Weighted Degree: {n['total_weighted_degree']}<br>"
        f"Betweenness: {n['betweenness_centrality']:.4f}<br>Community: {n['community_id']}"
        for n in nodes
    ]
    node_sizes = [max(10, min(36, 8 + n["total_weighted_degree"] ** 0.35)) for n in nodes]
    node_colors = [n["community_id"] for n in nodes]

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=[n["id"].split("@")[0] for n in nodes],
        textposition="top center",
        textfont=dict(size=9, color="#0f172a"),
        hovertext=node_text,
        hoverinfo="text",
        marker=dict(
            size=node_sizes,
            color=node_colors,
            colorscale="Tealgrn",
            line=dict(width=1.2, color="#ffffff"),
        ),
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        title=title,
        showlegend=False,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return style_figure(fig, height=540)
