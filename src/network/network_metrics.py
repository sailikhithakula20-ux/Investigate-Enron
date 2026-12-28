"""Network centrality, community structure, and visualization exports."""

from pathlib import Path
from typing import Any, Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from src.network.graph_builder import build_communication_graph
from src.utils.helpers import get_logger, save_json
from src.utils.paths import CLEANED_DIR, CONFIG, FINDINGS_DIR, NETWORK_GRAPHS_DIR, TABLES_DIR

logger = get_logger(__name__)


def compute_network_metrics(
    graph: nx.DiGraph,
    top_n_nodes: int = 50,
) -> Dict[str, Any]:
    """Compute node centralities, top pairs, community counts, and subgraph coordinates."""
    if graph.number_of_nodes() == 0:
        return {
            "summary": {"nodes": 0, "edges": 0, "communities": 0, "density": 0.0},
            "node_metrics": pd.DataFrame(),
            "top_pairs": pd.DataFrame(),
            "subgraph": {"nodes": [], "edges": []},
        }

    in_deg = dict(graph.in_degree())
    out_deg = dict(graph.out_degree())
    w_in_deg = dict(graph.in_degree(weight="weight"))
    w_out_deg = dict(graph.out_degree(weight="weight"))
    deg_cent = nx.degree_centrality(graph)

    n_nodes = graph.number_of_nodes()
    k_sample = min(n_nodes, 250) if n_nodes > 500 else None
    betw_cent = nx.betweenness_centrality(graph, k=k_sample, weight=None, seed=42)

    # Community detection on undirected projection
    undirected = graph.to_undirected()
    communities = list(nx.community.greedy_modularity_communities(undirected, weight="weight"))
    node_to_comm: Dict[str, int] = {}
    for cid, comm in enumerate(communities):
        for node in comm:
            node_to_comm[str(node)] = cid

    rows: List[Dict[str, Any]] = []
    for node in graph.nodes():
        rows.append(
            {
                "employee": str(node),
                "in_degree": int(in_deg.get(node, 0)),
                "out_degree": int(out_deg.get(node, 0)),
                "weighted_in_degree": int(w_in_deg.get(node, 0)),
                "weighted_out_degree": int(w_out_deg.get(node, 0)),
                "total_weighted_degree": int(w_in_deg.get(node, 0) + w_out_deg.get(node, 0)),
                "degree_centrality": round(float(deg_cent.get(node, 0.0)), 6),
                "betweenness_centrality": round(float(betw_cent.get(node, 0.0)), 6),
                "community_id": node_to_comm.get(str(node), -1),
            }
        )

    node_df = pd.DataFrame(rows).sort_values("total_weighted_degree", ascending=False)

    edge_rows = [
        {"sender": str(u), "recipient": str(v), "weight": int(data.get("weight", 1))}
        for u, v, data in graph.edges(data=True)
    ]
    top_pairs_df = (
        pd.DataFrame(edge_rows).sort_values("weight", ascending=False)
        if edge_rows
        else pd.DataFrame(columns=["sender", "recipient", "weight"])
    )

    # Extract readable top-N subgraph with spring layout coordinates for Plotly
    top_employees = node_df.head(top_n_nodes)["employee"].tolist()
    sub = graph.subgraph(top_employees).copy()
    pos = nx.spring_layout(sub, seed=42, k=0.6) if sub.number_of_nodes() > 0 else {}

    sub_nodes = []
    metrics_lookup = node_df.set_index("employee").to_dict(orient="index")
    for n in sub.nodes():
        x, y = pos.get(n, (0.0, 0.0))
        info = metrics_lookup.get(n, {})
        sub_nodes.append(
            {
                "id": str(n),
                "x": float(x),
                "y": float(y),
                "total_weighted_degree": int(info.get("total_weighted_degree", 0)),
                "degree_centrality": float(info.get("degree_centrality", 0.0)),
                "betweenness_centrality": float(info.get("betweenness_centrality", 0.0)),
                "community_id": int(info.get("community_id", -1)),
            }
        )

    sub_edges = [
        {"source": str(u), "target": str(v), "weight": int(d.get("weight", 1))}
        for u, v, d in sub.edges(data=True)
    ]

    summary = {
        "nodes": int(graph.number_of_nodes()),
        "edges": int(graph.number_of_edges()),
        "density": round(float(nx.density(graph)), 6),
        "communities": len(communities),
        "top_subgraph_nodes": len(sub_nodes),
        "top_subgraph_edges": len(sub_edges),
    }

    return {
        "summary": summary,
        "node_metrics": node_df,
        "top_pairs": top_pairs_df,
        "subgraph": {"nodes": sub_nodes, "edges": sub_edges},
    }


def run_network_analysis(
    cleaned_dir: Path = CLEANED_DIR,
    tables_dir: Path = TABLES_DIR,
    network_dir: Path = NETWORK_GRAPHS_DIR,
    findings_dir: Path = FINDINGS_DIR,
) -> Dict[str, Any]:
    """Build communication graph, compute metrics, and save all artifacts for API/UI."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    network_dir.mkdir(parents=True, exist_ok=True)
    findings_dir.mkdir(parents=True, exist_ok=True)

    top_n = int(CONFIG.get("network", {}).get("top_n_nodes", 50))
    graph = build_communication_graph(cleaned_dir=cleaned_dir)
    results = compute_network_metrics(graph, top_n_nodes=top_n)

    results["node_metrics"].to_csv(tables_dir / "network_node_metrics.csv", index=False)
    results["top_pairs"].head(500).to_csv(tables_dir / "network_top_pairs.csv", index=False)
    save_json(results["summary"], findings_dir / "network_summary.json")
    save_json(results["subgraph"], network_dir / "top_communication_subgraph.json")

    if results["subgraph"]["nodes"]:
        _save_static_subgraph_plot(graph, results["node_metrics"].head(30)["employee"].tolist(), network_dir)

    logger.info("Network analysis complete: %s", results["summary"])
    return results["summary"]


def _save_static_subgraph_plot(graph: nx.DiGraph, top_nodes: List[str], network_dir: Path) -> None:
    """Save a readable static Matplotlib visualization of the top-30 employee subgraph."""
    sub = graph.subgraph(top_nodes)
    if sub.number_of_nodes() == 0:
        return
    fig, ax = plt.subplots(figsize=(12, 9))
    pos = nx.spring_layout(sub, seed=42, k=0.7)
    nx.draw_networkx_nodes(sub, pos, node_size=300, node_color="#38bdf8", alpha=0.85, ax=ax)
    nx.draw_networkx_edges(sub, pos, alpha=0.25, edge_color="#94a3b8", arrows=True, ax=ax)
    labels = {n: n.split("@")[0] for n in sub.nodes()}
    nx.draw_networkx_labels(sub, pos, labels=labels, font_size=7, ax=ax)
    ax.set_title("Top 30 Internal Employees Communication Subgraph")
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(network_dir / "top_30_subgraph.png", dpi=150)
    plt.close(fig)
