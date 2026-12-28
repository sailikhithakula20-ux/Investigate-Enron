"""Construct directed weighted employee communication graphs using NetworkX."""

from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple
import networkx as nx
import pandas as pd

from src.data.storage import iter_parquet_batches
from src.utils.helpers import get_logger
from src.utils.paths import CLEANED_DIR, CONFIG

logger = get_logger(__name__)


def _is_internal(email_addr: str, domain: str) -> bool:
    return bool(email_addr and email_addr.endswith(f"@{domain}"))


def build_communication_graph_from_df(
    df: pd.DataFrame,
    internal_only: bool = True,
    internal_domain: str = "enron.com",
    min_edge_weight: int = 1,
) -> nx.DiGraph:
    """Build a directed weighted NetworkX DiGraph from a cleaned email DataFrame."""
    edge_counts: Counter = Counter()

    for _, row in df.iterrows():
        sender = str(row.get("from_email") or "").strip().lower()
        if not sender:
            continue
        if internal_only and not _is_internal(sender, internal_domain):
            continue

        recipients: Iterable[str] = []
        for col in ("to_emails", "cc_emails", "bcc_emails"):
            vals = row.get(col)
            if vals is not None:
                recipients = list(recipients) + list(vals)

        for rec in set(recipients):
            rec_clean = str(rec).strip().lower()
            if not rec_clean or rec_clean == sender:
                continue
            if internal_only and not _is_internal(rec_clean, internal_domain):
                continue
            edge_counts[(sender, rec_clean)] += 1

    graph = nx.DiGraph()
    for (u, v), weight in edge_counts.items():
        if weight >= min_edge_weight:
            graph.add_edge(u, v, weight=int(weight))
    return graph


def build_communication_graph(
    cleaned_dir: Path = CLEANED_DIR,
    internal_only: Optional[bool] = None,
    internal_domain: Optional[str] = None,
    min_edge_weight: Optional[int] = None,
) -> nx.DiGraph:
    """Stream cleaned Parquet batches and construct the full directed communication graph."""
    net_cfg = CONFIG.get("network", {})
    clean_cfg = CONFIG.get("cleaning", {})

    if internal_only is None:
        internal_only = bool(net_cfg.get("internal_only", True))
    if internal_domain is None:
        internal_domain = str(clean_cfg.get("internal_domain", "enron.com"))
    if min_edge_weight is None:
        min_edge_weight = int(net_cfg.get("min_edge_weight", 2))

    edge_counts: Counter = Counter()
    cols = ["from_email", "to_emails", "cc_emails", "bcc_emails"]

    for batch_df in iter_parquet_batches(cleaned_dir, prefix="cleaned_emails", columns=cols):
        for row in batch_df.itertuples(index=False):
            sender = (row.from_email or "").strip().lower()
            if not sender:
                continue
            if internal_only and not _is_internal(sender, internal_domain):
                continue

            recs = set()
            for rec_list in (row.to_emails, row.cc_emails, row.bcc_emails):
                if rec_list is not None:
                    for r in rec_list:
                        r_clean = str(r).strip().lower()
                        if r_clean and r_clean != sender:
                            if not internal_only or _is_internal(r_clean, internal_domain):
                                recs.add(r_clean)

            for r_clean in recs:
                edge_counts[(sender, r_clean)] += 1

    graph = nx.DiGraph()
    for (u, v), weight in edge_counts.items():
        if weight >= min_edge_weight:
            graph.add_edge(u, v, weight=int(weight))

    logger.info(
        "Built communication graph: nodes=%d, edges=%d (internal_only=%s, min_weight=%d)",
        graph.number_of_nodes(),
        graph.number_of_edges(),
        internal_only,
        min_edge_weight,
    )
    return graph
