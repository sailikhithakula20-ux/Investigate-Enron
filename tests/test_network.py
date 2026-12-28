"""Unit tests for NetworkX graph construction and centrality metrics."""

import pandas as pd

from src.network.graph_builder import build_communication_graph_from_df
from src.network.network_metrics import compute_network_metrics


def test_network_graph_and_metrics():
    df = pd.DataFrame(
        [
            {"from_email": "a@enron.com", "to_emails": ["b@enron.com"], "cc_emails": [], "bcc_emails": []},
            {"from_email": "a@enron.com", "to_emails": ["b@enron.com", "c@enron.com"], "cc_emails": [], "bcc_emails": []},
            {"from_email": "b@enron.com", "to_emails": ["c@enron.com"], "cc_emails": [], "bcc_emails": []},
            {"from_email": "external@gmail.com", "to_emails": ["a@enron.com"], "cc_emails": [], "bcc_emails": []},
        ]
    )
    g = build_communication_graph_from_df(df, internal_only=True, min_edge_weight=1)
    assert g.number_of_nodes() == 3
    assert "external@gmail.com" not in g.nodes()
    assert g["a@enron.com"]["b@enron.com"]["weight"] == 2

    res = compute_network_metrics(g, top_n_nodes=10)
    assert res["summary"]["nodes"] == 3
    assert not res["node_metrics"].empty
    assert not res["top_pairs"].empty
