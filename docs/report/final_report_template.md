# Final Project Report (Template)

> Populate the Observed Results sections only after running `python -m src.run_pipeline` on your target sample or full corpus.

## 1. Executive Summary
- Dataset processed: `data/raw/maildir/`
- Techniques applied: Batch Parquet ETL, EDA, Temporal Aggregation, NetworkX Centrality, TF-IDF + NMF, Isolation Forest.

## 2. Observed Results
- **Corpus Size & Date Range:** *(Insert values from `outputs/findings/eda_summary.json`)*
- **Top Communicators & Network Hubs:** *(Insert values from `outputs/tables/network_node_metrics.csv`)*
- **Discovered NMF Topics:** *(Insert values from `outputs/findings/nmf_topics.json`)*
- **Anomaly Detection Summary:** *(Insert values from `outputs/findings/anomaly_summary.json`)*

## 3. Conclusion & Ethical Note
All flagged anomalies represent statistical deviations in volume, recipient breadth, or timing and are intended strictly as investigative leads rather than proof of wrongdoing.
