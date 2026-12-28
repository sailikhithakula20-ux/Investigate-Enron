# Project Proposal: Investigate Enron

## Title
Investigate Enron: Analyzing Corporate Email Communications Using NLP, Machine Learning, and Network Analysis

## Problem Statement
Corporate email archives are vast, unstructured, and difficult to audit manually. Extracting actionable organizational insights requires scalable batch parsing, temporal aggregation, graph-theoretic centrality analysis, topic modeling, and unsupervised anomaly detection.

## Methodology
1. **Batch Extraction & Cleaning:** Parse raw RFC-2822 files into Parquet batches (5,000 messages/batch) and normalize addresses and UTC timestamps.
2. **EDA & Temporal Analysis:** Quantify sender/recipient activity and volume changes across years, months, days, and hours.
3. **NetworkX Graph Analysis:** Model internal `@enron.com` communications as a directed weighted graph to compute degree/betweenness centrality and communities.
4. **Traditional NLP & NMF:** Clean text, compute Bag-of-Words and TF-IDF (unigrams/bigrams), and extract latent topics via Non-negative Matrix Factorization (NMF).
5. **Unsupervised Anomaly Detection:** Aggregate monthly behavioral features per employee and fit Isolation Forest with `StandardScaler`.
6. **Full-Stack Delivery:** Serve precomputed findings via FastAPI and visualize them in a 6-page Streamlit + Plotly dashboard.
