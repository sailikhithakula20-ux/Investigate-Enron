# System Architecture

```mermaid
flowchart LR
    RAW["data/raw/maildir/"] --> PARSER["src/data/parser.py"]
    PARSER --> PARQUET["data/processed/emails_XXXX.parquet"]
    PARQUET --> CLEANER["src/data/cleaning.py"]
    CLEANER --> CLEANED["data/processed/cleaned/*.parquet"]
    CLEANED --> EDA["src/analysis/eda.py & temporal.py"]
    CLEANED --> NET["src/network/graph_builder.py & network_metrics.py"]
    CLEANED --> NLP["src/nlp/tfidf.py & topic_modeling.py"]
    CLEANED --> ML["src/modeling/anomaly_detection.py"]
    EDA --> OUT["outputs/ & models/"]
    NET --> OUT
    NLP --> OUT
    ML --> OUT
    OUT --> API["FastAPI Backend (backend/main.py)"]
    API --> UI["Streamlit Dashboard (frontend/app.py)"]
```
