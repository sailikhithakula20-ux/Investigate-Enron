# Investigate Enron

**Analyzing Corporate Email Communications Using NLP, Machine Learning, and Network Analysis**

## 1. Project Introduction & Problem Statement
Large corporate email archives contain rich organizational signals—who communicates with whom, how activity shifts over time, which topics dominate discussions, and which communication behaviors deviate from normal baselines. **Investigate Enron** is an academic Skill Lab project that processes the Enron email corpus (`data/raw/maildir/`) using traditional Data Science, Natural Language Processing (TF-IDF & NMF), NetworkX graph analytics, and unsupervised Isolation Forest anomaly detection, served through a FastAPI backend and an interactive Streamlit dashboard.

> **Methodological Disclaimer:** Unsupervised anomaly detection and statistical spikes highlight unusual communication patterns for further investigation. They do **not** constitute evidence or proof of fraudulent behavior.

## 2. Project Objectives & Research Questions
1. Who are the most active email senders?
2. Which employees communicate most frequently with each other?
3. How does email communication change over time (yearly, monthly, daily, hourly)?
4. What are the most frequently discussed subjects and NMF-discovered topics?
5. Which employees occupy central or bridging positions in the communication network?
6. Which employee-month records exhibit statistically unusual communication patterns?

## 3. Technology Stack
- **Data Processing:** Python, Pandas, NumPy, PyArrow (Parquet)
- **Visualization:** Matplotlib, Seaborn, Plotly
- **NLP & Topic Modeling:** NLTK, Scikit-learn (`CountVectorizer`, `TfidfVectorizer`, `NMF`)
- **Network Analysis:** NetworkX
- **Machine Learning:** Scikit-learn (`StandardScaler`, `IsolationForest`), Joblib
- **Backend & Frontend:** FastAPI, Uvicorn, Pydantic, Streamlit, Requests
- **Testing:** Pytest, HTTPX

## 4. Project Folder Structure
```text
Investigate enron AIML skilllab/
├── config.yaml
├── requirements.txt
├── data/
│   ├── raw/maildir/          # Original extracted Enron maildir (read-only)
│   ├── interim/              # Extraction/cleaning stats & error logs
│   ├── processed/            # Parquet batches (emails_XXXX.parquet & cleaned/)
│   └── data_dictionary.md
├── notebooks/                # 01–09 experimentation & walkthrough notebooks
├── src/
│   ├── data/                 # parser.py, cleaning.py, validation.py, storage.py
│   ├── analysis/             # eda.py, temporal.py, statistics.py
│   ├── network/              # graph_builder.py, network_metrics.py
│   ├── nlp/                  # preprocessing.py, tfidf.py, topic_modeling.py
│   ├── modeling/             # feature_engineering.py, anomaly_detection.py, evaluation.py
│   ├── utils/                # paths.py, helpers.py
│   └── run_pipeline.py       # End-to-end CLI runner (--sample or full)
├── backend/                  # FastAPI application (main.py, routes/, schemas/)
├── frontend/                 # Streamlit 6-page dashboard (app.py, pages/, components/)
├── models/                   # Saved Joblib models (isolation_forest/, nlp/)
├── outputs/                  # figures/, tables/, network_graphs/, findings/
├── docs/                     # proposal/, diagrams/, report/, presentation/, references.md
└── tests/                    # Pytest unit & API tests
```

## 5. Installation & Setup (Windows PowerShell)
Activate the existing virtual environment:
```powershell
.\.venv\Scripts\Activate.ps1
```
If any package is missing, install from `requirements.txt`:
```powershell
pip install -r requirements.txt
```

## 6. Running the Data & ML Pipeline
### Small-Sample Verification (Recommended First)
Process 2,000 emails end-to-end before running the full ~500,000-email corpus:
```powershell
.\.venv\Scripts\python.exe -m src.run_pipeline --sample 2000
```

### Full Corpus Processing
When ready to process the entire `data/raw/maildir/` dataset:
```powershell
.\.venv\Scripts\python.exe -m src.run_pipeline
```

## 7. Starting Backend & Frontend
Start the **FastAPI** backend (in terminal 1):
```powershell
.\.venv\Scripts\uvicorn.exe backend.main:app --reload --port 8000
```
Swagger UI docs are available at `http://127.0.0.1:8000/docs`.

Start the **Streamlit** dashboard (in terminal 2):
```powershell
.\.venv\Scripts\streamlit.exe run frontend/app.py
```

## 8. Running Unit Tests
Tests use synthetic email fixtures and do not require the full dataset:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## 9. Limitations
- No verified ground-truth fraud labels exist at the individual email level; therefore, Isolation Forest is evaluated via sensitivity analysis and data-quality checks rather than supervised classification metrics.
- Timestamps are normalized to UTC; local time-zone differences across offices can affect after-hours percentages.
- Quoted reply chains and boilerplate signatures can still appear in edge-case email formats despite thread stripping.
