"""Main FastAPI application for Investigate Enron."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routes import anomaly, email, network, nlp, overview

app = FastAPI(
    title="Investigate Enron API",
    description=(
        "REST API serving precomputed NLP, NetworkX, Temporal, and Isolation Forest "
        "analytics for the Enron corporate email dataset."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(overview.router)
app.include_router(email.router)
app.include_router(network.router)
app.include_router(nlp.router)
app.include_router(anomaly.router)
