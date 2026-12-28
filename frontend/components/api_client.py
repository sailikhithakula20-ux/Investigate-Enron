"""HTTP client for communicating with the Investigate Enron FastAPI backend."""

import os
from typing import Any, Dict, Optional
import requests
import streamlit as st

API_BASE_URL = os.getenv("ENRON_API_URL", "http://127.0.0.1:8000")


class APIClientError(Exception):
    """Raised when the FastAPI backend is unreachable or returns an error."""


def api_get(endpoint: str, params: Optional[Dict[str, Any]] = None, timeout: int = 10) -> Any:
    """Perform a GET request against the FastAPI backend."""
    url = f"{API_BASE_URL}{endpoint}"
    try:
        resp = requests.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError as exc:
        raise APIClientError(
            f"Cannot connect to FastAPI backend at {API_BASE_URL}. "
            "Start it with: uvicorn backend.main:app --reload"
        ) from exc
    except requests.exceptions.HTTPError as exc:
        detail = ""
        try:
            detail = exc.response.json().get("detail", "")
        except Exception:
            detail = exc.response.text
        raise APIClientError(f"API error ({exc.response.status_code}): {detail}") from exc
    except Exception as exc:
        raise APIClientError(f"Unexpected API request failure: {exc}") from exc


def api_post(endpoint: str, payload: Dict[str, Any], timeout: int = 10) -> Any:
    """Perform a POST request against the FastAPI backend."""
    url = f"{API_BASE_URL}{endpoint}"
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError as exc:
        raise APIClientError(
            f"Cannot connect to FastAPI backend at {API_BASE_URL}."
        ) from exc
    except requests.exceptions.HTTPError as exc:
        detail = ""
        try:
            detail = exc.response.json().get("detail", "")
        except Exception:
            detail = exc.response.text
        raise APIClientError(f"API error ({exc.response.status_code}): {detail}") from exc


def render_api_status_sidebar() -> None:
    """Display backend connection status in the Streamlit sidebar."""
    with st.sidebar:
        st.markdown("### System Status")
        try:
            health = api_get("/health", timeout=3)
            if health.get("data_available"):
                st.success("API Online • Processed Data Ready")
            else:
                st.warning("API Online • Run Pipeline to Populate Data")
        except APIClientError:
            st.error("API Offline (127.0.0.1:8000)")
        st.caption(
            "Note: Statistical & ML outputs highlight patterns for review and do not "
            "constitute proof of misconduct."
        )
