"""Client for communicating with the Investigate Enron FastAPI backend.

When ``ENRON_API_URL`` is set, requests are sent over HTTP to that server.
Otherwise, requests are routed directly in-process to the FastAPI app via
``TestClient`` so the dashboard runs standalone on Streamlit Cloud with no
external backend server or cold starts.
"""

import os
from typing import Any, Dict, Optional
import requests
import streamlit as st

API_BASE_URL = os.getenv("ENRON_API_URL", "").strip()


class APIClientError(Exception):
    """Raised when the FastAPI backend is unreachable or returns an error."""


@st.cache_resource
def _get_local_client():
    """Return a cached in-process TestClient bound to the FastAPI app."""
    from fastapi.testclient import TestClient
    from backend.main import app

    return TestClient(app)


def _handle_response(resp: Any) -> Any:
    """Parse a requests/TestClient response or raise APIClientError."""
    if resp.status_code >= 400:
        detail = ""
        try:
            detail = resp.json().get("detail", "")
        except Exception:
            detail = resp.text
        raise APIClientError(f"API error ({resp.status_code}): {detail}")
    return resp.json()


def api_get(endpoint: str, params: Optional[Dict[str, Any]] = None, timeout: int = 10) -> Any:
    """Perform a GET request against the FastAPI backend (HTTP or in-process)."""
    if not API_BASE_URL:
        try:
            resp = _get_local_client().get(endpoint, params=params)
            return _handle_response(resp)
        except APIClientError:
            raise
        except Exception as exc:
            raise APIClientError(f"Local API request failure: {exc}") from exc

    url = f"{API_BASE_URL}{endpoint}"
    try:
        resp = requests.get(url, params=params, timeout=timeout)
        return _handle_response(resp)
    except requests.exceptions.ConnectionError as exc:
        raise APIClientError(
            f"Cannot connect to FastAPI backend at {API_BASE_URL}. "
            "Start it with: uvicorn backend.main:app --reload"
        ) from exc
    except APIClientError:
        raise
    except Exception as exc:
        raise APIClientError(f"Unexpected API request failure: {exc}") from exc


def api_post(endpoint: str, payload: Dict[str, Any], timeout: int = 10) -> Any:
    """Perform a POST request against the FastAPI backend (HTTP or in-process)."""
    if not API_BASE_URL:
        try:
            resp = _get_local_client().post(endpoint, json=payload)
            return _handle_response(resp)
        except APIClientError:
            raise
        except Exception as exc:
            raise APIClientError(f"Local API request failure: {exc}") from exc

    url = f"{API_BASE_URL}{endpoint}"
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        return _handle_response(resp)
    except requests.exceptions.ConnectionError as exc:
        raise APIClientError(
            f"Cannot connect to FastAPI backend at {API_BASE_URL}."
        ) from exc
    except APIClientError:
        raise
    except Exception as exc:
        raise APIClientError(f"Unexpected API request failure: {exc}") from exc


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
            label = API_BASE_URL or "embedded"
            st.error(f"API Offline ({label})")
        st.caption(
            "Note: Statistical & ML outputs highlight patterns for review and do not "
            "constitute proof of misconduct."
        )
