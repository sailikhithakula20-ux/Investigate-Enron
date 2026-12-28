"""Shared precomputed artifact loader for FastAPI routes."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd

from src.utils.helpers import load_json, to_json_safe
from src.utils.paths import FINDINGS_DIR, NETWORK_GRAPHS_DIR, TABLES_DIR


@lru_cache(maxsize=32)
def read_csv_cached(path_str: str) -> List[Dict[str, Any]]:
    """Read a CSV file and return JSON-safe list of dicts, or empty list if missing."""
    path = Path(path_str)
    if not path.exists():
        return []
    df = pd.read_csv(path)
    return to_json_safe(df.fillna("").to_dict(orient="records"))


def get_json_artifact(directory: Path, filename: str, default: Any = None) -> Any:
    """Load a JSON artifact safely."""
    return to_json_safe(load_json(directory / filename, default=default))


def clear_caches() -> None:
    """Clear cached CSV reads (useful after re-running pipelines)."""
    read_csv_cached.cache_clear()


__all__ = [
    "FINDINGS_DIR",
    "NETWORK_GRAPHS_DIR",
    "TABLES_DIR",
    "read_csv_cached",
    "get_json_artifact",
    "clear_caches",
]
