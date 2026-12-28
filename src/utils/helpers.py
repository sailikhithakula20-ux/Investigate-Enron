"""Shared helper utilities for JSON serialization, logging, and safe I/O."""

import json
import logging
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a formatted console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def to_json_safe(obj: Any) -> Any:
    """Recursively convert Pandas/NumPy objects into JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) or np.isinf(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return None if pd.isna(obj) else obj.isoformat()
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    if obj is pd.NA:
        return None
    return obj


def save_json(data: Any, path: Path) -> None:
    """Save a Python object as formatted JSON after ensuring parent directory exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(to_json_safe(data), f, indent=2, ensure_ascii=False)


def load_json(path: Path, default: Any = None) -> Any:
    """Load JSON from path, returning default if missing or unreadable."""
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return default
