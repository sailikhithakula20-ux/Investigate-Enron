"""Centralized path management and configuration loading using pathlib."""

from pathlib import Path
from typing import Any, Dict
import yaml


PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
CONFIG_PATH: Path = PROJECT_ROOT / "config.yaml"


def load_config(config_path: Path = CONFIG_PATH) -> Dict[str, Any]:
    """Load project configuration from YAML file."""
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


CONFIG: Dict[str, Any] = load_config()


def get_path(key: str, default_relative: str = "") -> Path:
    """Resolve a configured path relative to PROJECT_ROOT."""
    rel = CONFIG.get("paths", {}).get(key, default_relative)
    return (PROJECT_ROOT / rel).resolve()


RAW_MAILDIR: Path = get_path("raw_maildir", "data/raw/maildir")
INTERIM_DIR: Path = get_path("interim_dir", "data/interim")
PROCESSED_DIR: Path = get_path("processed_dir", "data/processed")
CLEANED_DIR: Path = get_path("cleaned_dir", "data/processed/cleaned")
MODELS_DIR: Path = get_path("models_dir", "models")
ISOLATION_FOREST_DIR: Path = get_path("isolation_forest_dir", "models/isolation_forest")
NLP_MODELS_DIR: Path = get_path("nlp_models_dir", "models/nlp")
OUTPUTS_DIR: Path = get_path("outputs_dir", "outputs")
FIGURES_DIR: Path = get_path("figures_dir", "outputs/figures")
TABLES_DIR: Path = get_path("tables_dir", "outputs/tables")
NETWORK_GRAPHS_DIR: Path = get_path("network_graphs_dir", "outputs/network_graphs")
FINDINGS_DIR: Path = get_path("findings_dir", "outputs/findings")


def ensure_project_dirs() -> None:
    """Create all working directories if they do not exist (never modifies raw_maildir)."""
    for directory in (
        INTERIM_DIR,
        PROCESSED_DIR,
        CLEANED_DIR,
        MODELS_DIR,
        ISOLATION_FOREST_DIR,
        NLP_MODELS_DIR,
        OUTPUTS_DIR,
        FIGURES_DIR,
        TABLES_DIR,
        NETWORK_GRAPHS_DIR,
        FINDINGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
