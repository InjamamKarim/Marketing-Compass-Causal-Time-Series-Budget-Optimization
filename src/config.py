"""Configuration loader and repository path helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration dictionary from disk."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def ensure_project_dirs() -> dict[str, Path]:
    """Create standard project output directories if missing and return paths."""
    dirs = {
        "data_raw": REPO_ROOT / "data" / "raw",
        "data_processed": REPO_ROOT / "data" / "processed",
        "reports": REPO_ROOT / "reports",
        "docs": REPO_ROOT / "docs",
        "figures": REPO_ROOT / "docs" / "figures",
        "notebooks": REPO_ROOT / "notebooks",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs
