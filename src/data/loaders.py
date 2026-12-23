"""Dataset loaders plus optional local CSV adapter for Criteo / Google Trends."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import REPO_ROOT


def load_raw_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load generated raw geo panel, national weekly series, and channel taxonomy."""
    base = data_dir if data_dir is not None else (REPO_ROOT / "data" / "raw")
    geo_df = pd.read_csv(base / "geo_weekly_panel.csv")
    nat_df = pd.read_csv(base / "national_weekly.csv")
    taxonomy_df = pd.read_csv(base / "channel_taxonomy.csv")
    return geo_df, nat_df, taxonomy_df


def load_processed_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load audited and remediated geo panel and national weekly tables."""
    base = data_dir if data_dir is not None else (REPO_ROOT / "data" / "processed")
    geo_df = pd.read_csv(base / "geo_weekly_panel_clean.csv")
    nat_df = pd.read_csv(base / "national_weekly_clean.csv")
    return geo_df, nat_df


def load_ground_truth(data_dir: Path | None = None) -> dict[str, Any]:
    """Load ground-truth DGP metrics strictly for post-fit evaluation audits."""
    base = data_dir if data_dir is not None else (REPO_ROOT / "data" / "raw")
    with (base / "ground_truth.json").open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_external_trends_adapter(csv_path: str | Path, target_nat_df: pd.DataFrame) -> pd.DataFrame:
    """Optional adapter to merge a user-downloaded public Google Trends CSV onto weekly data.

    Expects columns ['date', 'trend_value'] (no network calls are made).
    Returns a copy of target_nat_df with standardized 'google_trends_index'.
    """
    ext = pd.read_csv(csv_path)
    ext["date"] = pd.to_datetime(ext["date"]).dt.strftime("%Y-%m-%d")
    merged = target_nat_df.merge(ext[["date", "trend_value"]], on="date", how="left")
    vals = merged["trend_value"].ffill().bfill().to_numpy(dtype=float)
    sd = float(np.std(vals))
    merged["google_trends_index"] = (vals - float(np.mean(vals))) / (sd if sd > 1e-8 else 1.0)
    return merged.drop(columns=["trend_value"])
