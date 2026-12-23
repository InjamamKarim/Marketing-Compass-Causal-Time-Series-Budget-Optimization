"""Data schema, anomaly audit, and seed reproducibility tests."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import load_config
from src.data.generator import generate_dataset
from src.data.validator import audit_and_remediate


def test_deterministic_seed_reproducibility() -> None:
    cfg = load_config()
    d1 = generate_dataset(cfg, write_files=False)
    d2 = generate_dataset(cfg, write_files=False)
    assert np.allclose(d1["nat_df"]["revenue"].to_numpy(), d2["nat_df"]["revenue"].to_numpy())
    assert np.allclose(d1["geo_df"]["spend_ctv"].to_numpy(), d2["geo_df"]["spend_ctv"].to_numpy())


def test_validator_catches_all_injected_anomalies() -> None:
    cfg = load_config()
    data = generate_dataset(cfg, write_files=False)
    geo_clean, nat_clean, report = audit_and_remediate(
        data["geo_df"],
        data["taxonomy"],
        channels=cfg["channels"]["all_media"],
        cpm_lower_ratio=cfg["audit"]["cpm_lower_ratio"],
        cpm_upper_ratio=cfg["audit"]["cpm_upper_ratio"],
        write_outputs=False,
    )
    assert report["status"] == "PASS_WITH_WARNINGS"
    # Must catch both CPM anomalies (pixel outage & bot dupe) and clicks > impressions
    checks_caught = {r["check"] for r in report["remediation_log"]}
    assert "cpm_consistency" in checks_caught
    assert "clicks_le_impressions" in checks_caught
    assert len(report["remediation_log"]) >= 3

    # After remediation, funnel monotonicity holds universally across all geos/weeks
    for ch in cfg["channels"]["all_media"]:
        assert (geo_clean[f"clicks_{ch}"] <= geo_clean[f"impressions_{ch}"]).all()
        assert (geo_clean[f"spend_{ch}"] >= 0).all()
    assert len(nat_clean) == cfg["project"]["n_weeks"]
    assert nat_clean["week_idx"].is_monotonic_increasing


def test_geo_holdout_blackout_applied_strictly_to_treated_cells() -> None:
    cfg = load_config()
    data = generate_dataset(cfg, write_files=False)
    geo_df = data["geo_df"]
    ho = cfg["geo"]["holdout"]
    treated = geo_df[
        (geo_df["geo"].isin(ho["treated_geos"]))
        & (geo_df["week_idx"] >= ho["start_week_idx"])
        & (geo_df["week_idx"] < ho["start_week_idx"] + ho["n_weeks"])
    ]
    control = geo_df[
        (~geo_df["geo"].isin(ho["treated_geos"]))
        & (geo_df["week_idx"] >= ho["start_week_idx"])
        & (geo_df["week_idx"] < ho["start_week_idx"] + ho["n_weeks"])
    ]
    assert len(treated) == len(ho["treated_geos"]) * ho["n_weeks"]
    assert (treated[f"spend_{ho['channel']}"] == 0.0).all()
    assert (control[f"spend_{ho['channel']}"] > 0.0).all()
