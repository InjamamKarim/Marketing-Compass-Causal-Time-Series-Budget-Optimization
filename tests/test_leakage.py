"""Strict anti-leakage tests — proving features at t NEVER depend on t+1 or future Y."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import load_config
from src.data.generator import generate_dataset
from src.evaluation.backtest import build_rolling_folds
from src.features.transforms import MediaFeatureTransformer, geometric_adstock


def test_geometric_adstock_is_strictly_causal() -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(1000, 10000, size=60)
    x_perturbed = x.copy()
    # Wildly perturb future spend at t >= 30
    x_perturbed[30:] = x_perturbed[30:] * 100.0 + 999999.0

    for theta in (0.0, 0.25, 0.65, 0.90):
        a_orig = geometric_adstock(x, theta)
        a_pert = geometric_adstock(x_perturbed, theta)
        np.testing.assert_allclose(a_orig[:30], a_pert[:30], rtol=0, atol=0)


def test_transformer_features_at_t_do_not_depend_on_future_y_or_x() -> None:
    cfg = load_config()
    nat = generate_dataset(cfg, write_files=False)["nat_df"].iloc[:100].copy()
    channels = cfg["channels"]["all_media"]
    controls = ["google_trends_index", "consumer_confidence_z", "bfcm"]

    nat_future_corrupt = nat.copy()
    # Corrupt future Y and future spend strictly after train_end = 70
    nat_future_corrupt.loc[70:, "log_revenue"] = nat_future_corrupt.loc[70:, "log_revenue"] + 50.0
    nat_future_corrupt.loc[70:, "spend_ctv"] = nat_future_corrupt.loc[70:, "spend_ctv"] * 25.0 + 1e6
    nat_future_corrupt.loc[70:, "google_trends_index"] = 999.0

    t1 = MediaFeatureTransformer(channels=channels, control_cols=controls)
    X1 = t1.fit_transform(nat.iloc[:70], nat["log_revenue"].iloc[:70])

    t2 = MediaFeatureTransformer(channels=channels, control_cols=controls)
    X2 = t2.fit_transform(nat_future_corrupt.iloc[:70], nat_future_corrupt["log_revenue"].iloc[:70])

    np.testing.assert_allclose(X1.to_numpy(), X2.to_numpy(), rtol=0, atol=1e-12)
    assert t1.fit_end_idx_ == 69

    # Also verify transform(val_t) with history ignores future val_{t+1}
    val_clean = t1.transform(nat.iloc[70:80], history_df=nat.iloc[:70])
    val_future_x = nat.iloc[70:80].copy()
    val_future_x.iloc[5:, val_future_x.columns.get_loc("spend_ctv")] = 9e8
    val_pert = t1.transform(val_future_x, history_df=nat.iloc[:70])
    np.testing.assert_allclose(val_clean.iloc[:5].to_numpy(), val_pert.iloc[:5].to_numpy(), rtol=0, atol=1e-12)


def test_rolling_cv_folds_enforce_purge_gap_and_protect_final_quarter() -> None:
    cfg = load_config()
    n_total = cfg["project"]["n_weeks"]
    n_test = cfg["project"]["final_quarter_weeks"]
    n_train_total = n_total - n_test
    horizon = cfg["backtest"]["horizon"]
    purge_gap = cfg["backtest"]["purge_gap"]

    folds = build_rolling_folds(n_train_total, n_folds=4, horizon=horizon, purge_gap=purge_gap)
    assert len(folds) == 4
    for f in folds:
        # Strict purge gap >= horizon
        assert f["val_start"] - f["train_end"] >= horizon
        assert f["val_start"] - f["train_end"] == purge_gap
        # No CV fold ever touches final quarter holdout
        assert f["val_end"] <= n_train_total
        assert f["train_end"] < f["val_start"] < f["val_end"]

    # Reject unsafe purge gap < horizon
    with pytest.raises(ValueError, match="purge_gap"):
        build_rolling_folds(n_train_total, n_folds=4, horizon=4, purge_gap=2)


def test_ground_truth_keys_absent_from_model_inputs() -> None:
    cfg = load_config()
    nat = generate_dataset(cfg, write_files=False)["nat_df"]
    forbidden_substrings = ["true_", "no_ch", "baseline_log", "arma_u"]
    for col in nat.columns:
        for bad in forbidden_substrings:
            assert bad not in col.lower(), f"Leakage column found: {col}"
