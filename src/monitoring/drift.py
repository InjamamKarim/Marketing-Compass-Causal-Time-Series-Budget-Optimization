"""Drift & model health monitoring: PSI, KS test, residual CUSUM, coverage breach alerts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 4) -> float:
    """Population Stability Index (PSI) between training and recent spend distributions.

    Uses adaptive quartile-capped binning and Laplace smoothing so quarterly windows
    (e.g., 13 weeks) do not suffer empty-bin log blow-ups.
    Interpretation: < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 significant drift.
    """
    exp_arr = np.asarray(expected, dtype=float)
    act_arr = np.asarray(actual, dtype=float)
    eff_bins = int(min(n_bins, max(3, len(act_arr) // 3)))
    edges = np.quantile(exp_arr, np.linspace(0.0, 1.0, eff_bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    exp_cnt = np.histogram(exp_arr, bins=edges)[0] / max(len(exp_arr), 1)
    act_cnt = np.histogram(act_arr, bins=edges)[0] / max(len(act_arr), 1)
    # Laplace smoothing prevents artificial PSI spikes on small evaluation windows
    eps = 0.01
    exp_c = (exp_cnt + eps) / (1.0 + eps * (len(edges) - 1))
    act_c = (act_cnt + eps) / (1.0 + eps * (len(edges) - 1))
    return float(np.sum((act_c - exp_c) * np.log(act_c / exp_c)))


def monitor_production_health(
    train_df: pd.DataFrame,
    recent_df: pd.DataFrame,
    train_residuals: np.ndarray,
    recent_errors: np.ndarray,
    recent_lower_90: np.ndarray,
    recent_upper_90: np.ndarray,
    channels: list[str],
) -> dict[str, Any]:
    """Evaluate spend drift, residual shift, and interval coverage alerts for Q4 monitor window."""
    # 1. Per-channel spend drift (PSI + KS) -> Hill-curve extrapolation guard
    channel_drift: list[dict[str, Any]] = []
    for ch in channels:
        col = f"spend_{ch}"
        tr_vals = train_df[col].to_numpy(dtype=float)
        re_vals = recent_df[col].to_numpy(dtype=float)
        psi = compute_psi(tr_vals, re_vals)
        ks_stat, ks_p = ks_2samp(tr_vals, re_vals)
        out_of_range = float(np.mean((re_vals < tr_vals.min()) | (re_vals > tr_vals.max())))
        status = "ALERT" if (psi >= 0.25 or out_of_range > 0.15) else "WATCH" if psi >= 0.10 else "OK"
        channel_drift.append(
            {
                "channel": ch,
                "psi": round(psi, 3),
                "ks_stat": round(float(ks_stat), 3),
                "ks_pvalue": round(float(ks_p), 4),
                "pct_outside_train_range": round(100.0 * out_of_range, 1),
                "status": status,
            }
        )

    # 2. Residual mean/variance shift
    tr_sd = max(float(np.std(train_residuals, ddof=1)), 1e-8)
    tr_mu = float(np.mean(train_residuals))
    re_mu = float(np.mean(recent_errors))
    re_sd = float(np.std(recent_errors, ddof=1)) if len(recent_errors) > 1 else 0.0
    z_mean_shift = (re_mu - tr_mu) / (tr_sd / np.sqrt(max(len(recent_errors), 1)))
    var_ratio = (re_sd / tr_sd) ** 2

    # 3. Realized 90% coverage breach check
    y_rec = recent_df["log_revenue"].to_numpy(dtype=float)
    cov_90 = float(np.mean((y_rec >= recent_lower_90) & (y_rec <= recent_upper_90)))
    cov_status = "ALERT" if cov_90 < 0.70 else "WATCH" if cov_90 < 0.80 else "OK"
    resid_status = "ALERT" if (abs(z_mean_shift) > 2.5 or var_ratio > 2.5) else "OK"

    retrain_triggered = (
        cov_status == "ALERT"
        or resid_status == "ALERT"
        or any(d["status"] == "ALERT" for d in channel_drift)
    )

    return {
        "channel_spend_drift": channel_drift,
        "residual_monitor": {
            "train_resid_sd": round(tr_sd, 4),
            "recent_error_mean": round(re_mu, 4),
            "recent_error_sd": round(re_sd, 4),
            "mean_shift_zscore": round(float(z_mean_shift), 3),
            "variance_ratio": round(float(var_ratio), 3),
            "status": resid_status,
        },
        "coverage_monitor": {
            "nominal_coverage": 0.90,
            "observed_coverage": round(cov_90, 4),
            "status": cov_status,
        },
        "retrain_triggered": bool(retrain_triggered),
        "recommended_action": (
            "Trigger ad-hoc recalibration & inspect exogenous intervention (geo-holdout CTV blackout)."
            if retrain_triggered
            else "Maintain standard quarterly refresh cadence."
        ),
    }
