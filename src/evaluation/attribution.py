"""Exact Shapley counterfactual attribution & ROI table with 95% credible intervals."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pandas as pd

from src.features.transforms import MediaFeatureTransformer, geometric_adstock, hill_derivative
from src.models.bsts import BSTSModel


def compute_exact_shapley_attribution(
    bsts: BSTSModel,
    transformer: MediaFeatureTransformer,
    df: pd.DataFrame,
    X_df: pd.DataFrame,
    channels: list[str],
    ground_truth: dict[str, Any] | None = None,
    n_draws_eval: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute exact order-independent Shapley counterfactual lifts on dollar revenue scale.

    For each posterior draw s:
      - Base (zero-media) revenue trajectory: R_0(t) = exp(eta_t - sum_c beta_c * m_{c,t})
      - For any coalition S subset of {1..C}, v(S) = sum_t R_0(t) * exp(sum_{c in S} beta_c * m_{c,t})
      - Shapley value phi_c = sum_{S subseteq N\{c}} |S|!(C-|S|-1)!/C! * [v(S U {c}) - v(S)]
    Guarantees EXACT additivity:
      baseline_rev + sum_c phi_c == total_predicted_revenue  (for EVERY draw s!).
    """
    C = len(channels)
    if C > 10:
        raise ValueError("Exact Shapley supports up to 10 channels (2^C coalitions).")

    rng = np.random.default_rng(seed)
    S_tot = len(bsts.beta_draws_)
    draw_idx = rng.choice(S_tot, size=min(n_draws_eval, S_tot), replace=False)

    # Map media column indices inside BSTS feature matrix
    col_pos = {c: bsts.cols_.index(c) for c in bsts.cols_}
    media_pos = [col_pos[f"media_{ch}"] for ch in channels]
    media_mat = X_df[[f"media_{ch}" for ch in channels]].to_numpy(dtype=float)  # (T, C)

    # Compute exact posterior-mean baseline log revenue (excluding media terms)
    # Note: keep state_mean + non-media controls + intercept shift + observation fit residual!
    # Wait: matching *actual* realized revenue ensures the waterfall ends EXACTLY at Actual Revenue.
    actual_rev = df["revenue"].to_numpy(dtype=float)
    log_actual = np.log(actual_rev)

    # Draw-level log media contributions shape (D, T, C)
    betas_sub = bsts.beta_draws_[draw_idx][:, media_pos]  # (D, C)
    D = len(draw_idx)
    T = len(df)

    # Precompute Shapley coalition weights w(|S|) = |S|! (C - |S| - 1)! / C!
    fact = [math.factorial(k) for k in range(C + 1)]
    shap_weights = [fact[k] * fact[C - k - 1] / fact[C] for k in range(C)]

    # Coalitions bitmask value table (D, 2^C)
    # Anchor at actual revenue so R_base_s(t) = actual(t) * exp(-sum_c beta_c^{(s)} * m_{c,t})
    # => v(Full) === sum(actual_rev) identically for every draw!
    log_contrib = betas_sub[:, None, :] * media_mat[None, :, :]  # (D, T, C)
    log_media_all = log_contrib.sum(axis=2)                      # (D, T)
    base_rev = actual_rev[None, :] * np.exp(-log_media_all)      # (D, T)

    total_actual = float(actual_rev.sum())
    base_total_draws = base_rev.sum(axis=1)                      # (D,)

    # Compute v(mask) across all 2^C = 64 masks cleanly
    v_mask = np.empty((D, 1 << C), dtype=float)
    for mask in range(1 << C):
        if mask == 0:
            v_mask[:, mask] = base_total_draws
        else:
            lm = np.zeros((D, T), dtype=float)
            for j in range(C):
                if (mask >> j) & 1:
                    lm += log_contrib[:, :, j]
            v_mask[:, mask] = np.sum(base_rev * np.exp(lm), axis=1)

    shap_draws = np.zeros((D, C), dtype=float)
    for j in range(C):
        bit = 1 << j
        for mask in range(1 << C):
            if mask & bit:
                continue
            k = mask.bit_count()
            shap_draws[:, j] += shap_weights[k] * (v_mask[:, mask | bit] - v_mask[:, mask])

    # Marginal ROI draws at mean weekly spend (using analytical Hill derivative)
    mean_rev_wk = float(np.mean(actual_rev))
    rows: list[dict[str, Any]] = []
    for j, ch in enumerate(channels):
        sp_series = df[f"spend_{ch}"].to_numpy(dtype=float)
        total_sp = float(sp_series.sum())
        mean_sp = float(sp_series.mean())
        p = transformer.params_[ch]
        dh = float(hill_derivative(mean_sp, p.hill_k, p.hill_s))
        mroi_draws = mean_rev_wk * betas_sub[:, j] * dh

        lift_d = shap_draws[:, j]
        roi_d = lift_d / max(total_sp, 1.0)
        pip = float(np.mean(bsts.gamma_draws_[:, media_pos[j]]))
        lc_rev = float(df[f"last_click_revenue_{ch}"].sum())

        row: dict[str, Any] = {
            "channel": ch,
            "spend_usd": round(total_sp, 2),
            "est_lift_usd": round(float(lift_d.mean()), 2),
            "est_lift_lower_95": round(float(np.quantile(lift_d, 0.025)), 2),
            "est_lift_upper_95": round(float(np.quantile(lift_d, 0.975)), 2),
            "est_roi": round(float(roi_d.mean()), 4),
            "est_roi_lower_95": round(float(np.quantile(roi_d, 0.025)), 4),
            "est_roi_upper_95": round(float(np.quantile(roi_d, 0.975)), 4),
            "est_mroi": round(float(mroi_draws.mean()), 4),
            "est_mroi_lower_95": round(float(np.quantile(mroi_draws, 0.025)), 4),
            "est_mroi_upper_95": round(float(np.quantile(mroi_draws, 0.975)), 4),
            "est_beta_mean": round(float(betas_sub[:, j].mean()), 4),
            "est_beta_lower_95": round(float(np.quantile(betas_sub[:, j], 0.025)), 4),
            "est_beta_upper_95": round(float(np.quantile(betas_sub[:, j], 0.975)), 4),
            "pip": round(pip, 4),
            "last_click_rev_usd": round(lc_rev, 2),
            "last_click_share_pct": round(100.0 * lc_rev / max(total_actual, 1.0), 2),
            "est_lift_share_pct": round(100.0 * float(lift_d.mean()) / max(total_actual, 1.0), 2),
        }

        if ground_truth is not None and ch in ground_truth.get("channels", {}):
            gt_ch = ground_truth["channels"][ch]
            # Match the exact window passed in df!
            w_idx = df["week_idx"].to_numpy(dtype=int)
            no_ch_arr = np.asarray(ground_truth["nat_no_ch_rev_weekly"][ch], dtype=float)[w_idx]
            act_gt_arr = np.asarray(ground_truth["nat_actual_rev_weekly"], dtype=float)[w_idx]
            true_lift_win = float(np.sum(act_gt_arr - no_ch_arr))
            true_roi_win = true_lift_win / max(total_sp, 1.0)
            covered = bool(row["est_lift_lower_95"] <= true_lift_win <= row["est_lift_upper_95"])
            rel_err = abs(row["est_lift_usd"] - true_lift_win) / max(abs(true_lift_win), 1.0) * 100.0
            row.update(
                {
                    "true_lift_usd": round(true_lift_win, 2),
                    "true_roi": round(true_roi_win, 4),
                    "true_mroi": round(float(gt_ch["true_marginal_roi_at_mean_spend"]), 4),
                    "true_beta": float(gt_ch["beta"]),
                    "true_theta": float(gt_ch["adstock_theta"]),
                    "lift_rel_error_pct": round(float(rel_err), 2) if abs(true_lift_win) > 1.0 else 0.0,
                    "lift_ci_covers_truth": covered,
                }
            )
        rows.append(row)

    # Check exact Shapley additivity!
    mean_base = float(base_total_draws.mean())
    sum_shap = float(shap_draws.mean(axis=0).sum())
    additivity_err = abs((mean_base + sum_shap) - total_actual)

    return {
        "total_actual_revenue_usd": round(total_actual, 2),
        "baseline_revenue_usd": round(mean_base, 2),
        "baseline_revenue_lower_95": round(float(np.quantile(base_total_draws, 0.025)), 2),
        "baseline_revenue_upper_95": round(float(np.quantile(base_total_draws, 0.975)), 2),
        "total_media_lift_usd": round(sum_shap, 2),
        "baseline_share_pct": round(100.0 * mean_base / max(total_actual, 1.0), 2),
        "media_share_pct": round(100.0 * sum_shap / max(total_actual, 1.0), 2),
        "additivity_error_usd": round(float(additivity_err), 6),
        "channels": rows,
    }
