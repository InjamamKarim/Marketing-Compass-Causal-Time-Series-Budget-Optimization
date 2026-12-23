"""Causal diagnostics: placebo-in-time, geo-holdout CausalImpact, placebo-in-space, prior sensitivity."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.features.transforms import MediaFeatureTransformer
from src.models.bsts import BSTSModel


def run_placebo_in_time(
    tr_df: pd.DataFrame,
    X_tr_bsts: pd.DataFrame,
    cfg: dict[str, Any],
    horizon: int = 4,
) -> list[dict[str, Any]]:
    """Run fake intervention CausalImpact tests inside the clean pre-period.

    Expects: 95% credible intervals cover 0 and two-sided tail p > 0.05 (no false positives!).
    """
    bc = cfg["models"]["bsts"]
    results: list[dict[str, Any]] = []
    for t0 in cfg["backtest"]["placebo_week_indices"]:
        if t0 + horizon > len(tr_df):
            continue
        X_pre = X_tr_bsts.iloc[:t0]
        y_pre = tr_df["log_revenue"].to_numpy(dtype=float)[:t0]
        X_post = X_tr_bsts.iloc[t0 : t0 + horizon]
        y_post = tr_df["log_revenue"].to_numpy(dtype=float)[t0 : t0 + horizon]
        dates = tr_df["date"].iloc[t0 : t0 + horizon].tolist()

        model = BSTSModel(
            n_harmonics=cfg["features"]["fourier_k"],
            seasonal_period=cfg["features"]["seasonal_period"],
            n_chains=2,
            n_warmup=300,
            n_samples=350,
            zellner_g=bc["zellner_g"],
            prior_inclusion_prob=bc["prior_inclusion_prob"],
            level_ig_a=bc["level_ig_a"],
            level_ig_b=bc["level_ig_b"],
            slope_ig_a=bc["slope_ig_a"],
            slope_ig_b=bc["slope_ig_b"],
            season_ig_a=bc["season_ig_a"],
            season_ig_b=bc["season_ig_b"],
            obs_ig_a=bc["obs_ig_a"],
            obs_ig_b=bc["obs_ig_b"],
            seed=int(cfg["project"]["seed"]) + int(t0),
        ).fit(X_pre, y_pre)
        ci = model.causal_impact(X_post, y_post, post_dates=dates, exponentiate=True)
        covers_zero = bool(ci.abs_effect_cum_lower_95 <= 0.0 <= ci.abs_effect_cum_upper_95)
        results.append(
            {
                "placebo_start_week_idx": int(t0),
                "start_date": dates[0],
                "end_date": dates[-1],
                "cum_effect_usd": round(ci.abs_effect_cum, 2),
                "lower_95_usd": round(ci.abs_effect_cum_lower_95, 2),
                "upper_95_usd": round(ci.abs_effect_cum_upper_95, 2),
                "rel_effect_pct": round(ci.rel_effect_pct, 2),
                "tail_pvalue": ci.tail_prob_two_sided,
                "covers_zero": covers_zero,
                "false_positive": bool(not covers_zero),
            }
        )
    return results


def run_geo_holdout_and_placebo_space(
    geo_df: pd.DataFrame,
    cfg: dict[str, Any],
    ground_truth: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate causal CTV lift via 4-week geo-holdout synthetic-control BSTS + placebo-in-space.

    Uses control DMAs' log revenue as contemporaneous synthetic-control covariates
    (exact Google CausalImpact setup, Brodersen et al. 2015!) with spike-and-slab selection.
    Also runs a Difference-in-Differences (DiD) check and assigns each control DMA as a
    fake treated geo (placebo-in-space).
    """
    ho = cfg["geo"]["holdout"]
    treated_geos = list(ho["treated_geos"])
    all_geos = sorted(geo_df["geo"].unique().tolist())
    control_geos = [g for g in all_geos if g not in treated_geos]
    t_start = int(ho["start_week_idx"])
    t_end = t_start + int(ho["n_weeks"])

    pivot = geo_df.pivot(index="week_idx", columns="geo", values="revenue").sort_index()
    dates = geo_df.groupby("week_idx")["date"].first().sort_index().tolist()

    # Treated group aggregate revenue vs log control DMAs
    y_treated_rev = pivot[treated_geos].sum(axis=1).to_numpy(dtype=float)
    y_treated_log = np.log(y_treated_rev)
    X_ctrl_log = pd.DataFrame(
        {f"log_rev_{g}": np.log(pivot[g].to_numpy(dtype=float)) for g in control_geos}
    )

    bc = cfg["models"]["bsts"]
    sc_model = BSTSModel(
        n_harmonics=2,
        seasonal_period=cfg["features"]["seasonal_period"],
        n_chains=4,
        n_warmup=450,
        n_samples=450,
        zellner_g=25.0,
        prior_inclusion_prob=0.70,
        level_ig_a=bc["level_ig_a"],
        level_ig_b=0.00015,
        slope_ig_a=bc["slope_ig_a"],
        slope_ig_b=0.000005,
        season_ig_a=bc["season_ig_a"],
        season_ig_b=0.00005,
        obs_ig_a=bc["obs_ig_a"],
        obs_ig_b=0.0004,
        seed=int(cfg["project"]["seed"]) + 505,
    ).fit(X_ctrl_log.iloc[:t_start], y_treated_log[:t_start])

    ci = sc_model.causal_impact(
        X_ctrl_log.iloc[t_start:t_end],
        y_treated_log[t_start:t_end],
        post_dates=dates[t_start:t_end],
        exponentiate=True,
    )

    # Spend saved in treated DMAs during blackout
    ho_ch = ho["channel"]
    ctv_pre_avg = float(
        geo_df.loc[
            (geo_df["geo"].isin(treated_geos)) & (geo_df["week_idx"] < t_start),
            f"spend_{ho_ch}",
        ].sum()
        / t_start
        * (t_end - t_start)
    )
    # Note: ground truth provides exact planned spend saved; fallback to pre-period avg
    if ground_truth is not None:
        spend_saved = float(ground_truth["geo_holdout"]["true_treated_ctv_spend_saved_4w"])
        true_loss = float(ground_truth["geo_holdout"]["true_treated_rev_loss_4w"])
    else:
        spend_saved = ctv_pre_avg
        true_loss = float("nan")

    # Note: ci.abs_effect_cum is (actual - counterfactual) < 0 for a blackout!
    est_loss = -ci.abs_effect_cum
    est_loss_lo = -ci.abs_effect_cum_upper_95
    est_loss_hi = -ci.abs_effect_cum_lower_95
    est_iroi = est_loss / max(spend_saved, 1.0)
    est_iroi_lo = est_loss_lo / max(spend_saved, 1.0)
    est_iroi_hi = est_loss_hi / max(spend_saved, 1.0)

    # Simple 4w-pre vs 4w-post Difference-in-Differences cross-check
    ctrl_tot = pivot[control_geos].sum(axis=1).to_numpy(dtype=float)
    ratio_pre = float(np.mean(y_treated_rev[t_start - 12 : t_start] / ctrl_tot[t_start - 12 : t_start]))
    did_cf = ctrl_tot[t_start:t_end] * ratio_pre
    did_loss = float(np.sum(did_cf - y_treated_rev[t_start:t_end]))

    # Placebo-in-space: swap each control DMA into "treated" role against remaining controls
    placebo_space: list[dict[str, Any]] = []
    for fake_geo in control_geos:
        donors = [g for g in control_geos if g != fake_geo]
        y_fake = np.log(pivot[fake_geo].to_numpy(dtype=float))
        X_don = pd.DataFrame({f"log_rev_{g}": np.log(pivot[g].to_numpy(dtype=float)) for g in donors})
        pm = BSTSModel(
            n_harmonics=2,
            seasonal_period=cfg["features"]["seasonal_period"],
            n_chains=2,
            n_warmup=250,
            n_samples=250,
            zellner_g=25.0,
            prior_inclusion_prob=0.70,
            level_ig_b=0.0002,
            season_ig_b=0.00008,
            obs_ig_b=0.0006,
            seed=int(cfg["project"]["seed"]) + len(fake_geo) * 31,
        ).fit(X_don.iloc[:t_start], y_fake[:t_start])
        pci = pm.causal_impact(
            X_don.iloc[t_start:t_end],
            y_fake[t_start:t_end],
            post_dates=dates[t_start:t_end],
            exponentiate=True,
        )
        placebo_space.append(
            {
                "geo": fake_geo,
                "rel_effect_pct": round(pci.rel_effect_pct, 2),
                "cum_effect_usd": round(pci.abs_effect_cum, 2),
                "covers_zero": bool(pci.abs_effect_cum_lower_95 <= 0.0 <= pci.abs_effect_cum_upper_95),
            }
        )

    # Exact rank-based placebo-in-space p-value (extreme rel drop relative to controls)
    all_abs_rel = [abs(ci.rel_effect_pct)] + [abs(r["rel_effect_pct"]) for r in placebo_space]
    rank_pval = float(sum(v >= abs(ci.rel_effect_pct) for v in all_abs_rel) / len(all_abs_rel))

    return {
        "channel": ho_ch,
        "treated_geos": treated_geos,
        "control_geos": control_geos,
        "window_dates": [dates[t_start], dates[t_end - 1]],
        "est_treated_rev_loss_4w": round(est_loss, 2),
        "est_loss_lower_95": round(est_loss_lo, 2),
        "est_loss_upper_95": round(est_loss_hi, 2),
        "did_rev_loss_4w": round(did_loss, 2),
        "true_treated_rev_loss_4w": round(true_loss, 2),
        "spend_saved_4w": round(spend_saved, 2),
        "est_holdout_iroi": round(est_iroi, 3),
        "est_holdout_iroi_lower_95": round(est_iroi_lo, 3),
        "est_holdout_iroi_upper_95": round(est_iroi_hi, 3),
        "rel_effect_pct": round(ci.rel_effect_pct, 2),
        "tail_pvalue": ci.tail_prob_two_sided,
        "prob_causal_effect_pct": ci.prob_causal_effect_pct,
        "placebo_space_rank_pvalue": round(rank_pval, 4),
        "placebo_space_geos": placebo_space,
        "synthetic_control_pips": {
            c.replace("log_rev_", ""): round(float(v), 3)
            for c, v in zip(X_ctrl_log.columns, sc_model.gamma_draws_.mean(axis=0))
        },
        "series": {
            "dates": dates[t_start - 16 : t_end],
            "actual_rev": [round(float(v), 2) for v in y_treated_rev[t_start - 16 : t_end]],
            "cf_mean": [round(float(v), 2) for v in list(y_treated_rev[t_start - 16 : t_start]) + list(ci.pred_mean)],
            "cf_lower_95": [round(float(v), 2) for v in list(y_treated_rev[t_start - 16 : t_start]) + list(ci.pred_lower_95)],
            "cf_upper_95": [round(float(v), 2) for v in list(y_treated_rev[t_start - 16 : t_start]) + list(ci.pred_upper_95)],
            "point_effect": [round(float(v), 2) for v in ci.point_effect_mean],
            "post_dates": dates[t_start:t_end],
        },
    }


def run_prior_sensitivity_analysis(
    tr_df: pd.DataFrame,
    X_tr_bsts: pd.DataFrame,
    cfg: dict[str, Any],
    focus_channels: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Quantify Bayesian robustness of estimated channel betas/ROIs across priors."""
    targets = focus_channels or ["ctv", "paid_search", "email", "radio_decoy"]
    bc = cfg["models"]["bsts"]
    sc = cfg["sensitivity"]
    y_tr = tr_df["log_revenue"].to_numpy(dtype=float)

    configs: list[tuple[str, float, float, float]] = []
    # 1. Vary prior inclusion probability
    for pip_val in sc["prior_inclusion_probs"]:
        configs.append((f"pip={pip_val:.2f}", float(pip_val), float(bc["zellner_g"]), 1.0))
    # 2. Vary Zellner's g
    for g_val in sc["zellner_g_values"]:
        if float(g_val) == float(bc["zellner_g"]):
            continue
        configs.append((f"g={g_val:.0f}", float(bc["prior_inclusion_prob"]), float(g_val), 1.0))
    # 3. Vary state innovation scale
    for mult in sc["level_scale_multipliers"]:
        if float(mult) == 1.0:
            continue
        configs.append((f"level_b_x{mult:.1f}", float(bc["prior_inclusion_prob"]), float(bc["zellner_g"]), float(mult)))

    rows: list[dict[str, Any]] = []
    for label, pip_val, g_val, lvl_mult in configs:
        m = BSTSModel(
            n_harmonics=cfg["features"]["fourier_k"],
            seasonal_period=cfg["features"]["seasonal_period"],
            n_chains=2,
            n_warmup=280,
            n_samples=320,
            zellner_g=g_val,
            prior_inclusion_prob=pip_val,
            level_ig_a=bc["level_ig_a"],
            level_ig_b=bc["level_ig_b"] * lvl_mult,
            slope_ig_a=bc["slope_ig_a"],
            slope_ig_b=bc["slope_ig_b"],
            season_ig_a=bc["season_ig_a"],
            season_ig_b=bc["season_ig_b"],
            obs_ig_a=bc["obs_ig_a"],
            obs_ig_b=bc["obs_ig_b"],
            seed=int(cfg["project"]["seed"]) + 33,
        ).fit(X_tr_bsts, y_tr)
        coefs = m.get_coefficients().set_index("feature")
        for ch in targets:
            col = f"media_{ch}"
            if col not in coefs.index:
                continue
            r = coefs.loc[col]
            rows.append(
                {
                    "prior_setting": label,
                    "channel": ch,
                    "beta_mean": round(float(r["estimate"]), 4),
                    "beta_lower_95": round(float(r["lower_95"]), 4),
                    "beta_upper_95": round(float(r["upper_95"]), 4),
                    "pip": round(float(r["pip"]), 3),
                }
            )
    return rows
