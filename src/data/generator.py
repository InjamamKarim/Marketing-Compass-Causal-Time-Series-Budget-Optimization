"""Synthetic DTC Marketing Mix & Geo-Holdout data generator with known ground truth.

Zero paid APIs, zero external scraping, 100% deterministic (seed from config.yaml).
Generates:
  - data/raw/geo_weekly_panel.csv     (10 DMAs x 156 weeks = 1,560 rows)
  - data/raw/national_weekly.csv      (156 weekly aggregate rows)
  - data/raw/channel_taxonomy.csv     (channel metadata & attribution role)
  - data/raw/ground_truth.json        (planted DGP params & counterfactual lifts,
                                       strictly separated from training pipelines!)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import REPO_ROOT, ensure_project_dirs, load_config
from src.features.transforms import geometric_adstock, hill_saturation


def _holiday_indicators(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Create deterministic US retail DTC holiday flags for weekly Monday dates."""
    out = pd.DataFrame(index=range(len(dates)))
    week_end = dates + pd.Timedelta(days=6)

    bfcm = np.zeros(len(dates), dtype=float)
    christmas = np.zeros(len(dates), dtype=float)
    july4 = np.zeros(len(dates), dtype=float)
    memorial = np.zeros(len(dates), dtype=float)
    labor = np.zeros(len(dates), dtype=float)
    bts = np.zeros(len(dates), dtype=float)
    new_year = np.zeros(len(dates), dtype=float)

    for i, (ws, we) in enumerate(zip(dates, week_end)):
        m, d = ws.month, ws.day
        # Black Friday / Cyber Monday window (late Nov)
        if m == 11 and 20 <= d <= 30:
            bfcm[i] = 1.0
        # Christmas gifting peak (mid Dec)
        if m == 12 and 8 <= d <= 23:
            christmas[i] = 1.0
        # July 4th
        if (ws.month == 7 and ws.day <= 4 <= we.day) or (we.month == 7 and we.day >= 4 and ws.month == 6):
            july4[i] = 1.0
        # Memorial Day (last week of May)
        if m == 5 and d >= 22:
            memorial[i] = 1.0
        # Labor Day (first week of Sep)
        if m == 9 and d <= 7:
            labor[i] = 1.0
        # Back-to-School (mid Aug)
        if m == 8 and 8 <= d <= 24:
            bts[i] = 1.0
        # Post-holiday New Year lull
        if (m == 1 and d <= 10) or (m == 12 and d >= 27):
            new_year[i] = 1.0

    out["bfcm"] = bfcm
    out["christmas"] = christmas
    out["july4"] = july4
    out["memorial_day"] = memorial
    out["labor_day"] = labor
    out["back_to_school"] = bts
    out["new_year"] = new_year
    out["is_holiday"] = (
        (bfcm + christmas + july4 + memorial + labor + bts + new_year) > 0
    ).astype(float)
    return out


def _simulate_arma11_noise(
    n: int, ar: float, ma: float, sigma: float, rng: np.random.Generator
) -> np.ndarray:
    """Simulate stationary, invertible ARMA(1,1) process."""
    eps = rng.normal(0.0, sigma, size=n + 20)
    u = np.zeros(n + 20)
    for t in range(1, n + 20):
        u[t] = ar * u[t - 1] + eps[t] + ma * eps[t - 1]
    return u[20:]


def _simulate_channel_spends(
    n: int,
    t: np.ndarray,
    holidays: pd.DataFrame,
    google_trends: np.ndarray,
    cfg_channels: dict[str, dict[str, float]],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Generate realistic, identifiable weekly spend trajectories per channel.

    - Paid Search tracks category Google Trends & holiday peaks (realistic confounding!).
    - CTV uses bursty flighting waves with rich variance for clean causal identification.
    - Email fires alongside holiday & warm-demand peaks at tiny ESP cost (~2% share).
    - Radio decoy varies independently with zero true revenue effect.
    """
    spends: dict[str, np.ndarray] = {}

    # 1. Paid Search (~$1.55M/yr): tracks demand + independent bid-experiment shocks
    m_ps = cfg_channels["paid_search"]["mean_weekly_spend"]
    ps_factor = (
        1.0
        + 0.24 * google_trends
        + 0.30 * holidays["bfcm"].to_numpy()
        + 0.22 * holidays["christmas"].to_numpy()
        + 0.14 * np.sin(2 * np.pi * t / 26.0 + 0.5)
        + rng.normal(0.0, 0.26, size=n)
    )
    ps_raw = np.clip(ps_factor, 0.25, 2.2)
    spends["paid_search"] = m_ps * ps_raw / ps_raw.mean()

    # 2. CTV (~$1.00M/yr): flighting pulses + test scale-ups/downs for crisp identifiability
    m_ctv = cfg_channels["ctv"]["mean_weekly_spend"]
    flight = (
        0.55
        + 0.45 * np.maximum(0.0, np.sin(2 * np.pi * t / 14.0 + 0.2))
        + 0.50 * (np.sin(2 * np.pi * t / 52.18 - 1.2) > 0.15).astype(float)
        + 0.30 * holidays["bfcm"].to_numpy()
    )
    # Add discrete pulsing (campaign pauses & scale tests)
    wave_blocks = np.repeat(rng.uniform(0.15, 1.85, size=(n // 4) + 1), 4)[:n]
    ctv_raw = np.clip(0.55 * flight + 0.65 * wave_blocks + rng.normal(0.0, 0.12, size=n), 0.08, 2.40)
    spends["ctv"] = m_ctv * ctv_raw / ctv_raw.mean()

    # 3. Paid Social (~$0.95M/yr): periodic creative refresh bursts + moderate noise
    m_soc = cfg_channels["paid_social"]["mean_weekly_spend"]
    soc_raw = (
        0.80
        + 0.35 * np.sin(2 * np.pi * t / 19.0 + 1.1)
        + 0.25 * holidays["bfcm"].to_numpy()
        + 0.18 * holidays["back_to_school"].to_numpy()
        + 0.25 * np.repeat(rng.uniform(0.4, 1.6, size=(n // 5) + 1), 5)[:n]
        + rng.normal(0.0, 0.20, size=n)
    )
    soc_raw = np.clip(soc_raw, 0.15, 2.30)
    spends["paid_social"] = m_soc * soc_raw / soc_raw.mean()

    # 4. Display (~$0.50M/yr): intermittent retargeting + prospecting bursts
    m_disp = cfg_channels["display"]["mean_weekly_spend"]
    disp_raw = np.clip(
        0.75
        + 0.45 * np.cos(2 * np.pi * t / 11.0)
        + 0.30 * np.repeat(rng.uniform(0.2, 1.8, size=(n // 3) + 1), 3)[:n]
        + rng.normal(0.0, 0.25, size=n),
        0.10,
        2.30,
    )
    spends["display"] = m_disp * disp_raw / disp_raw.mean()

    # 5. Email (~$0.08M/yr owned channel): spikes heavily during holidays & promo weeks
    m_em = cfg_channels["email"]["mean_weekly_spend"]
    em_raw = np.clip(
        0.78
        + 0.18 * google_trends
        + 0.45 * holidays["bfcm"].to_numpy()
        + 0.35 * holidays["christmas"].to_numpy()
        + 0.20 * holidays["back_to_school"].to_numpy()
        + 0.18 * holidays["labor_day"].to_numpy()
        + rng.normal(0.0, 0.24, size=n),
        0.20,
        2.40,
    )
    spends["email"] = m_em * em_raw / em_raw.mean()

    # 6. Radio decoy (beta = 0): independent pilot flights
    m_rad = cfg_channels["radio_decoy"]["mean_weekly_spend"]
    rad_raw = np.clip(
        0.60 + 0.65 * np.repeat(rng.uniform(0.0, 1.8, size=(n // 4) + 1), 4)[:n] + rng.normal(0.0, 0.20, size=n),
        0.05,
        2.50,
    )
    spends["radio_decoy"] = m_rad * rad_raw / rad_raw.mean()

    return spends


def generate_dataset(config: dict[str, Any] | None = None, write_files: bool = True) -> dict[str, Any]:
    """Generate synthetic DTC dataset, geo panel, taxonomy, and ground truth."""
    cfg = config if config is not None else load_config()
    rng = np.random.default_rng(cfg["project"]["seed"])
    dgp = cfg["dgp"]
    n = int(cfg["project"]["n_weeks"])
    dates = pd.date_range(cfg["project"]["start_date"], periods=n, freq=cfg["project"]["freq"])
    t = np.arange(n, dtype=float)
    all_channels = list(cfg["channels"]["all_media"])
    ch_cfg = dgp["channel_params"]

    holidays = _holiday_indicators(dates)

    # Macro covariates: category Google Trends & Consumer Confidence
    google_trends = (
        0.65 * np.sin(2 * np.pi * t / 52.18 - 0.6)
        + 0.35 * np.cos(2 * np.pi * t / 26.09)
        + 0.50 * holidays["bfcm"].to_numpy()
        + 0.40 * holidays["christmas"].to_numpy()
        + 0.004 * t
        + rng.normal(0.0, 0.35, size=n)
    )
    google_trends = (google_trends - google_trends.mean()) / google_trends.std()

    # Smooth AR(1) macro consumer confidence
    cc = np.zeros(n)
    for i in range(1, n):
        cc[i] = 0.88 * cc[i - 1] + rng.normal(0.0, 0.35)
    cc = (cc - cc.mean()) / cc.std()

    # Simulate planned national spends (before geo-holdout blackout)
    planned_spends = _simulate_channel_spends(n, t, holidays, google_trends, ch_cfg, rng)

    # Geo shares & holdout experiment config
    geo_shares: dict[str, float] = cfg["geo"]["shares"]
    geo_names = list(geo_shares.keys())
    share_sum = sum(geo_shares.values())
    geo_shares = {g: v / share_sum for g, v in geo_shares.items()}

    holdout_cfg = cfg["geo"]["holdout"]
    ho_channel = holdout_cfg["channel"]
    ho_treated = set(holdout_cfg["treated_geos"])
    ho_start = int(holdout_cfg["start_week_idx"])
    ho_end = ho_start + int(holdout_cfg["n_weeks"])
    ho_mult = float(holdout_cfg["spend_multiplier"])

    # Common stochastic trend + seasonality + macro + ARMA(1,1) error
    rw_level = np.cumsum(rng.normal(0.0, dgp["level_rw_sigma"], size=n))
    rw_level -= rw_level[0]
    trend = dgp["base_log_revenue"] + dgp["trend_slope_per_week"] * t + rw_level
    seasonality = (
        dgp["seasonality_amp_1"] * np.sin(2 * np.pi * t / 52.18 - 1.1)
        + dgp["seasonality_amp_2"] * np.cos(4 * np.pi * t / 52.18 + 0.3)
    )
    holiday_effect = np.zeros(n)
    for h_col, h_beta in dgp["holiday_boosts"].items():
        holiday_effect += h_beta * holidays[h_col].to_numpy()

    macro_effect = (
        dgp["macro_coefs"]["google_trends_index"] * google_trends
        + dgp["macro_coefs"]["consumer_confidence_z"] * cc
    )
    arma_u = _simulate_arma11_noise(n, dgp["arma_ar"], dgp["arma_ma"], dgp["noise_sigma"], rng)

    log_baseline_nat = trend + seasonality + holiday_effect + macro_effect + arma_u

    # Build geo-level panel with real causal media effects (so geo-holdout blackout propagates
    # faithfully through geometric adstock + Hill saturation in treated DMAs!)
    panel_rows: list[dict[str, Any]] = []
    # Store geo spend & counterfactuals to aggregate exact national ground truth
    actual_geo_spend = {ch: np.zeros((len(geo_names), n)) for ch in all_channels}
    planned_geo_spend = {ch: np.zeros((len(geo_names), n)) for ch in all_channels}
    geo_log_media_actual = {ch: np.zeros((len(geo_names), n)) for ch in all_channels}
    geo_log_media_planned = {ch: np.zeros((len(geo_names), n)) for ch in all_channels}
    geo_rev_actual = np.zeros((len(geo_names), n))
    geo_rev_planned = np.zeros((len(geo_names), n))
    geo_rev_no_ch = {ch: np.zeros((len(geo_names), n)) for ch in all_channels}

    for g_idx, geo in enumerate(geo_names):
        w = geo_shares[geo]
        # Small persistent geo multiplier + small idiosyncratic weekly error (keeps SUTVA clean)
        geo_noise = rng.normal(0.0, 0.018, size=n)
        geo_base_log = log_baseline_nat + np.log(w) + geo_noise

        total_media_act = np.zeros(n)
        total_media_plan = np.zeros(n)
        for ch in all_channels:
            p = ch_cfg[ch]
            # Mild local spend execution jitter (+/-6%)
            jitter = np.clip(rng.normal(1.0, 0.06, size=n), 0.78, 1.22)
            s_plan = planned_spends[ch] * w * jitter
            s_act = s_plan.copy()
            if ch == ho_channel and geo in ho_treated:
                s_act[ho_start:ho_end] *= ho_mult
            planned_geo_spend[ch][g_idx] = s_plan
            actual_geo_spend[ch][g_idx] = s_act

            # Geo Hill K scales proportionally with geo revenue share w!
            ad_act = geometric_adstock(s_act, p["adstock_theta"])
            ad_plan = geometric_adstock(s_plan, p["adstock_theta"])
            lm_act = p["beta"] * hill_saturation(ad_act, p["hill_k"] * w, p["hill_s"])
            lm_plan = p["beta"] * hill_saturation(ad_plan, p["hill_k"] * w, p["hill_s"])
            geo_log_media_actual[ch][g_idx] = lm_act
            geo_log_media_planned[ch][g_idx] = lm_plan
            total_media_act += lm_act
            total_media_plan += lm_plan

        rev_act = np.exp(geo_base_log + total_media_act)
        rev_plan = np.exp(geo_base_log + total_media_plan)
        geo_rev_actual[g_idx] = rev_act
        geo_rev_planned[g_idx] = rev_plan
        for ch in all_channels:
            geo_rev_no_ch[ch][g_idx] = np.exp(geo_base_log + total_media_act - geo_log_media_actual[ch][g_idx])

    # Average order value fluctuates around ~$95
    aov_week = 95.0 + 4.0 * holidays["bfcm"].to_numpy() + rng.normal(0.0, 1.8, size=n)
    aov_week = np.clip(aov_week, 82.0, 115.0)

    # New-customer revenue share weights (upper funnel channels drive higher share of new customers)
    nc_shares = cfg["optimization"]["new_customer_revenue_share"]

    # Last-click attribution distortion weights (captures the business story realistically:
    # Email ~2% of touchpoints/spend yet ~30% of last-click conversions; Paid Search overcredited;
    # CTV massively undercredited because upper-funnel video rarely wins the final click!)
    last_click_weights = {
        "email": 0.30,
        "paid_search": 0.39,
        "paid_social": 0.17,
        "display": 0.08,
        "ctv": 0.055,
        "radio_decoy": 0.005,
    }

    for g_idx, geo in enumerate(geo_names):
        w = geo_shares[geo]
        is_treated = int(geo in ho_treated)
        for i in range(n):
            rev = float(geo_rev_actual[g_idx, i])
            aov = float(aov_week[i])
            conv = max(1, int(round(rev / aov)))
            # Organic sessions correlate with brand trend, google_trends & holiday surge
            org_sessions = int(
                round(
                    w
                    * 18500.0
                    * np.exp(0.0012 * i + 0.12 * google_trends[i] + 0.10 * holidays["bfcm"].iloc[i])
                    * np.clip(rng.normal(1.0, 0.05), 0.85, 1.15)
                )
            )

            # New-customer revenue = organic new + incremental media new
            base_nc_rev = 0.28 * float(geo_rev_actual[g_idx, i] - sum(geo_rev_actual[g_idx, i] - geo_rev_no_ch[c][g_idx, i] for c in all_channels))
            media_nc_rev = sum(
                nc_shares[c] * max(0.0, float(geo_rev_actual[g_idx, i] - geo_rev_no_ch[c][g_idx, i]))
                for c in all_channels
            )
            nc_rev = float(np.clip(base_nc_rev + media_nc_rev, 0.0, rev))

            row: dict[str, Any] = {
                "date": dates[i].strftime("%Y-%m-%d"),
                "week_idx": i,
                "geo": geo,
                "geo_share": round(w, 4),
                "revenue": round(rev, 2),
                "log_revenue": float(np.log(rev)),
                "conversions": conv,
                "aov": round(aov, 2),
                "organic_sessions": org_sessions,
                "new_customer_revenue": round(nc_rev, 2),
                "google_trends_index": round(float(google_trends[i]), 4),
                "consumer_confidence_z": round(float(cc[i]), 4),
                "is_holdout_week": int(ho_start <= i < ho_end),
                "is_treated_geo": is_treated,
                "is_holdout_cell": int(is_treated and (ho_start <= i < ho_end)),
            }
            for h_col in holidays.columns:
                row[h_col] = float(holidays[h_col].iloc[i])

            # Compute noisy last-click weights modulated slightly by spend ratio
            lc_raw = {}
            for ch in all_channels:
                spend = float(actual_geo_spend[ch][g_idx, i])
                p = ch_cfg[ch]
                # Realistic CPM variation (+/-8%)
                cpm = p["cpm_usd"] * float(np.clip(rng.normal(1.0, 0.08), 0.75, 1.30))
                impressions = int(round((spend / cpm) * 1000.0)) if spend > 0 else 0
                ctr = p["ctr"] * float(np.clip(rng.normal(1.0, 0.07), 0.7, 1.3))
                clicks = min(impressions, int(round(impressions * ctr))) if impressions > 0 else 0

                row[f"spend_{ch}"] = round(spend, 2)
                row[f"impressions_{ch}"] = impressions
                row[f"clicks_{ch}"] = clicks

                rel_spend = spend / max(p["mean_weekly_spend"] * w, 1.0)
                # Email stays sticky even when spend barely fluctuates (classic last-click flaw)
                lc_raw[ch] = last_click_weights[ch] * (0.65 + 0.35 * np.sqrt(max(rel_spend, 0.0)))

            lc_sum = sum(lc_raw.values())
            for ch in all_channels:
                share = lc_raw[ch] / lc_sum if lc_sum > 0 else 0.0
                row[f"last_click_conversions_{ch}"] = round(conv * share, 2)
                row[f"last_click_revenue_{ch}"] = round(rev * share, 2)

            panel_rows.append(row)

    geo_df = pd.DataFrame(panel_rows)

    # Inject 3 realistic raw tracking anomalies so src/data/validator.py proves its worth!
    # Anomaly 1: Display pixel tag outage -> CPM spike (~6.7x median)
    mask1 = (geo_df["week_idx"] == 37) & (geo_df["geo"] == "West_Coast")
    geo_df.loc[mask1, "impressions_display"] = (geo_df.loc[mask1, "impressions_display"] * 0.15).astype(int)
    geo_df.loc[mask1, "clicks_display"] = np.minimum(
        geo_df.loc[mask1, "clicks_display"], geo_df.loc[mask1, "impressions_display"]
    )
    # Anomaly 2: Paid social duplicate bot-crawl impressions -> CPM crash (~0.18x median)
    mask2 = (geo_df["week_idx"] == 82) & (geo_df["geo"] == "Northeast")
    geo_df.loc[mask2, "impressions_paid_social"] = (geo_df.loc[mask2, "impressions_paid_social"] * 5.5).astype(int)
    # Anomaly 3: Click counter desync -> clicks > impressions
    mask3 = (geo_df["week_idx"] == 109) & (geo_df["geo"] == "Texas")
    geo_df.loc[mask3, "clicks_display"] = geo_df.loc[mask3, "impressions_display"] + 250

    # Aggregate national weekly table (note: national log_revenue = log(sum rev))
    sum_cols = (
        ["revenue", "conversions", "organic_sessions", "new_customer_revenue"]
        + [f"spend_{c}" for c in all_channels]
        + [f"impressions_{c}" for c in all_channels]
        + [f"clicks_{c}" for c in all_channels]
        + [f"last_click_conversions_{c}" for c in all_channels]
        + [f"last_click_revenue_{c}" for c in all_channels]
    )
    agg_dict: dict[str, str] = {col: "sum" for col in sum_cols}
    agg_dict.update(
        {
            "date": "first",
            "google_trends_index": "mean",
            "consumer_confidence_z": "mean",
            "aov": "mean",
            "is_holdout_week": "max",
            **{h_col: "first" for h_col in holidays.columns},
        }
    )
    nat_df = geo_df.groupby("week_idx", as_index=False).agg(agg_dict)
    nat_df["log_revenue"] = np.log(nat_df["revenue"].to_numpy(dtype=float))
    nat_df["aov"] = (nat_df["revenue"] / nat_df["conversions"]).round(2)

    # Channel taxonomy table
    taxonomy = pd.DataFrame(
        [
            {"channel": "paid_search", "category": "paid", "funnel_stage": "lower", "expected_carryover": "short", "last_click_bias": "severe_overcredit_cannibalization"},
            {"channel": "ctv", "category": "paid", "funnel_stage": "upper", "expected_carryover": "long", "last_click_bias": "severe_undercredit_view_through"},
            {"channel": "paid_social", "category": "paid", "funnel_stage": "mid", "expected_carryover": "medium", "last_click_bias": "moderate_undercredit"},
            {"channel": "display", "category": "paid", "funnel_stage": "upper_mid", "expected_carryover": "short", "last_click_bias": "slight_undercredit"},
            {"channel": "email", "category": "owned", "funnel_stage": "bottom_crm", "expected_carryover": "very_short", "last_click_bias": "extreme_overcredit_warm_buyers"},
            {"channel": "radio_decoy", "category": "decoy_test", "funnel_stage": "offline", "expected_carryover": "short", "last_click_bias": "none_zero_true_effect"},
        ]
    )

    # Ground truth metrics (separate JSON file; NEVER read during model training!)
    nat_rev_actual = geo_rev_actual.sum(axis=0)
    nat_rev_planned = geo_rev_planned.sum(axis=0)
    nat_rev_no_ch = {ch: geo_rev_no_ch[ch].sum(axis=0) for ch in all_channels}

    # Exact train window excludes final quarter
    n_test = int(cfg["project"]["final_quarter_weeks"])
    train_end = n - n_test

    true_channel_summary: dict[str, dict[str, float]] = {}
    for ch in all_channels:
        p = ch_cfg[ch]
        total_lift_all = float(np.sum(nat_rev_actual - nat_rev_no_ch[ch]))
        total_spend_all = float(actual_geo_spend[ch].sum())
        total_lift_train = float(np.sum(nat_rev_actual[:train_end] - nat_rev_no_ch[ch][:train_end]))
        total_spend_train = float(actual_geo_spend[ch][:, :train_end].sum())
        lc_rev_all = float(nat_df[f"last_click_revenue_{ch}"].sum())
        # Marginal ROI at average train weekly spend using exact analytical derivative
        mean_w_spend = float(actual_geo_spend[ch][:, :train_end].sum(axis=0).mean())
        mean_rev = float(nat_rev_actual[:train_end].mean())
        k_val, s_val = p["hill_k"], p["hill_s"]
        r_s = (mean_w_spend / k_val) ** s_val
        dh_da = s_val * r_s / (mean_w_spend * (1.0 + r_s) ** 2)
        mroi = mean_rev * p["beta"] * dh_da
        true_channel_summary[ch] = {
            "adstock_theta": p["adstock_theta"],
            "hill_k": p["hill_k"],
            "hill_s": p["hill_s"],
            "beta": p["beta"],
            "total_spend_all": round(total_spend_all, 2),
            "total_incremental_rev_all": round(total_lift_all, 2),
            "true_roi_all": round(total_lift_all / max(total_spend_all, 1.0), 4),
            "total_spend_train": round(total_spend_train, 2),
            "total_incremental_rev_train": round(total_lift_train, 2),
            "true_roi_train": round(total_lift_train / max(total_spend_train, 1.0), 4),
            "true_marginal_roi_at_mean_spend": round(float(mroi), 4),
            "last_click_rev_all": round(lc_rev_all, 2),
            "last_click_share": round(lc_rev_all / float(nat_df["revenue"].sum()), 4),
            "spend_share": round(total_spend_all / float(sum(actual_geo_spend[c].sum() for c in all_channels)), 4),
        }

    # Exact geo-holdout causal ground truth (treated DMAs actual minus counterfactual with planned CTV)
    treated_indices = [geo_names.index(g) for g in geo_names if g in ho_treated]
    true_holdout_loss_treated = float(
        np.sum(
            geo_rev_planned[treated_indices, ho_start:ho_end]
            - geo_rev_actual[treated_indices, ho_start:ho_end]
        )
    )
    true_holdout_ctv_spend_saved = float(
        np.sum(
            planned_geo_spend[ho_channel][treated_indices, ho_start:ho_end]
            - actual_geo_spend[ho_channel][treated_indices, ho_start:ho_end]
        )
    )
    # Include mild 4-week post-holdout carryover tail in national difference too
    true_holdout_nat_diff_4w = float(np.sum(nat_rev_planned[ho_start:ho_end] - nat_rev_actual[ho_start:ho_end]))

    ground_truth = {
        "seed": cfg["project"]["seed"],
        "n_weeks": n,
        "train_end_week_idx": train_end - 1,
        "final_quarter_start_week_idx": train_end,
        "arma_ar": dgp["arma_ar"],
        "arma_ma": dgp["arma_ma"],
        "noise_sigma": dgp["noise_sigma"],
        "channels": true_channel_summary,
        "nat_baseline_log_revenue_mean": float(np.mean(log_baseline_nat)),
        "nat_total_revenue_all": float(np.sum(nat_rev_actual)),
        "nat_total_revenue_train": float(np.sum(nat_rev_actual[:train_end])),
        "nat_baseline_rev_all": float(np.sum(np.exp(log_baseline_nat))),
        "nat_no_ch_rev_weekly": {ch: [round(float(x), 2) for x in nat_rev_no_ch[ch]] for ch in all_channels},
        "nat_actual_rev_weekly": [round(float(x), 2) for x in nat_rev_actual],
        "geo_holdout": {
            "channel": ho_channel,
            "treated_geos": sorted(list(ho_treated)),
            "start_week_idx": ho_start,
            "end_week_idx_excl": ho_end,
            "true_treated_rev_loss_4w": round(true_holdout_loss_treated, 2),
            "true_treated_ctv_spend_saved_4w": round(true_holdout_ctv_spend_saved, 2),
            "true_nat_rev_diff_4w": round(true_holdout_nat_diff_4w, 2),
            "true_holdout_implied_iroid": round(
                true_holdout_loss_treated / max(true_holdout_ctv_spend_saved, 1.0), 4
            ),
        },
        "injected_anomalies": [
            {"week_idx": 37, "geo": "West_Coast", "type": "cpm_spike_display"},
            {"week_idx": 82, "geo": "Northeast", "type": "cpm_drop_paid_social"},
            {"week_idx": 109, "geo": "Texas", "type": "clicks_gt_impressions_display"},
        ],
    }

    if write_files:
        dirs = ensure_project_dirs()
        geo_df.to_csv(dirs["data_raw"] / "geo_weekly_panel.csv", index=False)
        nat_df.to_csv(dirs["data_raw"] / "national_weekly.csv", index=False)
        taxonomy.to_csv(dirs["data_raw"] / "channel_taxonomy.csv", index=False)
        with (dirs["data_raw"] / "ground_truth.json").open("w", encoding="utf-8") as fh:
            json.dump(ground_truth, fh, indent=2)

    return {
        "geo_df": geo_df,
        "nat_df": nat_df,
        "taxonomy": taxonomy,
        "ground_truth": ground_truth,
    }


if __name__ == "__main__":
    result = generate_dataset()
    gt = result["ground_truth"]
    print(f"Generated {len(result['nat_df'])} national weeks x {result['geo_df']['geo'].nunique()} geos "
          f"({len(result['geo_df'])} rows).")
    print(f"Total revenue (3 yrs): ${gt['nat_total_revenue_all']:,.0f}")
    print("\nGround-truth channel economics:")
    for ch, stats in gt["channels"].items():
        print(
            f"  {ch:12s} | Spend: ${stats['total_spend_all']/3:>10,.0f}/yr "
            f"| True ROI: {stats['true_roi_all']:.2f}x "
            f"| mROI: {stats['true_marginal_roi_at_mean_spend']:.2f}x "
            f"| LastClick%: {100*stats['last_click_share']:5.1f}%"
        )
    print("\nGeo holdout (4w CTV blackout):")
    print(f"  True rev loss: ${gt['geo_holdout']['true_treated_rev_loss_4w']:,.0f} "
          f"on ${gt['geo_holdout']['true_treated_ctv_spend_saved_4w']:,.0f} saved "
          f"(iROI = {gt['geo_holdout']['true_holdout_implied_iroid']:.2f}x)")
