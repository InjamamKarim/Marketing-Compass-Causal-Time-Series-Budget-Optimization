"""End-to-end reproducible pipeline orchestrator for The Marketing Compass.

Usage:
    python -m src.pipeline
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import ensure_project_dirs, load_config
from src.data.generator import generate_dataset
from src.data.loaders import load_ground_truth, load_raw_data
from src.data.validator import audit_and_remediate
from src.evaluation.attribution import compute_exact_shapley_attribution
from src.evaluation.backtest import run_rolling_cv_and_final_test
from src.evaluation.diagnostics import (
    run_geo_holdout_and_placebo_space,
    run_placebo_in_time,
    run_prior_sensitivity_analysis,
)
from src.evaluation.tests_stat import ljung_box_test, normality_and_cusum_test
from src.features.stationarity import run_stationarity_tests
from src.models.baselines import compute_last_click_summary
from src.models.varx import run_var_granger_and_irf
from src.monitoring.drift import monitor_production_health
from src.optimization.budget_optimizer import BudgetOptimizer
from src.viz.plots import (
    plot_architecture,
    plot_backtest_and_q4_forecast,
    plot_bsts_decomposition_and_ppc,
    plot_eda_and_ccf,
    plot_geo_holdout_and_placebos,
    plot_last_click_vs_bsts,
    plot_sensitivity_and_optimizer,
    plot_spurious_precision_and_roots,
    plot_var_irf,
    plot_where_money_went_infographic,
)


def run_pipeline(config_path: str | Path | None = None) -> dict[str, Any]:
    """Execute all 12 pipeline stages deterministically and save single-source-of-truth outputs."""
    cfg = load_config(config_path)
    dirs = ensure_project_dirs()
    all_channels = list(cfg["channels"]["all_media"])
    paid_channels = list(cfg["channels"]["paid"])
    control_cols = [
        "google_trends_index",
        "consumer_confidence_z",
        "bfcm",
        "christmas",
        "july4",
        "memorial_day",
        "labor_day",
        "back_to_school",
        "new_year",
    ]

    print("[1/9] Generating synthetic DTC ground-truth dataset & geo-holdout panel...")
    generate_dataset(cfg, write_files=True)
    geo_raw, _, taxonomy_df = load_raw_data()
    ground_truth = load_ground_truth()

    print("[2/9] Running automated data-quality audit & remediation...")
    geo_clean, nat_clean, audit_report = audit_and_remediate(
        geo_raw,
        taxonomy_df,
        channels=all_channels,
        cpm_lower_ratio=cfg["audit"]["cpm_lower_ratio"],
        cpm_upper_ratio=cfg["audit"]["cpm_upper_ratio"],
        write_outputs=True,
    )

    print("[3/9] Running ADF/KPSS stationarity battery & last-click baseline audit...")
    stat_cols = ["revenue", "log_revenue"] + [f"spend_{c}" for c in all_channels]
    train_end = len(nat_clean) - int(cfg["project"]["final_quarter_weeks"])
    stationarity_df = run_stationarity_tests(nat_clean.iloc[:train_end], stat_cols)
    stationarity_df.to_csv(dirs["data_processed"] / "stationarity_tests.csv", index=False)
    lc_summary_df = compute_last_click_summary(nat_clean.iloc[:train_end], all_channels)

    print("[4/9] Running leak-free rolling-origin CV (4 folds, purge gap=4w) + one-shot Q4 test...")
    bt = run_rolling_cv_and_final_test(nat_clean, cfg, all_channels, control_cols)
    tr_df = bt["train_df"]
    te_df = bt["test_df"]
    final_models = bt["final_models"]
    bsts_model = final_models["bsts_causal_impact"]
    ols_model = final_models["naive_ols"]
    pw_model = final_models["prais_winsten_ar1"]
    arma_model = final_models["arma_error_gls"]

    print("[5/9] Running residual diagnostics, AR/MA root checks, VAR Granger/IRF & PPC...")
    arma_diag = arma_model.get_arma_diagnostics()
    resid_diagnostics = {
        "naive_ols": {**ljung_box_test(ols_model.get_residuals()), **normality_and_cusum_test(ols_model.get_residuals())},
        "prais_winsten_ar1": {**ljung_box_test(pw_model.get_residuals()), **normality_and_cusum_test(pw_model.get_residuals())},
        "arma_error_gls": {**ljung_box_test(arma_model.get_residuals()), **normality_and_cusum_test(arma_model.get_residuals())},
        "bsts_causal_impact": {**ljung_box_test(bsts_model.get_residuals()), **normality_and_cusum_test(bsts_model.get_residuals())},
    }
    var_results = run_var_granger_and_irf(
        tr_df,
        channels=all_channels,
        maxlags=int(cfg["models"]["varx_maxlags"]),
        irf_horizon=int(cfg["models"]["varx_irf_horizon"]),
    )
    ppc = bsts_model.posterior_predictive_check(n_rep=400)

    print("[6/9] Computing exact Shapley waterfall attribution & ROI credible intervals...")
    shapley = compute_exact_shapley_attribution(
        bsts=bsts_model,
        transformer=bt["tfm_full_bsts"],
        df=tr_df,
        X_df=bt["X_tr_full_bsts"],
        channels=all_channels,
        ground_truth=ground_truth,
        n_draws_eval=600,
        seed=int(cfg["project"]["seed"]),
    )

    print("[7/9] Running placebo-in-time, geo-holdout CausalImpact, placebo-in-space & prior sensitivity...")
    placebo_time = run_placebo_in_time(tr_df, bt["X_tr_full_bsts"], cfg, horizon=4)
    geo_res = run_geo_holdout_and_placebo_space(geo_clean, cfg, ground_truth=ground_truth)
    prior_sens = run_prior_sensitivity_analysis(tr_df, bt["X_tr_full_bsts"], cfg)

    print("[8/9] Running posterior-averaged budget optimizer & drift monitor...")
    cur_weekly_spend = {ch: float(tr_df[f"spend_{ch}"].mean()) for ch in paid_channels}
    mean_weekly_rev = float(tr_df["revenue"].mean())
    optimizer = BudgetOptimizer(
        bsts=bsts_model,
        transformer=bt["tfm_full_bsts"],
        paid_channels=paid_channels,
        current_weekly_spend=cur_weekly_spend,
        mean_weekly_revenue=mean_weekly_rev,
        new_customer_shares=cfg["optimization"]["new_customer_revenue_share"],
        n_posterior_draws=int(cfg["optimization"]["n_posterior_draws"]),
        seed=int(cfg["project"]["seed"]),
    )
    scenarios = optimizer.run_scenarios(
        low_frac=float(cfg["optimization"]["guardrail_low_frac"]),
        high_frac=float(cfg["optimization"]["guardrail_high_frac"]),
        targeted_shift_frac=float(cfg["optimization"]["targeted_shift_frac"]),
    )

    bsts_test_pred = bt["test_preds"]["bsts_causal_impact"]
    recent_err = te_df["log_revenue"].to_numpy(dtype=float) - bsts_test_pred.mean
    monitoring = monitor_production_health(
        train_df=tr_df,
        recent_df=te_df,
        train_residuals=bsts_model.get_residuals(),
        recent_errors=recent_err,
        recent_lower_90=bsts_test_pred.lower_90,
        recent_upper_90=bsts_test_pred.upper_90,
        channels=all_channels,
    )

    # Compute headline CTV vs Paid Search ROI ratio directly from Shapley posterior estimates
    ch_map = {r["channel"]: r for r in shapley["channels"]}
    ctv_roi = ch_map["ctv"]["est_roi"]
    ps_roi = max(ch_map["paid_search"]["est_roi"], 1e-4)
    ctv_vs_ps_ratio = ctv_roi / ps_roi
    ctv_vs_ps_mroi_ratio = ch_map["ctv"]["est_mroi"] / max(ch_map["paid_search"]["est_mroi"], 1e-4)

    print("[9/9] Rendering publication figures, architecture diagram & executive infographic...")
    plot_architecture(dirs["docs"] / "architecture.png")
    plot_eda_and_ccf(nat_clean, all_channels, dirs["figures"] / "01_eda_spend_vs_revenue_ccf.png", train_end)
    plot_last_click_vs_bsts(shapley, dirs["figures"] / "02_last_click_vs_true_vs_bsts.png")
    plot_spurious_precision_and_roots(
        ols_model.get_residuals(),
        pw_model.get_residuals(),
        arma_model.get_residuals(),
        bsts_model.get_residuals(),
        ols_model.get_coefficients(),
        pw_model.get_coefficients(),
        arma_model.get_coefficients(),
        arma_diag,
        all_channels,
        dirs["figures"] / "03_spurious_precision_and_arma_roots.png",
    )
    plot_var_irf(var_results, dirs["figures"] / "04_var_irf_adstock.png")
    plot_bsts_decomposition_and_ppc(tr_df, bsts_model, ppc, all_channels, dirs["figures"] / "05_bsts_decomposition_and_ppc.png")
    plot_backtest_and_q4_forecast(te_df, bt["test_preds"], bt["cv_summary"], dirs["figures"] / "06_backtest_and_q4_forecast.png")
    plot_geo_holdout_and_placebos(geo_res, placebo_time, dirs["figures"] / "07_geo_holdout_and_placebos.png")
    plot_sensitivity_and_optimizer(
        prior_sens, bt["tfm_full_bsts"], scenarios, paid_channels, dirs["figures"] / "08_prior_sensitivity_and_optimizer.png"
    )
    plot_where_money_went_infographic(
        shapley, scenarios, geo_res, headline_ratio=ctv_vs_ps_ratio, out_path=dirs["docs"] / "infographic_where_money_went.png"
    )

    # Save tidy CSV tables for notebooks & transparency
    pd.DataFrame(bt["cv_summary"]).to_csv(dirs["reports"] / "cv_summary.csv", index=False)
    pd.DataFrame(bt["test_summary"]).to_csv(dirs["reports"] / "test_summary.csv", index=False)
    pd.DataFrame(shapley["channels"]).to_csv(dirs["reports"] / "channel_roi_shapley.csv", index=False)
    bt["tfm_full_bsts"].summary_table().to_csv(dirs["reports"] / "learned_adstock_hill.csv", index=False)
    pd.DataFrame(prior_sens).to_csv(dirs["reports"] / "prior_sensitivity.csv", index=False)
    lc_summary_df.to_csv(dirs["reports"] / "last_click_baseline.csv", index=False)

    # Single source of truth JSON (excluding large raw PPC draw arrays)
    ppc_compact = {k: v for k, v in ppc.items() if k != "y_rep_samples"}
    geo_compact = {k: v for k, v in geo_res.items() if k != "series"}

    summary: dict[str, Any] = {
        "project": cfg["project"],
        "audit_report": audit_report,
        "stationarity": stationarity_df.to_dict(orient="records"),
        "learned_transforms": bt["tfm_full_bsts"].summary_table().to_dict(orient="records"),
        "folds": bt["folds"],
        "cv_summary": bt["cv_summary"],
        "dm_vs_bsts_cv": bt["dm_vs_bsts_cv"],
        "test_summary": bt["test_summary"],
        "dm_vs_bsts_test": bt["dm_vs_bsts_test"],
        "residual_diagnostics": resid_diagnostics,
        "arma_diagnostics": arma_diag,
        "var_granger_irf": {
            "lag_order": var_results["lag_order"],
            "granger_table": var_results["granger_table"],
        },
        "bsts_mcmc_diagnostics": bsts_model.diagnostics_,
        "ppc": ppc_compact,
        "shapley_attribution": shapley,
        "headline_metrics": {
            "ctv_vs_paid_search_roi_ratio": round(float(ctv_vs_ps_ratio), 2),
            "ctv_vs_paid_search_mroi_ratio": round(float(ctv_vs_ps_mroi_ratio), 2),
            "email_last_click_share_pct": ch_map["email"]["last_click_share_pct"],
            "email_est_lift_share_pct": ch_map["email"]["est_lift_share_pct"],
            "radio_decoy_pip": ch_map["radio_decoy"]["pip"],
            "paid_search_pip": ch_map["paid_search"]["pip"],
            "ctv_pip": ch_map["ctv"]["pip"],
            "shift_20pct_annual_rev_delta_usd": scenarios["shift_20pct_search_to_ctv"]["annual_rev_delta_usd"],
            "shift_20pct_new_customer_lift_pct": scenarios["shift_20pct_search_to_ctv"]["new_customer_rev_lift_pct"],
            "optimal_annual_rev_delta_usd": scenarios["optimal_guardrails"]["annual_rev_delta_usd"],
            "optimal_new_customer_lift_pct": scenarios["optimal_guardrails"]["new_customer_rev_lift_pct"],
        },
        "placebo_in_time": placebo_time,
        "geo_holdout": geo_compact,
        "prior_sensitivity": prior_sens,
        "budget_scenarios": scenarios,
        "monitoring": monitoring,
        "ground_truth_geo_holdout": ground_truth["geo_holdout"],
    }

    with (dirs["reports"] / "results_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("Pipeline complete! Key results:")
    print(f"  Audit status: {audit_report['status']} ({len(audit_report['remediation_log'])} remediations)")
    print(f"  BSTS MCMC: max R-hat={bsts_model.diagnostics_['max_rhat']}, min ESS={bsts_model.diagnostics_['min_ess']}")
    print(f"  CTV ROI: {ch_map['ctv']['est_roi']:.2f}x (true {ch_map['ctv']['true_roi']:.2f}x) | "
          f"Paid Search ROI: {ch_map['paid_search']['est_roi']:.2f}x (true {ch_map['paid_search']['true_roi']:.2f}x)")
    print(f"  CTV / Search ROI ratio: {ctv_vs_ps_ratio:.2f}x (mROI ratio: {ctv_vs_ps_mroi_ratio:.2f}x)")
    print(f"  20% Search->CTV annual delta: ${scenarios['shift_20pct_search_to_ctv']['annual_rev_delta_usd']:+,.0f} "
          f"(new-cust lift: {scenarios['shift_20pct_search_to_ctv']['new_customer_rev_lift_pct']:+.2f}%)")
    print(f"  Geo holdout loss: est=${geo_res['est_treated_rev_loss_4w']:,.0f} vs true=${ground_truth['geo_holdout']['true_treated_rev_loss_4w']:,.0f} "
          f"(rank p={geo_res['placebo_space_rank_pvalue']:.3f})")
    return summary


if __name__ == "__main__":
    run_pipeline()
