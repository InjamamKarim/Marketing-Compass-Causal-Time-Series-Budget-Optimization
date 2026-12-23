"""Generate all 6 Marketing Compass Jupyter notebooks cleanly using nbformat.

Each notebook combines senior-DS narrative markdown with live code importing src/
and reading single-source-of-truth outputs from reports/results_summary.json.
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_DIR = REPO_ROOT / "notebooks"


def _md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def _code(code: str):
    return nbf.v4.new_code_cell(code.strip() + "\n")


def _setup_cell() -> str:
    return """
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, display

REPO_ROOT = Path.cwd().resolve()
if not (REPO_ROOT / "src").exists():
    REPO_ROOT = REPO_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

with open(REPO_ROOT / "reports" / "results_summary.json", "r", encoding="utf-8") as fh:
    RESULTS = json.load(fh)

nat_df = pd.read_csv(REPO_ROOT / "data" / "processed" / "national_weekly_clean.csv")
geo_df = pd.read_csv(REPO_ROOT / "data" / "processed" / "geo_weekly_panel_clean.csv")
taxonomy_df = pd.read_csv(REPO_ROOT / "data" / "raw" / "channel_taxonomy.csv")
""".strip()


def build_all() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)

    # 1. EDA & Audit
    nb1 = nbf.v4.new_notebook(cells=[
        _md("""
# 01 — Business Framing, Data Audit, EDA & Stationarity

**Project:** The Marketing Compass — Causal Time Series & Budget Optimization  
**Business question:** A DTC brand spends ~$4M/year on paid media and relies on last-click attribution claiming *"email is ~2% of spend/touchpoints yet ~30% of conversions."* Which channels actually drive **incremental** revenue, and how should we reallocate budget?

> **Dataset note:** Synthetic ground-truth DTC benchmark (10 DMAs × 156 weeks = 1,560 rows) simulating a $4M/yr paid media brand with known geometric adstock + Hill saturation + ARMA(1,1) noise + a 4-week geo-holdout CTV blackout. Zero paid APIs or client PII.
"""),
        _code(_setup_cell()),
        _md("## 1. Automated Data Audit & Remediation Log\nOur validator checks schema completeness, geo × week coverage, channel taxonomy, non-negativity, binary holiday flags, CPM consistency bounds, and funnel monotonicity (`clicks <= impressions`)."),
        _code("""
audit = RESULTS["audit_report"]
print("Audit status:", audit["status"])
display(pd.DataFrame(audit["findings"]))
print("\\nRemediated tracking anomalies:")
display(pd.DataFrame(audit["remediation_log"]))
"""),
        _md("## 2. Channel Taxonomy & Spend Summary"),
        _code("""
display(taxonomy_df)
lc_df = pd.read_csv(REPO_ROOT / "reports" / "last_click_baseline.csv")
display(lc_df.round(4))
"""),
        _md("## 3. Weekly Revenue, Holdout Windows & Cross-Correlation (Adstock Intuition)\nNotice how **CTV** retains correlation with revenue across multiple lagged weeks (slow geometric carryover), whereas **Paid Search** peaks sharply at lag 0 (intent capture / confounding)."),
        _code("""
display(Image(filename=str(REPO_ROOT / "docs" / "figures" / "01_eda_spend_vs_revenue_ccf.png")))
"""),
        _md("## 4. Stationarity Battery (ADF + KPSS)\nWe test both levels and first differences across revenue, `log(revenue)`, and every channel spend series on the training period only (no test-quarter peeking)."),
        _code("""
display(pd.DataFrame(RESULTS["stationarity"]))
"""),
    ])

    # 2. Baselines
    nb2 = nbf.v4.new_notebook(cells=[
        _md("""
# 02 — Baselines & The "Spurious Precision" Trap

Every senior time series benchmark starts with transparent baselines:
1. **Last-Click Attribution** (business status quo — overcredits Email & Paid Search, starves upper-funnel CTV).
2. **Seasonal Naive** (last-year same week — benchmark for MASE and Diebold–Mariano tests).
3. **Naive OLS** (fits transformed media spend while *ignoring residual autocorrelation* — classic **spurious precision** trap!).
"""),
        _code(_setup_cell()),
        _md("## 1. Last-Click Attribution vs. True Causal Incrementality"),
        _code("""
roi_df = pd.read_csv(REPO_ROOT / "reports" / "channel_roi_shapley.csv")
display(roi_df[["channel", "spend_usd", "last_click_share_pct", "est_lift_share_pct", "est_roi", "true_roi"]])
display(Image(filename=str(REPO_ROOT / "docs" / "figures" / "02_last_click_vs_true_vs_bsts.png")))
"""),
        _md("## 2. Naive OLS vs. Seasonal Naive (Backtest & Residual Diagnostics)\nNaive OLS residuals exhibit strong serial autocorrelation (low Durbin–Watson, tiny Ljung–Box p-value), making standard errors artificially narrow and inflating false confidence."),
        _code("""
cv_df = pd.read_csv(REPO_ROOT / "reports" / "cv_summary.csv")
display(cv_df[cv_df["model"].isin(["seasonal_naive", "naive_ols", "prais_winsten_ar1", "arma_error_gls", "bsts_causal_impact"])])
print("Residual diagnostics (Naive OLS vs Prais-Winsten vs ARMA vs BSTS):")
display(pd.DataFrame(RESULTS["residual_diagnostics"]).T)
"""),
    ])

    # 3. Statistical Models
    nb3 = nbf.v4.new_notebook(cells=[
        _md("""
# 03 — Statistical Models: Prais–Winsten, ARMA(1,1) GLS, VARX & Exact BSTS

Method-by-method progression:
- **03 AR — Prais–Winsten FGLS**: Pedagogic AR(1) error correction preserving observation 1.
- **04 MA — ARMA(1,1) Error Regression (`SARIMAX`)**: Captures short-run shock hangover; verifies **AR stationarity** & **MA invertibility** (`|roots| > 1`).
- **07 VAR — VARX + Granger Causality + Orthogonalized IRFs**: Tests whether spend Granger-causes revenue (and checks reverse causality from demand -> spend!) and empirically traces adstock decay.
- **09 State Space (Star) — Exact BSTS**: Local linear trend + stochastic Fourier seasonality + **spike-and-slab Zellner's g-prior** regression via exact **Durbin–Koopman (2002)** simulation smoother!
"""),
        _code(_setup_cell()),
        _md("## 1. Learned Train-Only Adstock & Hill Saturation Parameters"),
        _code("""
display(pd.read_csv(REPO_ROOT / "reports" / "learned_adstock_hill.csv"))
"""),
        _md("## 2. Spurious Precision Fix & ARMA(1,1) Characteristic Roots"),
        _code("""
print("ARMA(1,1) Diagnostics:", json.dumps(RESULTS["arma_diagnostics"], indent=2))
display(Image(filename=str(REPO_ROOT / "docs" / "figures" / "03_spurious_precision_and_arma_roots.png")))
"""),
        _md("## 3. VAR Granger Causality & Empirical IRF Adstock Curves"),
        _code("""
display(pd.DataFrame(RESULTS["var_granger_irf"]["granger_table"]))
display(Image(filename=str(REPO_ROOT / "docs" / "figures" / "04_var_irf_adstock.png")))
"""),
        _md("## 4. Exact BSTS Convergence (R-hat & ESS), Decomposition & Spike-and-Slab PIP"),
        _code("""
diag = RESULTS["bsts_mcmc_diagnostics"]
print(f"Chains={diag['n_chains']}, Total draws={diag['total_draws']}, max R-hat={diag['max_rhat']}, min ESS={diag['min_ess']}")
display(pd.DataFrame({"rhat": diag["rhat"], "ess": diag["ess"]}))
display(Image(filename=str(REPO_ROOT / "docs" / "figures" / "05_bsts_decomposition_and_ppc.png")))
"""),
    ])

    # 4. ML Challenger
    nb4 = nbf.v4.new_notebook(cells=[
        _md("""
# 04 — ML Challenger: Histogram Gradient Boosting

As a disciplined senior data scientist, we always benchmark statistical models against a regularized ML challenger (`HistGradientBoostingRegressor` with direct quantile models for 80/90/95% intervals) on the **exact same rolling-origin CV folds**.

**Why tree ML struggles in MMM / causal time series:**
- Piecewise-constant step functions cannot smoothly extrapolate trend or Hill saturation curves beyond training spend.
- Direct quantile trees yield wider or miscalibrated intervals on small weekly datasets (~140 rows).
- No native generative counterfactual posterior for `do(spend_ctv = 0)` interventions.
"""),
        _code(_setup_cell()),
        _md("## Honest CV & Final-Quarter Comparison"),
        _code("""
cv_df = pd.read_csv(REPO_ROOT / "reports" / "cv_summary.csv").sort_values("crps")
test_df = pd.read_csv(REPO_ROOT / "reports" / "test_summary.csv").sort_values("crps")
print("Rolling-Origin CV (4 folds, purge gap = 4 weeks):")
display(cv_df)
print("\\nOne-Shot Final Quarter Test (13 untouched weeks):")
display(test_df)
print("\\nDiebold-Mariano (HLN) vs BSTS on CV:")
display(pd.DataFrame(RESULTS["dm_vs_bsts_cv"]))
"""),
    ])

    # 5. Backtest & Optimizer
    nb5 = nbf.v4.new_notebook(cells=[
        _md("""
# 05 — Rolling-Origin Backtest, One-Shot Q4 Test & Posterior Budget Optimization

Validation design:
- **4 expanding folds**, **forecast horizon = 4 weeks**, **purge gap = 4 weeks** (strictly verified by `tests/test_leakage.py`).
- **One-shot final quarter test** (13 weeks strictly untouched during adstock/Hill tuning and model selection).
- **Concave posterior-averaged budget optimizer** maximizing `E_posterior[Revenue(b)]` subject to fixed $4M budget and historical spend guardrails.
"""),
        _code(_setup_cell()),
        _md("## 1. Final-Quarter Forecast & CV CRPS Ranking"),
        _code("""
display(Image(filename=str(REPO_ROOT / "docs" / "figures" / "06_backtest_and_q4_forecast.png")))
print("One-shot Q4 DM tests vs BSTS:")
display(pd.DataFrame(RESULTS["dm_vs_bsts_test"]))
"""),
        _md("## 2. Exact Shapley Revenue Waterfall & Channel ROI Table"),
        _code("""
display(Image(filename=str(REPO_ROOT / "docs" / "infographic_where_money_went.png")))
print("Shapley exact additivity error ($):", RESULTS["shapley_attribution"]["additivity_error_usd"])
display(pd.read_csv(REPO_ROOT / "reports" / "channel_roi_shapley.csv"))
"""),
        _md("## 3. Posterior Budget Optimization & Scenario Simulator"),
        _code("""
sc_rows = []
for name, sc in RESULTS["budget_scenarios"].items():
    row = {
        "scenario": name,
        "total_budget_M": round(sc["total_annual_budget"] / 1e6, 2),
        "ctv_M": round(sc["annual_spend"]["ctv"] / 1e6, 2),
        "paid_search_M": round(sc["annual_spend"]["paid_search"] / 1e6, 2),
        "paid_social_M": round(sc["annual_spend"]["paid_social"] / 1e6, 2),
        "display_M": round(sc["annual_spend"]["display"] / 1e6, 2),
        "annual_rev_delta_K": round(sc["annual_rev_delta_usd"] / 1e3, 1),
        "new_cust_lift_pct": sc["new_customer_rev_lift_pct"],
        "prob_beats_sq_pct": sc["prob_beats_status_quo_pct"],
    }
    sc_rows.append(row)
display(pd.DataFrame(sc_rows))
"""),
    ])

    # 6. Causal Diagnostics & Monitoring
    nb6 = nbf.v4.new_notebook(cells=[
        _md("""
# 06 — Causal Diagnostics, Geo-Holdout, Prior Sensitivity & Drift Monitoring

Recruiters with PhDs look for **falsification tests**, not just R²:
1. **Placebo-in-time tests**: 3 fake intervention dates inside the clean pre-period — 95% CIs should cover 0.
2. **4-week Geo-Holdout CausalImpact**: Synthetic-control BSTS across 3 treated DMAs (CTV blackout) vs. 7 control DMAs, validated against ground truth and Difference-in-Differences.
3. **Placebo-in-space test**: Assign each control DMA as fake treated; real treated group should sit in the extreme tail.
4. **Bayesian prior sensitivity**: Stability across prior inclusion probabilities (`pip`), Zellner's `g`, and state innovation scales.
5. **Production monitoring**: PSI spend drift (Hill extrapolation guard), residual shift, and coverage breach alerts.
"""),
        _code(_setup_cell()),
        _md("## 1. Geo-Holdout & Placebo Tests (Time & Space)"),
        _code("""
gh = RESULTS["geo_holdout"]
print(f"Geo-holdout window: {gh['window_dates'][0]} to {gh['window_dates'][1]}")
print(f"Estimated CTV blackout rev loss: ${gh['est_treated_rev_loss_4w']:,.0f} "
      f"[${gh['est_loss_lower_95']:,.0f}, ${gh['est_loss_upper_95']:,.0f}] "
      f"| True: ${gh['true_treated_rev_loss_4w']:,.0f} | DiD check: ${gh['did_rev_loss_4w']:,.0f}")
print(f"Holdout iROI: {gh['est_holdout_iroi']:.2f}x | Placebo-in-space rank p-value: {gh['placebo_space_rank_pvalue']:.4f}")
display(pd.DataFrame(RESULTS["placebo_in_time"]))
display(Image(filename=str(REPO_ROOT / "docs" / "figures" / "07_geo_holdout_and_placebos.png")))
"""),
        _md("## 2. Prior Sensitivity & Hill Curve Optimization"),
        _code("""
display(pd.DataFrame(RESULTS["prior_sensitivity"]).head(16))
display(Image(filename=str(REPO_ROOT / "docs" / "figures" / "08_prior_sensitivity_and_optimizer.png")))
"""),
        _md("## 3. Posterior Predictive Check (PPC) & Drift Monitoring"),
        _code("""
print("PPC Bayesian p-values:")
display(pd.DataFrame(RESULTS["ppc"]))
mon = RESULTS["monitoring"]
print("\\nRetrain triggered:", mon["retrain_triggered"], "->", mon["recommended_action"])
display(pd.DataFrame(mon["channel_spend_drift"]))
print("Residual monitor:", mon["residual_monitor"])
print("Coverage monitor:", mon["coverage_monitor"])
"""),
    ])

    notebooks = {
        "01_eda.ipynb": nb1,
        "02_baselines.ipynb": nb2,
        "03_statistical_models.ipynb": nb3,
        "04_ml_challenger.ipynb": nb4,
        "05_backtest.ipynb": nb5,
        "06_diagnostics.ipynb": nb6,
    }
    for fname, nb in notebooks.items():
        nb.metadata["kernelspec"] = {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        }
        path = NB_DIR / fname
        nbf.write(nb, path)
        print(f"Wrote {path}")


if __name__ == "__main__":
    build_all()
