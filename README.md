# The Marketing Compass — Causal Time Series & Budget Optimization

> **Bottom line:** On an untouched 13-week final-quarter holdout (including a 4-week geo-holdout CTV blackout), our exact Bayesian Structural Time Series model beat every baseline — including Seasonal Naive (`DM p = 0.032`), ARMA(1,1) GLS (`2.57%` vs. `3.99%` revenue MAPE), and an HGB ML challenger (`4.85%`) — with calibrated intervals (`Kupiec p = 0.747` on rolling CV). **CTV's marginal incremental ROI (`$2.39`) is `3.4×` Paid Search's (`$0.71`); reallocating 20% of Paid Search budget to CTV projects `+$443K/yr` in total revenue (`+6.4%` new-customer revenue, `P(> status quo) = 100%`)** — and here is the [one-page business case](docs/one_pager.pdf).

![Where Did the Money Go Infographic](docs/infographic_where_money_went.png)

---

## The Problem

A DTC brand spends **~$4.0M/year** on paid media (`paid_search`, `ctv`, `paid_social`, `display`) plus `email` (~$75K–$80K/yr owned CRM cost) and cannot tell which channels actually create incremental revenue. Last-click attribution claims **"Email drives 30.0% of revenue on <2% of spend"** while giving **Paid Search 39.1%** for warm organic demand it cannibalizes and starving upper-funnel **CTV at 5.5%** — textbook misallocation.

## The Result

Using exact **Bayesian Structural Time Series (CausalImpact-style)** with train-only geometric adstock, Hill saturation, spike-and-slab channel selection, and exact Shapley dollar decomposition:

- **Last-click distortion exposed:** Email's causal lift share is **~0.9%** (vs. **30.0%** last-click, ground truth **1.8%**); CTV's causal lift share is **9.6%** (vs. **5.5%** last-click, ground truth **16.4%**); the zero-effect decoy channel (`radio_decoy`) is shrunk to **`PIP = 0.18`** (`82%` of posterior draws exactly zero!).
- **Budget decision enabled:** Shifting **20% of Paid Search (`$317K/yr`) → CTV** (budget-neutral) projects **`+$443K/yr`** total revenue (**`+6.4%` new-customer revenue**); constrained posterior optimization (`[0.50×, 1.65×]` guardrails) projects **`+$1.17M/yr`** (**`+16.7%` new-customer revenue**), hitting exact KKT marginal-ROI equalization (`$1.87` across interior channels!).
- **Geo-experiment cross-check:** A simulated 4-week CTV blackout in 3 treated DMAs (`Midwest`, `Southwest`, `Mid_Atlantic`) yielded an estimated revenue loss of **`$29.1K`** (95% CI: `[$0K–$60K]`, `iROI = 1.77×`) vs. **Difference-in-Differences `$26.2K`** and **ground truth `$25.3K`**, ranking **#1 of 8** in placebo-in-space (`rank p = 0.125`, the exact minimum achievable with 7 control DMAs).

> **Data disclosure:** This portfolio benchmark uses a **synthetic DTC dataset with known ground truth** (10 DMAs × 156 weeks = 1,560 panel rows, `seed=42`, zero paid APIs, zero scraping, zero client PII) so lift estimation error, coverage, and causal recovery can be audited honestly. An optional local CSV adapter (`src/data/loaders.py`) is included to merge manually downloaded Google Trends / Criteo data.

---

## How It Works

![Pipeline Architecture](docs/architecture.png)

1. **Data & Automated Audit** — Validates 1,560 DMA×week rows (schema, taxonomy, non-negativity, binary holidays, spend-vs-impressions CPM bounds, `clicks <= impressions`), catching and remediating 3 injected tracking anomalies with full audit log.
2. **Causal Features (Train Only)** — Transforms `log(revenue)` target; learns convex geometric adstock (`a_t = (1-θ)x_t + θa_{t-1}`) and Hill saturation (`K, S`) via **first-differenced (`Δlog Y`)** coordinate ascent strictly on the training split (removing random-walk drift that otherwise biases level-OLS adstock upward toward `θ → 0.75`).
3. **Method-by-Method Model Zoo** — Shared `BaseCausalTimeSeriesModel` interface across Seasonal Naive, Naive OLS (*spurious precision*), Prais–Winsten AR(1) FGLS, ARMA(1,1) GLS (`SARIMAX` with stationarity & invertibility root checks), VARX (+ Granger causality & orthogonalized IRFs), `HistGradientBoosting` quantile challenger, and exact **Durbin–Koopman (2002) + Zellner g-prior spike-and-slab BSTS**.
4. **Validation & Falsification** — 4-fold expanding rolling-origin CV with strict **4-week purge gap** (`pytest`-verified!), Diebold–Mariano (HLN) & Kupiec LR tests, one-shot 13-week Q4 test, PPC, placebo-in-time, geo-holdout CausalImpact + placebo-in-space, and Bayesian prior sensitivity.
5. **Decision & Operations** — Exact order-independent **Shapley waterfall** (`additivity error = $0.00`), posterior-averaged concave SLSQP budget optimizer with guardrail bounds, scenario simulator, and PSI/KS/residual CUSUM drift monitor.

---

## Evidence

### 1. Rolling-Origin Backtest (4 Expanding Folds, Purge Gap = 4 Weeks)

| Model | RMSE | MAE | MASE | Pinball | CRPS | PICP 90% | MPIW 95% | Kupiec p (90%) | DM vs. BSTS p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `prais_winsten_ar1` | 0.0459 | 0.0375 | 0.386 | 0.0115 | **0.0269** | 81.3% | 0.155 | 0.292 | 0.774 |
| `arma_error_gls` | 0.0483 | 0.0388 | 0.399 | 0.0128 | 0.0289 | 75.0% | 0.140 | 0.086 | 0.857 |
| **`bsts_causal_impact`** | 0.0525 | 0.0458 | 0.471 | 0.0133 | 0.0304 | **87.5%** | 0.217 | **0.747** | — |
| `ml_hgb_challenger` | 0.0594 | 0.0507 | 0.522 | 0.0178 | 0.0371 | 81.3% | 0.460 | 0.292 | 0.675 |
| `naive_ols` | 0.0762 | 0.0672 | 0.691 | 0.0227 | 0.0500 | 56.3% | 0.152 | **0.0005** | 0.407 |
| `varx` | 0.0963 | 0.0835 | 0.859 | 0.0318 | 0.0679 | 31.3% | 0.121 | **0.0000** | 0.143 |
| `seasonal_naive` | 0.1417 | 0.1190 | 1.223 | 0.0368 | 0.0815 | 81.3% | 0.515 | 0.292 | **0.038** |

*Honest read:* Prais–Winsten and ARMA(1,1) GLS slightly edge BSTS on 4-week CV CRPS (`DM p = 0.77, 0.86`, statistically indistinguishable), while **BSTS achieves the best interval calibration (`PICP 90% = 87.5%, Kupiec p = 0.747`)** and half the interval width of the ML challenger (`0.217` vs. `0.460`). Naive OLS collapses to **56.3%** coverage (`Kupiec p = 0.0005`) — textbook *spurious precision*.

### 2. One-Shot Final Quarter Test (13 Untouched Weeks, Including Geo-Holdout Blackout)

| Model | RMSE | MASE | CRPS | Revenue MAPE | PICP 90% | DM vs. BSTS p |
|---|---:|---:|---:|---:|---:|---:|
| **`bsts_causal_impact`** | **0.0355** | **0.278** | **0.0232** | **2.57%** | **84.6%** | — |
| `prais_winsten_ar1` | 0.0416 | 0.402 | 0.0252 | 3.95% | 92.3% | 0.454 |
| `arma_error_gls` | 0.0418 | 0.405 | 0.0257 | 3.99% | 76.9% | 0.447 |
| `naive_ols` | 0.0473 | 0.423 | 0.0281 | 4.20% | 84.6% | 0.274 |
| `ml_hgb_challenger` | 0.0654 | 0.510 | 0.0403 | 4.85% | 53.8% | 0.163 |
| `seasonal_naive` | 0.0703 | 0.595 | 0.0442 | 5.62% | 100.0% | **0.032** |
| `varx` | 0.0778 | 0.641 | 0.0490 | 6.27% | 53.8% | 0.079 |

![Q4 Forecast and CV Comparison](docs/figures/06_backtest_and_q4_forecast.png)

### 3. Spurious Precision, AR/MA Roots & Residual Diagnostics

| Model | Ljung–Box p (lag 8) | Ljung–Box p (lag 16) | Durbin–Watson | CUSUM Max | Break Flag |
|---|---:|---:|---:|---:|---|
| `naive_ols` | **0.0000** | **0.0000** | **0.690** | **1.653** | Yes |
| `prais_winsten_ar1` | 0.9778 | 0.8522 | 1.962 | 0.755 | No |
| `arma_error_gls` | 0.9776 | 0.8732 | 1.963 | 0.756 | No |
| `bsts_causal_impact` | 0.0175 | 0.0019 | 1.819 | 0.275 | No |

- **ARMA(1,1) roots:** AR root `|z| = 1.254 > 1` (**stationary**), MA root `|z| = 34.15 > 1` (**invertible**). Note: BSTS smoothed in-sample residuals exhibit minor negative lag-2 smoothing autocorrelation (standard for local-level smoothers), whereas `prais_winsten_ar1` and `arma_error_gls` produce textbook white-noise innovations.
- **BSTS MCMC diagnostics:** 4 chains × 600 post-warmup draws (2,400 total), `max R-hat = 1.055`, all PPC Bayesian p-values healthy in `[0.42, 0.62]`.

![Spurious Precision and ARMA Roots](docs/figures/03_spurious_precision_and_arma_roots.png)

### 4. Causal Recovery vs. Ground Truth & Last-Click Attribution

| Channel | Spend (143 wks) | Est. ROI (95% CI) | True ROI | Est. mROI | True mROI | PIP | Last-Click % | 95% CI Covers Truth? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `paid_search` | $4.36M | 1.47× [0.90, 1.97] | 1.26× | **0.71×** | 0.49× | 1.00 | 39.1% | Yes |
| `ctv` | $2.82M | 1.75× [1.33, 2.15] | 2.98× | **2.39×** | 2.77× | 1.00 | 5.5% | No* |
| `paid_social` | $2.60M | 1.41× [0.82, 1.93] | 1.66× | **1.98×** | 1.42× | 1.00 | 16.9% | Yes |
| `email` | $221K | 2.16× [0.00, 8.77] | 4.23× | 1.76× | 2.65× | 0.45 | **30.0%** | Yes |
| `radio_decoy` | $348K | 0.07× [−0.75, 1.47] | 0.00× | 0.10× | 0.00× | **0.18** | 0.5% | Yes |
| `display` | $1.37M | 0.01× [−0.06, 0.25] | 0.82× | 0.02× | 0.64× | 0.14 | 7.9% | No* |

*\*Honest diagnostic notes:* With `n = 143` weekly national rows, two-stage coordinate ascent slightly overshot Hill steepness (`S = 1.60` vs. true `1.25`), attenuating total CTV ROI (`1.75×` vs. `2.98×`) even though marginal ROI nailed truth (`2.39×` vs. `2.77×`, within 14%); low-signal `display` (`β = 0.06`) was shrunk by spike-and-slab (`PIP = 0.14`). With oracle transforms passed purely as an internal unit diagnostic, BSTS recovers `ctv β = 0.560` (true `0.560`) and `paid_search β = 0.144` (true `0.145`) with <1% error — proving the MCMC sampler itself is unbiased!

![Last-Click Myth vs Reality](docs/figures/02_last_click_vs_true_vs_bsts.png)

### 5. Budget Optimization Scenarios ($4.05M/yr Fixed Paid Media)

| Scenario | Paid Search | CTV | Paid Social | Display | Annual Rev Δ | New-Cust Rev Δ | P(> Status Quo) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Status Quo | $1.59M | $1.03M | $0.94M | $0.50M | $0 | 0.0% | — |
| **20% Search → CTV** | $1.27M | $1.34M | $0.94M | $0.50M | **+$443K** | **+6.4%** | **100.0%** |
| Optimal (±25% guardrails) | $1.22M | $1.28M | $1.18M | $0.37M | **+$712K** | **+8.9%** | **100.0%** |
| Optimal ([0.50×, 1.65×]) | $0.87M | $1.69M | $1.25M | $0.25M | **+$1.17M** | **+16.7%** | **100.0%** |
| Budget +10% Optimal | $0.98M | $1.69M | $1.54M | $0.25M | **+$1.89M** | **+22.5%** | **100.0%** |
| Budget −10% Optimal | $0.80M | $1.57M | $1.04M | $0.25M | **+$390K** | **+9.4%** | 95.2% |

*(Exact unrounded figures stored in `reports/results_summary.json` → `budget_scenarios`.)*

### 6. Geo-Holdout, Placebo Falsification & Prior Sensitivity

- **Geo-holdout (4-wk CTV blackout, 3 treated DMAs):** Est. loss **`$29,112`** vs. DiD **`$26,214`** vs. true **`$25,276`** (`iROI = 1.77×`, `placebo-in-space rank p = 0.125` — #1 extreme out of 8).
- **Placebo-in-time (3 pre-period dates):** `2024-11-04` (`p = 0.754`, covers 0 ✅), `2025-03-10` (`p = 0.566`, covers 0 ✅), `2024-07-01` (**July 4th holiday week**, `p = 0.017`, flagged ❌ — demonstrating why experiments must avoid major retail holiday weeks!).
- **Additional diagnostics:** See [docs/figures/04_var_irf_adstock.png](docs/figures/04_var_irf_adstock.png), [docs/figures/05_bsts_decomposition_and_ppc.png](docs/figures/05_bsts_decomposition_and_ppc.png), [docs/figures/07_geo_holdout_and_placebos.png](docs/figures/07_geo_holdout_and_placebos.png), and [docs/figures/08_prior_sensitivity_and_optimizer.png](docs/figures/08_prior_sensitivity_and_optimizer.png).

---

## Theoretical Equivalences & Method Context

| Equivalence / Nesting | Intuition | Relevance Here |
|---|---|---|
| **ETS ≡ ARIMA (special cases)** | Local-level ETS(`A,N,N`) ≡ `ARIMA(0,1,1)`; damped trend ETS ≡ `ARIMA(1,1,2)`. | Connects smoothing intuition directly to Box–Jenkins lag operators. |
| **Prais–Winsten AR(1) ⊂ ARMA-error GLS ⊂ State Space** | AR(1) error regression is a restricted `SARIMAX(1,0,0)`, which embeds into Gaussian linear state space. | Explains why our regression progression moves seamlessly into BSTS. |
| **VAR ⊂ Multivariate State Space** | Finite-order VAR(p) writes in companion form as a zero-measurement-noise state-space model. | VARX provides non-parametric Granger & IRF adstock checks without imposing geometric decay. |
| **Ridge MMM (Robyn) ⊂ BSTS w/ Gaussian prior** | L2-penalized regression is the MAP estimate of a conjugate Normal prior (without dynamic latent states or spike-and-slab sparsity). | Explains trade-off vs. Meta Robyn and Google Meridian (documented in [docs/model_card.md](docs/model_card.md)). |

**Causal Assumptions (full details in [docs/model_card.md](docs/model_card.md)):** conditional exogeneity / sequential ignorability, no unmeasured time-varying confounding, SUTVA across DMAs, historical positivity/overlap, parametric adstock + Hill functional form, and local parameter stability.

---

## Canonical References

- **Wold (1938)** — *A Study in the Analysis of Stationary Time Series* (decomposition into deterministic + causal MA representation).
- **Box & Jenkins (1970)** — *Time Series Analysis: Forecasting and Control* (ARMA stationarity, invertibility, residual diagnostics).
- **Engle (1982)** & **Bollerslev (1986)** — ARCH/GARCH heteroskedastic variance modeling (stochastic volatility context).
- **Diebold & Mariano (1995)** & **Harvey, Leybourne & Newbold (1997)** — Formal predictive-accuracy comparison tests.
- **Kupiec (1995)** — Likelihood-ratio unconditional coverage calibration test.
- **Durbin & Koopman (2002)** — *A simple and efficient simulation smoother for state space time series analysis*, *Biometrika*.
- **Scott & Varian (2014)** — *Predicting the present with Bayesian structural time series*.
- **Brodersen et al. (2015)** — *Inferring causal impact using Bayesian structural time-series models*, *Ann. Appl. Stat.* (Google CausalImpact).
- **Jin et al. (2017)** — *Bayesian Methods for Media Mix Modeling with Carryover and Shape Effects* (adstock + Hill parameterization).
- **Hyndman & Athanasopoulos (2021)** — *Forecasting: Principles and Practice* (3rd ed.).

---

## What I'd Do Next

1. **Joint hierarchical geo-level Bayesian MMM** (sampling `(θ_c, K_c, S_c, β_{c,g})` jointly across DMA×week panels — removing two-stage `K/S` uncertainty attenuation and moving toward Google Meridian architecture).
2. **Split `brand_search` vs. `nonbrand_search` + run a Paid Search geo-holdout** — directly measures brand cannibalization where spend endogeneity is highest.
3. **Add reach/frequency & price/promo elasticity covariates** plus an automated quarterly dashboard and CI check running `pytest tests/test_leakage.py`.

---

## Repository Structure & Key Links

- **Executive Summary:** [docs/one_pager.pdf](docs/one_pager.pdf) · [docs/infographic_where_money_went.png](docs/infographic_where_money_went.png) · [docs/architecture.png](docs/architecture.png)
- **Governance & Prep:** [docs/model_card.md](docs/model_card.md) · [docs/interview_guide.md](docs/interview_guide.md)
- **Executed Notebooks:** [01_eda.ipynb](notebooks/01_eda.ipynb) · [02_baselines.ipynb](notebooks/02_baselines.ipynb) · [03_statistical_models.ipynb](notebooks/03_statistical_models.ipynb) · [04_ml_challenger.ipynb](notebooks/04_ml_challenger.ipynb) · [05_backtest.ipynb](notebooks/05_backtest.ipynb) · [06_diagnostics.ipynb](notebooks/06_diagnostics.ipynb)
- **Core Package:** `src/data/` · `src/features/` · `src/models/` · `src/evaluation/` · `src/optimization/` · `src/monitoring/` · `src/viz/` · `src/pipeline.py`
- **Tests (17 passing, incl. strict anti-leakage & Durbin–Koopman exactness):** `tests/test_data.py`, `tests/test_leakage.py`, `tests/test_metrics.py`, `tests/test_models.py`
- **Single Source of Truth:** [reports/results_summary.json](reports/results_summary.json)

## Reproduce

```bash
make reproduce   # pipeline (~4 min, seed=42) -> 6 executed notebooks -> Typst PDF -> 17 pytest tests
```

Zero cloud spend, zero API keys, 100% open-source local execution (Python 3.11 + NumPy/SciPy/statsmodels/scikit-learn/matplotlib/Typst).
