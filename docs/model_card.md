# Model Card — The Marketing Compass (BSTS Causal MMM)

## 1. Model Overview
- **Architecture:** Bayesian Structural Time Series (BSTS) with local linear trend, stochastic trigonometric seasonality (3 Fourier harmonics, period = 52.18 weeks), and spike-and-slab regression with Zellner's g-prior (exact Durbin–Koopman 2002 simulation smoother + conjugate Gibbs MCMC).
- **Companion Benchmarks:** Seasonal Naive, Naive OLS (spurious-precision diagnostic), Prais–Winsten AR(1) FGLS, ARMA(1,1) error regression (`SARIMAX`), VARX (+ Granger causality & orthogonalized IRFs), and `HistGradientBoostingRegressor` quantile challenger.
- **Target:** `log(weekly_revenue)` (modeled scale); exact Shapley counterfactual lifts & budget allocation evaluated on dollar revenue scale.
- **Intended Decision:** Quarterly budget reallocation across paid media channels (`paid_search`, `ctv`, `paid_social`, `display`) plus incrementality auditing of owned CRM (`email`).
- **Dataset Disclosure:** **Synthetic DTC benchmark** with known planted ground truth (10 DMAs × 156 weeks = 1,560 rows, ~$4.0M/yr paid media spend, including a simulated 4-week geo-holdout CTV blackout in 3 DMAs). No client PII, no paid APIs, no scraping. Optional CSV adapter (`src/data/loaders.py:load_external_trends_adapter`) supports swapping in manually downloaded Google Trends / public Criteo attribution data.

---

## 2. Formal Causal Identification Assumptions

Recruiters and econometricians will rightly ask *when* a time series MMM estimates a **causal** effect rather than a predictive correlation. Every lift estimate in this repository rests on the following explicit assumptions:

1. **Conditional Exogeneity / Sequential Ignorability**
   - Given latent trend $\mu_t$, seasonality $\gamma_t$, macro demand (`google_trends_index`, `consumer_confidence_z`), and holiday indicators $Z_t$, channel spend shocks $X_{c,t}$ are independent of potential revenue outcomes:
     $$Y_t(x) \perp X_{c,t} \mid \mu_t, \gamma_t, Z_t, X_{-c,t}$$
   - *Practical reality:* Paid Search exhibits **partial endogeneity** (automated bidding chases organic demand surges). Controlling for `google_trends_index` and latent local linear trend reduces this bias, and the 4-week geo-holdout provides an exogenous identification cross-check for CTV.

2. **No Unmeasured Time-Varying Confounding**
   - No unobserved driver (e.g., an unlogged competitor stockout, viral TikTok moment, major price cut, or supply-chain outage) simultaneously moves both channel spend and revenue.
   - *Mitigation:* Latent random-walk level $\mu_t$ absorbs slow-moving unobserved brand demand; high-frequency unobserved shocks should be logged as event flags before quarterly refresh.

3. **SUTVA (Stable Unit Treatment Value Assumption)**
   - **Geo-holdout:** Revenue in control DMAs is unaffected by the CTV blackout in treated DMAs (no cross-border ad spillover, no shipping/inventory substitution).
   - **No interference in version of treatment:** Creative quality and CPM efficiency per dollar spent remain stable within historical ranges (monitored via CPM bounds & PSI).

4. **Positivity / Historical Overlap**
   - Causal counterfactuals $H(b_c; K_c, S_c)$ are reliable only inside the support of historical spend variation.
   - *Mitigation:* The budget optimizer enforces strict guardrail box bounds (`[0.50×, 1.65×]` current spend), and the drift monitor flags `pct_outside_train_range > 15%`.

5. **Correct Parametric Adstock & Saturation Form**
   - Carryover follows convex geometric decay $a_t = (1-\theta_c) x_t + \theta_c a_{t-1}$ and diminishing returns follow the Hill curve $H(a; K_c, S_c) = a^{S_c} / (K_c^{S_c} + a^{S_c})$.
   - *Mitigation:* VAR orthogonalized IRFs verify carryover shape non-parametrically without imposing geometric decay.

6. **Temporal Stability (Local Parameter Invariance)**
   - Media elasticities $\beta_c$ are assumed constant over the training window; structural breaks (e.g., iOS ATT privacy shocks, new ad formats, macro recessions) violate this.
   - *Mitigation:* CUSUM structural-break test + quarterly rolling refresh.

---

## 3. Known Limitations & Failure Modes

| Failure Mode | Symptom | Mitigation |
|---|---|---|
| **Two-stage adstock/Hill uncertainty** | Grid-selected $(\hat\theta_c, \hat K_c, \hat S_c)$ conditioned as fixed during BSTS MCMC can slightly understate total lift CI width. | Run prior/hyperparameter sensitivity sweep; in production upgrade to joint hierarchical MCMC (e.g., Google Meridian / PyMC-Marketing). |
| **Multicollinear spend across channels** | Channels scaled up/down together on the same flight calendar split credit noisily (wide CIs). | Geo-panel variation, orthogonal pulsing/holdout tests, spike-and-slab BMA. |
| **Paid Search brand cannibalization** | Last-click & naive MMM both struggle when branded vs. non-branded search are pooled. | Split `brand_search` vs. `nonbrand_search` and run periodic geo-blackout incrementality tests. |
| **Long-horizon brand equity** | Geometric adstock with short windows misses multi-quarter brand building. | Complement MMM with quarterly brand-lift surveys & geo-matched lift tests. |
| **Sudden structural breaks** | Pricing changes, competitor entry, or platform outages shift $\mu_t$ or $\beta_c$. | CUSUM monitoring, residual z-score alerts, coverage breach triggers (< 70% on 90% PI). |
| **Cross-border DMA spillover** | Violates SUTVA in geo-holdouts, biasing estimated lift toward zero. | Add geographic buffer zones around treated DMAs or run national switchback tests. |

---

## 4. Comparison to Industry Baselines (Not Executed Locally)

| Framework | Approach | When to Use |
|---|---|---|
| **This Repo (Exact BSTS)** | Conjugate Gibbs + Durbin–Koopman + Zellner g-prior spike-and-slab + Shapley + SLSQP posterior optimizer | Fast, zero-dependency, transparent CausalImpact-style modeling with exact MCMC diagnostics & synthetic benchmarks. |
| **Meta Robyn** *(industry ref)* | Ridge regression + Nevergrad multi-objective optimization (NRMSE vs. DECOMP.RSSD) + Weibull adstock | Quick open-source R MMM when engineering wants automated Pareto candidate mixes without full MCMC. |
| **Google Meridian** *(industry ref)* | Hierarchical Bayesian geo-level MMM with reach/frequency curves & experimental calibration priors | Enterprise scale when you have clean DMA×week panels, reach/frequency data, and GPU compute for NUTS sampling. |

---

## 5. Production Governance & Quarterly Refresh Cadence
1. **Weekly automated checks:** Run `src/data/validator.py` (CPM anomalies, funnel monotonicity, missing geo-weeks) + `src/monitoring/drift.py` (PSI, KS-test, residual mean/variance shift, 90% interval coverage).
2. **Ad-hoc retrain triggers:** PSI ≥ 0.25 on any core paid channel, `|residual z-score| > 2.5`, variance ratio > 2.5, or realized 90% coverage < 70%.
3. **Quarterly refresh:** Re-fit train-only adstock/Hill parameters + 4-chain BSTS, run placebo-in-time check, reconcile against latest geo-holdout experiment, re-solve budget optimizer under updated CFO guardrails.
4. **Annual experiment roadmap:** Schedule at least 2 geo-holdouts per year (prioritizing highest-uncertainty, highest-spend channels — e.g., Paid Search brand vs. non-brand split next).

---

## 6. Ethical, Legal & Financial Safety
- Zero proprietary or scraped customer data.
- Zero paid cloud compute, SaaS subscriptions, or API keys.
- All outputs are reproducible locally via `make reproduce` (`seed=42`).
