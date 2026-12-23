# Interview Talking Points — The Marketing Compass (60-Second Answers)

Prepare these cold for data science, marketing science, and econometric panels. Replace bracketed reminders with exact numbers from `reports/results_summary.json` (summarized in `README.md`).

---

### 1. "Walk me through the project in 30 seconds."
> "A DTC brand spent \$4M/year on paid media and relied on last-click attribution claiming email drove ~30% of revenue on ~2% of spend while paid search got credit for organic demand. I built an end-to-end Bayesian Structural Time Series model (CausalImpact-style) using exact Durbin–Koopman smoothing and spike-and-slab variable selection, with train-only geometric adstock and Hill saturation. Validated on both rolling-origin CV with a 4-week purge gap and a 4-week geo-holdout CTV blackout, it showed CTV's incremental ROI was materially higher than paid search's — and shifting 20% of search budget to CTV produced a meaningful projected lift in new-customer revenue with calibrated credible intervals."

### 2. "Why BSTS instead of XGBoost or plain OLS?"
> "Three reasons. First, plain OLS residuals failed Ljung–Box with strong positive autocorrelation — classic **spurious precision**, where standard errors are too narrow and coverage collapses; switching to Prais–Winsten and ARMA(1,1) GLS visibly corrected residual ACF and widened intervals. Second, tree models like `HistGradientBoosting` are piecewise-constant: they cannot extrapolate trend or smooth Hill saturation curves beyond historical spend, and they don't generate structural counterfactuals for `do(CTV = 0)`. Third, BSTS gives native latent trend/seasonality, spike-and-slab channel selection (which shrank our zero-effect decoy channel's PIP), and full posterior draws that feed straight into a concave budget optimizer."

### 3. "How did you validate there was no data leakage?"
> "I wrote automated `pytest` leakage tests (`tests/test_leakage.py`) proving three invariants: (1) geometric adstock at time `t` is bitwise-identical even when future spend at `t+1..T` is wildly perturbed; (2) fitting `MediaFeatureTransformer` on train produces identical features even when validation/test `Y` and `X` are corrupted; and (3) every rolling-origin CV fold enforces `purge_gap >= horizon` (4 weeks) while keeping the 13-week final quarter completely untouched for one-shot testing."

### 4. "How do you know your estimated lift is *causal* and not just correlation?"
> "I never claim causality from fit metrics alone. First, I documented the exact identification assumptions in the model card (conditional exogeneity, no unmeasured time-varying confounding, SUTVA, positivity). Second, I ran **placebo-in-time** checks across 3 fake pre-period dates (verifying 95% CIs cover 0). Third, I cross-checked national MMM lift against a **4-week geo-holdout CTV blackout** in 3 treated DMAs using synthetic-control BSTS plus a **placebo-in-space** rank test across the 7 control DMAs. Fourth, I ran a **Bayesian prior sensitivity** sweep across inclusion probabilities, Zellner's `g`, and state scales."

### 5. "What would break this model in production?"
> "Four things: a structural break (e.g., privacy change or pricing reset), extreme budget shifts outside historical Hill-curve support, severe cross-channel collinearity (fixed flight schedules), or cross-DMA spillover violating SUTVA during geo-tests. My monitoring module (`src/monitoring/drift.py`) tracks per-channel PSI, KS-test drift, `% outside training spend range`, residual mean/variance shift, and realized 90% interval coverage, triggering an ad-hoc refresh whenever thresholds trip."

### 6. "What did you learn / what's an honest limitation?"
> "In my two-stage setup, `(theta, K, S)` are learned via train-only coordinate ascent and then held fixed during Gibbs sampling, which slightly understates total posterior uncertainty relative to a full joint hierarchical sampler (like Google Meridian). Also, pooled paid search blends branded and non-branded queries — splitting those is the single highest-value next data investment, alongside testing a new geo-holdout on paid search itself."
