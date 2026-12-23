"""Model interface, Durbin-Koopman exactness, ARMA/PW diagnostics, Shapley & optimizer tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.attribution import compute_exact_shapley_attribution
from src.features.transforms import MediaFeatureTransformer
from src.models.arma_regression import ARMAErrorRegression, PraisWinstenModel
from src.models.baselines import NaiveOLSModel, SeasonalNaiveModel
from src.models.bsts import (
    BSTSModel,
    _build_state_space_matrices,
    durbin_koopman_draw,
    kalman_filter_smoother_mean,
)
from src.optimization.budget_optimizer import BudgetOptimizer


def test_durbin_koopman_matches_exact_kalman_smoother_mean_and_variance() -> None:
    rng = np.random.default_rng(42)
    Z, T = _build_state_space_matrices(n_harmonics=1, seasonal_period=12.0)
    m = len(Z)
    n = 30
    Q_diag = np.array([0.02**2, 0.002**2, 0.01**2, 0.01**2])
    sig2_obs = 0.05**2
    a0 = np.array([10.0, 0.0, 0.0, 0.0])
    P0 = np.diag([0.5**2, 0.01**2, 0.1**2, 0.1**2])

    # Simulate one realization
    y = 10.0 + 0.03 * np.arange(n) + 0.2 * np.sin(2 * np.pi * np.arange(n) / 12.0) + rng.normal(0, 0.05, n)

    exact_mean, exact_var = kalman_filter_smoother_mean(y, Z, T, Q_diag, sig2_obs, a0, P0)
    draws = np.array(
        [durbin_koopman_draw(y, Z, T, Q_diag, sig2_obs, a0, P0, rng) for _ in range(1500)]
    )
    emp_mean = draws.mean(axis=0)
    emp_var = draws.var(axis=0)
    np.testing.assert_allclose(emp_mean[:, 0], exact_mean[:, 0], atol=0.008)
    np.testing.assert_allclose(emp_var[:, 0], exact_var[:, 0], rtol=0.18, atol=2e-4)


def test_prais_winsten_recovers_ar1_and_whitens_errors() -> None:
    rng = np.random.default_rng(99)
    n = 180
    # Positively autocorrelated regressor (like adstocked media spend!) triggers classic spurious precision in OLS
    x = np.zeros(n)
    u = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.85 * x[t - 1] + rng.normal(0, 0.5)
        u[t] = 0.72 * u[t - 1] + rng.normal(0, 0.2)
    y = 2.0 + 1.5 * x + u
    X_df = pd.DataFrame({"x": x})

    ols = NaiveOLSModel().fit(X_df, y)
    pw = PraisWinstenModel().fit(X_df, y)
    assert 0.50 < pw.rho_ < 0.90
    # Naive OLS underestimates SE under joint positive autocorrelation of x and u
    assert float(pw.get_coefficients().loc[1, "se"]) > float(ols.get_coefficients().loc[1, "se"])
    # Whitened innovations should have much lower lag-1 autocorr than raw OLS residuals
    acf_ols = abs(np.corrcoef(ols.get_residuals()[:-1], ols.get_residuals()[1:])[0, 1])
    acf_pw = abs(np.corrcoef(pw.get_residuals()[:-1], pw.get_residuals()[1:])[0, 1])
    assert acf_pw < acf_ols * 0.4


def test_arma_regression_roots_stationary_and_invertible() -> None:
    rng = np.random.default_rng(11)
    n = 160
    x = rng.normal(0, 1, size=n)
    eps = rng.normal(0, 0.1, size=n)
    u = np.zeros(n)
    for t in range(1, n):
        u[t] = 0.5 * u[t - 1] + eps[t] + 0.35 * eps[t - 1]
    y = 1.0 + 0.8 * x + u
    mod = ARMAErrorRegression(order=(1, 0, 1)).fit(pd.DataFrame({"x": x}), y)
    diag = mod.get_arma_diagnostics()
    assert diag["is_stationary"] is True
    assert diag["is_invertible"] is True


def test_bsts_recovers_signal_shrinks_noise_and_shapley_is_exact() -> None:
    rng = np.random.default_rng(7)
    n = 120
    t = np.arange(n)
    spend_a = rng.uniform(5000, 35000, size=n)
    spend_b = rng.uniform(5000, 35000, size=n)
    spend_noise = rng.uniform(1000, 8000, size=n)
    df = pd.DataFrame(
        {
            "week_idx": t,
            "date": pd.date_range("2023-01-02", periods=n, freq="W-MON").strftime("%Y-%m-%d"),
            "spend_a": spend_a,
            "spend_b": spend_b,
            "spend_noise": spend_noise,
            "last_click_revenue_a": 1000.0,
            "last_click_revenue_b": 1000.0,
            "last_click_revenue_noise": 1000.0,
        }
    )
    ma = spend_a / (20000.0 + spend_a)
    y = 12.0 + 0.35 * ma + 0.05 * np.sin(2 * np.pi * t / 52.18) + rng.normal(0, 0.02, size=n)
    df["log_revenue"] = y
    df["revenue"] = np.exp(y)

    tfm = MediaFeatureTransformer(
        channels=["a", "b", "noise"],
        control_cols=[],
        include_fourier=False,
        include_trend=False,
    )
    X_tr = tfm.fit_transform(df, y)
    bsts = BSTSModel(n_harmonics=2, n_chains=2, n_warmup=250, n_samples=250, seed=42).fit(X_tr, y)
    coefs = bsts.get_coefficients().set_index("feature")
    assert coefs.loc["media_a", "pip"] > 0.85
    assert coefs.loc["media_a", "estimate"] > 0.15
    assert coefs.loc["media_noise", "pip"] < 0.65

    shap = compute_exact_shapley_attribution(bsts, tfm, df, X_tr, ["a", "b", "noise"], n_draws_eval=200)
    assert shap["additivity_error_usd"] < 1e-2

    opt = BudgetOptimizer(
        bsts=bsts,
        transformer=tfm,
        paid_channels=["a", "b"],
        current_weekly_spend={"a": 15000.0, "b": 15000.0},
        mean_weekly_revenue=float(df["revenue"].mean()),
        new_customer_shares={"a": 0.7, "b": 0.5},
        n_posterior_draws=150,
    )
    res = opt.optimize(low_frac=0.5, high_frac=1.5)
    assert res["solver_success"] is True
    assert res["budget_conservation_error_usd"] < 1.0
    assert res["annual_rev_delta_usd"] >= -1.0  # optimal >= status quo
