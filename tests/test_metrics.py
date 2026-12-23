"""Unit tests for metrics, statistical tests, adstock/Hill math, and Shapley additivity."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from src.evaluation.metrics import (
    crps_ensemble,
    crps_gaussian,
    mase,
    picp,
    pinball_loss,
    smape,
)
from src.evaluation.tests_stat import diebold_mariano_test, kupiec_uc_test
from src.features.transforms import geometric_adstock, hill_derivative, hill_saturation


def test_pinball_loss_exact_values() -> None:
    y = np.array([10.0, 20.0])
    q = np.array([12.0, 16.0])
    # median pinball = 0.5 * MAE
    assert np.isclose(pinball_loss(y, q, 0.5), 0.5 * np.mean(np.abs(y - q)))
    # asymmetric check: underprediction penalized by q=0.9
    assert np.isclose(pinball_loss(np.array([10.0]), np.array([9.0]), 0.9), 0.9)
    assert np.isclose(pinball_loss(np.array([10.0]), np.array([11.0]), 0.9), 0.1)


def test_crps_ensemble_matches_closed_form_gaussian() -> None:
    rng = np.random.default_rng(123)
    mu, sd = np.array([12.5, 12.7]), np.array([0.05, 0.08])
    y = np.array([12.53, 12.61])
    draws = rng.normal(mu[None, :], sd[None, :], size=(6000, 2))
    exact = crps_gaussian(y, mu, sd)
    emp = crps_ensemble(y, draws)
    assert np.isclose(exact, emp, atol=2e-3)


def test_hill_derivative_matches_finite_difference() -> None:
    k, s = 25000.0, 1.45
    eps = 1e-2
    for a in (2500.0, 15000.0, 25000.0, 50000.0):
        fd = (hill_saturation(np.array([a + eps]), k, s)[0] - hill_saturation(np.array([a - eps]), k, s)[0]) / (2 * eps)
        an = hill_derivative(a, k, s)
        assert np.isclose(fd, an, rtol=1e-5)


def test_normalized_adstock_preserves_steady_state() -> None:
    x = np.full(80, 10000.0)
    a = geometric_adstock(x, theta=0.65, normalized=True)
    assert np.isclose(a[-1], 10000.0, rtol=1e-6)


def test_diebold_mariano_identifies_clearly_better_model() -> None:
    rng = np.random.default_rng(7)
    y = rng.normal(0.0, 1.0, size=120)
    good = y + rng.normal(0.0, 0.1, size=120)
    bad = y + rng.normal(0.0, 0.8, size=120)
    dm = diebold_mariano_test(y, good, bad, horizon=1, power=2)
    assert dm["dm_stat"] < -3.0
    assert dm["pvalue"] < 0.01


def test_kupiec_uc_test_calibration() -> None:
    # Exactly 10% exceedances for nominal 90% PI -> p = 1.0
    y = np.zeros(100)
    lo = np.full(100, -1.0)
    hi = np.full(100, 1.0)
    y[:10] = 2.0
    res_good = kupiec_uc_test(y, lo, hi, nominal_coverage=0.90)
    assert res_good["pvalue"] > 0.99
    assert res_good["calibrated_at_5pct"] is True

    # 35% exceedances -> severely under-covering -> rejected
    y[:35] = 2.0
    res_bad = kupiec_uc_test(y, lo, hi, nominal_coverage=0.90)
    assert res_bad["pvalue"] < 0.001
    assert res_bad["calibrated_at_5pct"] is False
    assert np.isclose(picp(y, lo, hi), 0.65)
