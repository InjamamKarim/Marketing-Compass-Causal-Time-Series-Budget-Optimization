"""Formal statistical tests: Diebold-Mariano (HLN), Ljung-Box, Kupiec LR, Durbin-Watson, CUSUM."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import chi2, jarque_bera, t as student_t
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson


def diebold_mariano_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    horizon: int = 1,
    power: int = 2,
) -> dict[str, float]:
    """Diebold-Mariano (1995) test with Harvey-Leybourne-Newbold (1997) adjustment.

    H0: E[L(e_A)] == E[L(e_B)].
    Negative statistic => Model A has LOWER loss (better) than Model B.
    """
    yt = np.asarray(y_true, dtype=float)
    ea = np.abs(yt - np.asarray(pred_a, dtype=float)) ** power
    eb = np.abs(yt - np.asarray(pred_b, dtype=float)) ** power
    d = ea - eb
    T = len(d)
    d_mean = float(np.mean(d))
    if T < 4:
        return {"dm_stat": float("nan"), "pvalue": float("nan"), "mean_loss_diff": d_mean}

    # Newey-West / truncated autocovariance estimator up to lag h-1
    gamma0 = float(np.var(d, ddof=0))
    var_sum = gamma0
    max_lag = min(max(horizon - 1, 0), T - 2)
    dc = d - d_mean
    for k in range(1, max_lag + 1):
        gk = float(np.dot(dc[:-k], dc[k:]) / T)
        var_sum += 2.0 * gk
    var_sum = max(var_sum, 1e-18)
    dm_raw = d_mean / np.sqrt(var_sum / T)

    # Harvey-Leybourne-Newbold (1997) small-sample factor
    h = max(int(horizon), 1)
    hln_factor = np.sqrt(max((T + 1.0 - 2.0 * h + h * (h - 1.0) / T) / T, 1e-6))
    dm_hln = float(dm_raw * hln_factor)
    pval = float(2.0 * student_t.sf(abs(dm_hln), df=max(T - 1, 1)))
    return {
        "dm_stat": round(dm_hln, 4),
        "pvalue": round(pval, 5),
        "mean_loss_diff": round(d_mean, 6),
    }


def ljung_box_test(residuals: np.ndarray, lags: list[int] | None = None) -> dict[str, Any]:
    """Ljung-Box portmanteau test for residual autocorrelation."""
    r = np.asarray(residuals, dtype=float)
    r = r[np.isfinite(r)]
    use_lags = lags or [8, 16]
    use_lags = [lg for lg in use_lags if lg < len(r) - 1]
    res = acorr_ljungbox(r, lags=use_lags, return_df=True)
    out: dict[str, Any] = {}
    for lg in use_lags:
        out[f"lb_stat_lag{lg}"] = round(float(res.loc[lg, "lb_stat"]), 3)
        out[f"lb_pvalue_lag{lg}"] = round(float(res.loc[lg, "lb_pvalue"]), 4)
    out["durbin_watson"] = round(float(durbin_watson(r)), 3)
    return out


def kupiec_uc_test(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    nominal_coverage: float = 0.90,
) -> dict[str, Any]:
    """Kupiec (1995) unconditional coverage likelihood-ratio test.

    H0: true exceedance rate p == alpha = 1 - nominal_coverage.
    """
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    n = len(yt)
    exceed = int(np.sum((yt < lo) | (yt > hi)))
    alpha = 1.0 - nominal_coverage
    p_hat = exceed / max(n, 1)

    eps = 1e-12
    a_c = float(np.clip(alpha, eps, 1.0 - eps))
    p_c = float(np.clip(p_hat, eps, 1.0 - eps))

    ll_h0 = (n - exceed) * np.log(1.0 - a_c) + exceed * np.log(a_c)
    ll_h1 = (n - exceed) * np.log(1.0 - p_c) + exceed * np.log(p_c)
    lr_uc = float(max(0.0, -2.0 * (ll_h0 - ll_h1)))
    pval = float(chi2.sf(lr_uc, df=1))
    return {
        "n_obs": n,
        "exceedances": exceed,
        "observed_coverage": round(1.0 - p_hat, 4),
        "nominal_coverage": nominal_coverage,
        "lr_stat": round(lr_uc, 4),
        "pvalue": round(pval, 4),
        "calibrated_at_5pct": bool(pval >= 0.05),
    }


def normality_and_cusum_test(residuals: np.ndarray) -> dict[str, Any]:
    """Jarque-Bera normality test + standardized residual CUSUM structural-break check."""
    r = np.asarray(residuals, dtype=float)
    r = r[np.isfinite(r)]
    jb_stat, jb_p = jarque_bera(r)
    sd = max(float(np.std(r, ddof=1)), 1e-12)
    z = (r - float(np.mean(r))) / sd
    cusum = np.cumsum(z) / np.sqrt(len(z))
    max_abs = float(np.max(np.abs(cusum)))
    # Approximate 5% Brownian bridge critical value = 1.358
    return {
        "jb_stat": round(float(jb_stat), 3),
        "jb_pvalue": round(float(jb_p), 4),
        "cusum_max_abs": round(max_abs, 3),
        "cusum_5pct_critical": 1.358,
        "structural_break_flag": bool(max_abs > 1.358),
    }
