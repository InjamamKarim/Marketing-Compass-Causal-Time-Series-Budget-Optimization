"""Stationarity test battery (ADF + KPSS) for revenue and channel spend series."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss


def _classify_series(adf_p: float, kpss_p: float, alpha: float = 0.05) -> str:
    adf_reject = adf_p < alpha     # rejects unit root -> stationary
    kpss_reject = kpss_p < alpha   # rejects stationarity -> non-stationary
    if adf_reject and not kpss_reject:
        return "Stationary I(0)"
    if not adf_reject and kpss_reject:
        return "Non-stationary I(1)"
    if adf_reject and kpss_reject:
        return "Trend-stationary / structural break"
    return "Inconclusive (low power / persistent)"


def run_stationarity_tests(
    df: pd.DataFrame,
    columns: list[str],
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Run ADF and KPSS tests (level + first difference) for every requested column."""
    rows: list[dict] = []
    for col in columns:
        series = df[col].dropna().to_numpy(dtype=float)
        diff_series = np.diff(series)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf_res = adfuller(series, regression="ct", autolag="AIC")
            kpss_res = kpss(series, regression="c", nlags="auto")
            adf_diff = adfuller(diff_series, regression="c", autolag="AIC")
            kpss_diff = kpss(diff_series, regression="c", nlags="auto")

        rows.append(
            {
                "series": col,
                "adf_stat": round(float(adf_res[0]), 3),
                "adf_pvalue": round(float(adf_res[1]), 4),
                "kpss_stat": round(float(kpss_res[0]), 3),
                "kpss_pvalue": round(float(kpss_res[1]), 4),
                "level_conclusion": _classify_series(float(adf_res[1]), float(kpss_res[1]), alpha),
                "diff_adf_pvalue": round(float(adf_diff[1]), 4),
                "diff_kpss_pvalue": round(float(kpss_diff[1]), 4),
                "diff_conclusion": _classify_series(float(adf_diff[1]), float(kpss_diff[1]), alpha),
            }
        )
    return pd.DataFrame(rows)
