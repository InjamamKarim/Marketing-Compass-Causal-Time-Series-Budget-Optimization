"""VARX modeling, Granger causality tests, and empirical IRF adstock curves."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
from statsmodels.tsa.statespace.varmax import VARMAX

from src.models.base import BaseCausalTimeSeriesModel, PredictionResult, intervals_from_gaussian


class VARXRevenueModel(BaseCausalTimeSeriesModel):
    """Bivariate VARX([log_revenue, log_organic_sessions] | exogenous media & controls).

    Captures dynamic feedback between paid revenue and organic brand sessions while
    evaluating exogenous adstocked/saturated spend impacts.
    """

    name = "varx"

    def __init__(self, maxlags: int = 2) -> None:
        self.maxlags = maxlags
        self.endog_cols_ = ["log_revenue", "log_organic"]
        self.exog_cols_: list[str] = []
        self.res_ = None
        self.residuals_: np.ndarray = np.array([])
        self.lag_order_: int = 1
        self.y_org_mean_: float = 0.0

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray | pd.Series,
        organic_sessions: np.ndarray | pd.Series | None = None,
    ) -> "VARXRevenueModel":
        self.exog_cols_ = list(X.columns)
        yv = np.asarray(y, dtype=float)
        if organic_sessions is None:
            # Fallback: lag-smoothed revenue proxy so base fit(X, y) interface works in CV
            org_log = pd.Series(yv).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
        else:
            org_log = np.log(np.maximum(np.asarray(organic_sessions, dtype=float), 1.0))
        self.y_org_mean_ = float(np.mean(org_log))
        endog = np.column_stack([yv, org_log])
        exog = X[self.exog_cols_].to_numpy(dtype=float)

        # Fit compact VARX(p) with exogenous controls (p=1 default for small-sample stability)
        p = min(self.maxlags, 1) if len(yv) < 120 else min(self.maxlags, 2)
        self.lag_order_ = p
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = VARMAX(endog, exog=exog, order=(p, 0), trend="c")
            self.res_ = model.fit(disp=False, maxiter=200)
        self.residuals_ = np.asarray(self.res_.resid[:, 0], dtype=float)
        return self

    def predict(self, X: pd.DataFrame) -> PredictionResult:
        if self.res_ is None:
            raise RuntimeError("VARXRevenueModel must be fitted first.")
        exog = X[self.exog_cols_].to_numpy(dtype=float)
        fc = self.res_.get_forecast(steps=len(X), exog=exog)
        mean = np.asarray(fc.predicted_mean[:, 0], dtype=float)
        var = np.asarray(fc.var_pred_mean[:, 0, 0], dtype=float)
        se = np.sqrt(np.maximum(var, 1e-8))
        return intervals_from_gaussian(mean, se, metadata={"model": self.name, "lag_order": self.lag_order_})

    def get_residuals(self) -> np.ndarray:
        return self.residuals_.copy()


def run_var_granger_and_irf(
    df_train: pd.DataFrame,
    channels: list[str],
    maxlags: int = 3,
    irf_horizon: int = 10,
) -> dict[str, Any]:
    """Fit reduced-form VAR on [log_revenue, standardized log(spend)] to test:

    1. Granger causality: channel spend -> log_revenue (predictive precedence)
    2. Reverse Granger causality: log_revenue -> channel spend (endogeneity / cannibalization signal!)
    3. Orthogonalized Impulse Response Function (IRF) of log_revenue to a 1-SD spend shock
       (empirical, non-parametric recovery of the adstock carryover curve!)
    """
    data = pd.DataFrame({"log_revenue": df_train["log_revenue"].to_numpy(dtype=float)})
    for ch in channels:
        s = np.log1p(np.maximum(df_train[f"spend_{ch}"].to_numpy(dtype=float), 0.0))
        sd = float(np.std(s))
        data[ch] = (s - float(np.mean(s))) / (sd if sd > 1e-8 else 1.0)

    # First-difference log_revenue to ensure stationarity in reduced-form VAR tests
    # while keeping standardized spend (or levels with trend)
    var_data = data.copy()
    var_data["d_log_revenue"] = var_data["log_revenue"].diff()
    var_data = var_data.drop(columns=["log_revenue"]).dropna().reset_index(drop=True)

    # Select lag via BIC/AIC capped cleanly to avoid overparameterization
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        var_model = VAR(var_data)
        sel = var_model.select_order(maxlags=maxlags)
        p = int(sel.selected_orders.get("aic", 2) or 2)
        p = int(np.clip(p, 1, maxlags))
        res = var_model.fit(p)

    # Granger causality table (both directions!)
    granger_rows: list[dict[str, Any]] = []
    for ch in channels:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fwd = res.test_causality("d_log_revenue", [ch], kind="f")
            rev = res.test_causality(ch, ["d_log_revenue"], kind="f")
        granger_rows.append(
            {
                "channel": ch,
                "var_lag_order": p,
                "fwd_f_stat": round(float(fwd.test_statistic), 3),
                "fwd_pvalue": round(float(fwd.pvalue), 4),
                "spend_granger_causes_rev": bool(fwd.pvalue < 0.05),
                "rev_f_stat": round(float(rev.test_statistic), 3),
                "rev_pvalue": round(float(rev.pvalue), 4),
                "rev_granger_causes_spend": bool(rev.pvalue < 0.05),
            }
        )

    # Orthogonalized IRF using bivariate VARs (robust ordering: spend -> d_log_revenue)
    # so empirical adstock curve isn't obscured by cross-channel collinearity
    irf_curves: dict[str, dict[str, list[float]]] = {}
    for ch in channels:
        biv = pd.DataFrame({ch: var_data[ch].to_numpy(), "d_log_revenue": var_data["d_log_revenue"].to_numpy()})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            biv_res = VAR(biv).fit(maxlags=p)
            irf_obj = biv_res.irf(irf_horizon)
            # Cumulative response of d_log_revenue == level response of log_revenue!
            orth = np.asarray(irf_obj.orth_irfs[:, 1, 0], dtype=float)
            cum_resp = np.cumsum(orth)
            # Analytical asymptotic SEs on orthogonalized IRF
            err = np.asarray(irf_obj.stderr(orth=True)[:, 1, 0], dtype=float)
            cum_se = np.sqrt(np.cumsum(err**2))
        irf_curves[ch] = {
            "horizon": list(range(irf_horizon + 1)),
            "irf_diff": [round(float(v), 5) for v in orth],
            "cum_log_rev": [round(float(v), 5) for v in cum_resp],
            "cum_lower_95": [round(float(v - 1.96 * s), 5) for v, s in zip(cum_resp, cum_se)],
            "cum_upper_95": [round(float(v + 1.96 * s), 5) for v, s in zip(cum_resp, cum_se)],
        }

    return {
        "lag_order": p,
        "granger_table": granger_rows,
        "irf_curves": irf_curves,
    }
