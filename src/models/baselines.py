"""Baseline models: Seasonal Naive, Naive OLS (spurious precision demo), Last-Click heuristic."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.models.base import BaseCausalTimeSeriesModel, PredictionResult, intervals_from_gaussian


class SeasonalNaiveModel(BaseCausalTimeSeriesModel):
    """Last-year-same-week seasonal naive forecast with historical residual variance."""

    name = "seasonal_naive"

    def __init__(self, season_length: int = 52) -> None:
        self.season_length = season_length
        self.y_train_: np.ndarray = np.array([])
        self.residuals_: np.ndarray = np.array([])
        self.sigma_: float = 0.1

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> "SeasonalNaiveModel":
        arr = np.asarray(y, dtype=float)
        self.y_train_ = arr.copy()
        s = self.season_length
        if len(arr) > s:
            self.residuals_ = arr[s:] - arr[:-s]
            self.sigma_ = float(np.std(self.residuals_, ddof=1))
        else:
            self.residuals_ = arr - arr.mean()
            self.sigma_ = float(np.std(self.residuals_, ddof=1))
        return self

    def predict(self, X: pd.DataFrame) -> PredictionResult:
        h = len(X)
        s = self.season_length
        preds = np.empty(h, dtype=float)
        for i in range(h):
            idx = len(self.y_train_) - s + (i % s)
            preds[i] = self.y_train_[idx] if idx >= 0 else float(self.y_train_[-1])
        # Variance scales mildly across forecast steps inside season
        se = np.full(h, self.sigma_, dtype=float)
        return intervals_from_gaussian(preds, se, metadata={"model": self.name})

    def get_residuals(self) -> np.ndarray:
        return self.residuals_.copy()


class NaiveOLSModel(BaseCausalTimeSeriesModel):
    """Standard OLS ignoring residual autocorrelation — demonstrates 'spurious precision'."""

    name = "naive_ols"

    def __init__(self) -> None:
        self.res_ = None
        self.cols_: list[str] = []
        self.residuals_: np.ndarray = np.array([])

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> "NaiveOLSModel":
        self.cols_ = list(X.columns)
        Xc = sm.add_constant(X[self.cols_].to_numpy(dtype=float), has_constant="add")
        yv = np.asarray(y, dtype=float)
        self.res_ = sm.OLS(yv, Xc).fit()
        self.residuals_ = np.asarray(self.res_.resid, dtype=float)
        return self

    def predict(self, X: pd.DataFrame) -> PredictionResult:
        if self.res_ is None:
            raise RuntimeError("NaiveOLSModel must be fitted first.")
        Xc = sm.add_constant(X[self.cols_].to_numpy(dtype=float), has_constant="add")
        pred = self.res_.get_prediction(Xc)
        mean = np.asarray(pred.predicted_mean, dtype=float)
        se = np.asarray(pred.se_obs, dtype=float)
        return intervals_from_gaussian(mean, se, metadata={"model": self.name, "r2": float(self.res_.rsquared)})

    def get_residuals(self) -> np.ndarray:
        return self.residuals_.copy()

    def get_coefficients(self) -> pd.DataFrame:
        if self.res_ is None:
            return super().get_coefficients()
        names = ["const"] + self.cols_
        params = np.asarray(self.res_.params, dtype=float)
        bse = np.asarray(self.res_.bse, dtype=float)
        ci = np.asarray(self.res_.conf_int(alpha=0.05), dtype=float)
        pvals = np.asarray(self.res_.pvalues, dtype=float)
        return pd.DataFrame(
            {
                "feature": names,
                "estimate": params,
                "se": bse,
                "lower_95": ci[:, 0],
                "upper_95": ci[:, 1],
                "pvalue": pvals,
            }
        )


def compute_last_click_summary(nat_df: pd.DataFrame, channels: list[str]) -> pd.DataFrame:
    """Summarize naive last-click attribution vs spend share (business baseline)."""
    total_rev = float(nat_df["revenue"].sum())
    total_spend = float(sum(nat_df[f"spend_{c}"].sum() for c in channels))
    total_clicks = float(sum(nat_df[f"clicks_{c}"].sum() for c in channels))
    rows = []
    for ch in channels:
        lc_rev = float(nat_df[f"last_click_revenue_{ch}"].sum())
        sp = float(nat_df[f"spend_{ch}"].sum())
        clk = float(nat_df[f"clicks_{ch}"].sum())
        rows.append(
            {
                "channel": ch,
                "spend_usd": sp,
                "spend_share": sp / max(total_spend, 1.0),
                "click_share": clk / max(total_clicks, 1.0),
                "last_click_rev_usd": lc_rev,
                "last_click_share": lc_rev / max(total_rev, 1.0),
                "last_click_roas": lc_rev / max(sp, 1.0),
            }
        )
    return pd.DataFrame(rows)
