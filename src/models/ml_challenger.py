"""ML challenger: HistGradientBoostingRegressor with empirical quantile intervals.

Included honestly to test whether a flexible tree-based ML model beats structured
causal time series models on rolling-origin CV (and explain why trees struggle with
trend extrapolation, smooth Hill saturation, and counterfactual intervals).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.models.base import BaseCausalTimeSeriesModel, PredictionResult


class MLChallengerModel(BaseCausalTimeSeriesModel):
    """Gradient boosting point + quantile regressors (q=0.025, 0.05, 0.10, 0.90, 0.95, 0.975)."""

    name = "ml_hgb_challenger"

    def __init__(
        self,
        max_depth: int = 3,
        learning_rate: float = 0.05,
        max_iter: int = 160,
        min_samples_leaf: int = 8,
        seed: int = 42,
    ) -> None:
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.cols_: list[str] = []
        self.point_model_: HistGradientBoostingRegressor | None = None
        self.q_models_: dict[float, HistGradientBoostingRegressor] = {}
        self.residuals_: np.ndarray = np.array([])
        self.resid_sd_: float = 0.05

    def _make_reg(self, loss: str = "squared_error", quantile: float | None = None) -> HistGradientBoostingRegressor:
        kwargs: dict = {
            "loss": loss,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "max_iter": self.max_iter,
            "min_samples_leaf": self.min_samples_leaf,
            "random_state": self.seed,
            "l2_regularization": 0.5,
        }
        if quantile is not None:
            kwargs["quantile"] = quantile
        return HistGradientBoostingRegressor(**kwargs)

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> "MLChallengerModel":
        self.cols_ = list(X.columns)
        Xm = X[self.cols_].to_numpy(dtype=float)
        yv = np.asarray(y, dtype=float)
        self.point_model_ = self._make_reg(loss="squared_error").fit(Xm, yv)
        fitted = self.point_model_.predict(Xm)
        self.residuals_ = yv - fitted
        self.resid_sd_ = float(np.std(self.residuals_, ddof=1))

        # Fit outer quantiles directly; enforce monotonicity at predict time
        for q in (0.025, 0.05, 0.10, 0.90, 0.95, 0.975):
            self.q_models_[q] = self._make_reg(loss="quantile", quantile=q).fit(Xm, yv)
        return self

    def predict(self, X: pd.DataFrame) -> PredictionResult:
        if self.point_model_ is None:
            raise RuntimeError("MLChallengerModel must be fitted first.")
        Xm = X[self.cols_].to_numpy(dtype=float)
        mean = self.point_model_.predict(Xm)
        # Blend tree quantile predictions with tiny residual-floor width to avoid degenerate collapse
        l95 = np.minimum(self.q_models_[0.025].predict(Xm), mean - 0.5 * self.resid_sd_)
        l90 = np.minimum(self.q_models_[0.05].predict(Xm), mean - 0.35 * self.resid_sd_)
        l80 = np.minimum(self.q_models_[0.10].predict(Xm), mean - 0.25 * self.resid_sd_)
        u80 = np.maximum(self.q_models_[0.90].predict(Xm), mean + 0.25 * self.resid_sd_)
        u90 = np.maximum(self.q_models_[0.95].predict(Xm), mean + 0.35 * self.resid_sd_)
        u95 = np.maximum(self.q_models_[0.975].predict(Xm), mean + 0.5 * self.resid_sd_)
        # Enforce non-crossing
        l90 = np.maximum(l90, l95)
        l80 = np.maximum(l80, l90)
        u90 = np.minimum(u90, u95)
        u80 = np.minimum(u80, u90)
        return PredictionResult(
            mean=mean,
            lower_80=l80,
            upper_80=u80,
            lower_90=l90,
            upper_90=u90,
            lower_95=l95,
            upper_95=u95,
            draws=None,
            metadata={"model": self.name},
        )

    def get_residuals(self) -> np.ndarray:
        return self.residuals_.copy()
