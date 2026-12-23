"""Shared interface and prediction container for all model families."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class PredictionResult:
    """Unified probabilistic forecast container (on modeled scale, e.g. log revenue)."""

    mean: np.ndarray
    lower_80: np.ndarray
    upper_80: np.ndarray
    lower_90: np.ndarray
    upper_90: np.ndarray
    lower_95: np.ndarray
    upper_95: np.ndarray
    draws: np.ndarray | None = None  # shape (n_draws, horizon) when available
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_original_scale(self) -> "PredictionResult":
        """Exponentiate log-scale predictions onto dollar revenue scale."""
        return PredictionResult(
            mean=np.exp(self.mean) if self.draws is None else np.mean(np.exp(self.draws), axis=0),
            lower_80=np.exp(self.lower_80),
            upper_80=np.exp(self.upper_80),
            lower_90=np.exp(self.lower_90),
            upper_90=np.exp(self.upper_90),
            lower_95=np.exp(self.lower_95),
            upper_95=np.exp(self.upper_95),
            draws=np.exp(self.draws) if self.draws is not None else None,
            metadata=dict(self.metadata),
        )


def intervals_from_draws(draws: np.ndarray, metadata: dict[str, Any] | None = None) -> PredictionResult:
    """Build PredictionResult directly from posterior predictive draws (S, H)."""
    return PredictionResult(
        mean=np.mean(draws, axis=0),
        lower_80=np.quantile(draws, 0.10, axis=0),
        upper_80=np.quantile(draws, 0.90, axis=0),
        lower_90=np.quantile(draws, 0.05, axis=0),
        upper_90=np.quantile(draws, 0.95, axis=0),
        lower_95=np.quantile(draws, 0.025, axis=0),
        upper_95=np.quantile(draws, 0.975, axis=0),
        draws=draws,
        metadata=metadata or {},
    )


def intervals_from_gaussian(
    mean: np.ndarray,
    se: np.ndarray,
    metadata: dict[str, Any] | None = None,
) -> PredictionResult:
    """Build PredictionResult from analytical Normal mean and forecast SD."""
    m = np.asarray(mean, dtype=float)
    s = np.maximum(np.asarray(se, dtype=float), 1e-8)
    return PredictionResult(
        mean=m,
        lower_80=m - 1.2815515655 * s,
        upper_80=m + 1.2815515655 * s,
        lower_90=m - 1.6448536269 * s,
        upper_90=m + 1.6448536269 * s,
        lower_95=m - 1.9599639845 * s,
        upper_95=m + 1.9599639845 * s,
        draws=None,
        metadata=metadata or {},
    )


class BaseCausalTimeSeriesModel(ABC):
    """Common interface implemented by every model family in the benchmark."""

    name: str = "base"

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> "BaseCausalTimeSeriesModel":
        """Fit model strictly on training split (X, y)."""

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> PredictionResult:
        """Predict future horizon rows X with calibrated uncertainty intervals."""

    @abstractmethod
    def get_residuals(self) -> np.ndarray:
        """Return in-sample residuals for ACF / Ljung-Box / CUSUM diagnostics."""

    def get_coefficients(self) -> pd.DataFrame:
        """Return estimated regression coefficients with CIs when applicable."""
        return pd.DataFrame(columns=["feature", "estimate", "se", "lower_95", "upper_95"])
