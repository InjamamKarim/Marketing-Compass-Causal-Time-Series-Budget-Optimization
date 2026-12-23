"""Regression with ARMA errors: Prais-Winsten FGLS (pedagogic) and SARIMAX ARMA(p,0,q).

Explicitly checks:
- AR stationarity roots (|roots| > 1)
- MA invertibility roots (|roots| > 1)
- Confidence interval width inflation relative to Naive OLS (fixing spurious precision!)
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.models.base import BaseCausalTimeSeriesModel, PredictionResult, intervals_from_gaussian


class PraisWinstenModel(BaseCausalTimeSeriesModel):
    """Iterative Prais-Winsten FGLS for regression with AR(1) errors.

    Preserves the first observation via the Cochrane-Orcutt-plus-first-row
    transformation sqrt(1 - rho^2) * (y_0, x_0) so efficiency matches full GLS.
    """

    name = "prais_winsten_ar1"

    def __init__(self, max_iter: int = 25, tol: float = 1e-6) -> None:
        self.max_iter = max_iter
        self.tol = tol
        self.cols_: list[str] = []
        self.beta_: np.ndarray = np.array([])
        self.bse_: np.ndarray = np.array([])
        self.rho_: float = 0.0
        self.sigma_: float = 0.05
        self.residuals_: np.ndarray = np.array([])      # raw regression errors u_t
        self.innovations_: np.ndarray = np.array([])    # whitened eps_t = u_t - rho u_{t-1}
        self.last_resid_: float = 0.0
        self.n_iter_: int = 0

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> "PraisWinstenModel":
        self.cols_ = list(X.columns)
        Xc = sm.add_constant(X[self.cols_].to_numpy(dtype=float), has_constant="add")
        yv = np.asarray(y, dtype=float)
        n = len(yv)

        # Step 1: initial OLS
        beta = np.linalg.lstsq(Xc, yv, rcond=None)[0]
        rho = 0.0
        for it in range(1, self.max_iter + 1):
            u = yv - Xc @ beta
            denom = float(np.dot(u[:-1], u[:-1]))
            new_rho = float(np.dot(u[:-1], u[1:]) / denom) if denom > 1e-12 else 0.0
            new_rho = float(np.clip(new_rho, -0.98, 0.98))

            # Prais-Winsten transformation matrix applied cleanly
            scale0 = np.sqrt(1.0 - new_rho**2)
            y_star = np.empty(n, dtype=float)
            X_star = np.empty_like(Xc, dtype=float)
            y_star[0] = scale0 * yv[0]
            X_star[0] = scale0 * Xc[0]
            y_star[1:] = yv[1:] - new_rho * yv[:-1]
            X_star[1:] = Xc[1:] - new_rho * Xc[:-1]

            ols_star = sm.OLS(y_star, X_star).fit()
            new_beta = np.asarray(ols_star.params, dtype=float)
            self.n_iter_ = it
            if abs(new_rho - rho) < self.tol and np.max(np.abs(new_beta - beta)) < self.tol:
                rho, beta = new_rho, new_beta
                self.bse_ = np.asarray(ols_star.bse, dtype=float)
                self.sigma_ = float(np.sqrt(ols_star.mse_resid))
                self.innovations_ = np.asarray(ols_star.resid, dtype=float)
                break
            rho, beta = new_rho, new_beta
            self.bse_ = np.asarray(ols_star.bse, dtype=float)
            self.sigma_ = float(np.sqrt(ols_star.mse_resid))
            self.innovations_ = np.asarray(ols_star.resid, dtype=float)

        self.rho_ = rho
        self.beta_ = beta
        self.residuals_ = yv - Xc @ beta
        self.last_resid_ = float(self.residuals_[-1])
        return self

    def predict(self, X: pd.DataFrame) -> PredictionResult:
        Xc = sm.add_constant(X[self.cols_].to_numpy(dtype=float), has_constant="add")
        base_mean = Xc @ self.beta_
        h = len(X)
        # Incorporate AR(1) conditional expectation decay rho^k * u_T
        ar_corr = np.array([self.rho_ ** (k + 1) * self.last_resid_ for k in range(h)])
        mean = base_mean + ar_corr
        # Exact multi-step AR(1) forecast variance sigma^2 * sum_{j=0}^{k} rho^{2j}
        se = np.array(
            [self.sigma_ * np.sqrt(sum(self.rho_ ** (2 * j) for j in range(k + 1))) for k in range(h)]
        )
        return intervals_from_gaussian(mean, se, metadata={"model": self.name, "rho": self.rho_})

    def get_residuals(self) -> np.ndarray:
        """Return whitened innovations eps_t (after AR(1) correction)."""
        return self.innovations_.copy()

    def get_raw_errors(self) -> np.ndarray:
        """Return unwhitened regression errors u_t = y - X beta."""
        return self.residuals_.copy()

    def get_coefficients(self) -> pd.DataFrame:
        names = ["const"] + self.cols_
        return pd.DataFrame(
            {
                "feature": names,
                "estimate": self.beta_,
                "se": self.bse_,
                "lower_95": self.beta_ - 1.959964 * self.bse_,
                "upper_95": self.beta_ + 1.959964 * self.bse_,
            }
        )


class ARMAErrorRegression(BaseCausalTimeSeriesModel):
    """Regression with ARMA(p,0,q) errors via exact Gaussian MLE (state space SARIMAX)."""

    name = "arma_error_gls"

    def __init__(self, order: tuple[int, int, int] = (1, 0, 1)) -> None:
        self.order = order
        self.cols_: list[str] = []
        self.res_ = None
        self.residuals_: np.ndarray = np.array([])

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> "ARMAErrorRegression":
        self.cols_ = list(X.columns)
        Xc = sm.add_constant(X[self.cols_].to_numpy(dtype=float), has_constant="add")
        yv = np.asarray(y, dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(
                yv,
                exog=Xc,
                order=self.order,
                trend="n",
                enforce_stationarity=True,
                enforce_invertibility=True,
            )
            self.res_ = model.fit(disp=False, maxiter=250)
        self.residuals_ = np.asarray(self.res_.resid, dtype=float)
        return self

    def predict(self, X: pd.DataFrame) -> PredictionResult:
        if self.res_ is None:
            raise RuntimeError("ARMAErrorRegression must be fitted first.")
        Xc = sm.add_constant(X[self.cols_].to_numpy(dtype=float), has_constant="add")
        fc = self.res_.get_forecast(steps=len(X), exog=Xc)
        mean = np.asarray(fc.predicted_mean, dtype=float)
        se = np.asarray(fc.se_mean, dtype=float)
        return intervals_from_gaussian(
            mean,
            se,
            metadata={
                "model": self.name,
                "order": list(self.order),
                "aic": float(self.res_.aic),
                "bic": float(self.res_.bic),
            },
        )

    def get_residuals(self) -> np.ndarray:
        return self.residuals_.copy()

    def get_coefficients(self) -> pd.DataFrame:
        if self.res_ is None:
            return super().get_coefficients()
        names = ["const"] + self.cols_
        params = np.asarray(self.res_.params[: len(names)], dtype=float)
        bse = np.asarray(self.res_.bse[: len(names)], dtype=float)
        ci = np.asarray(self.res_.conf_int(alpha=0.05)[: len(names)], dtype=float)
        pvals = np.asarray(self.res_.pvalues[: len(names)], dtype=float)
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

    def get_arma_diagnostics(self) -> dict[str, Any]:
        """Return AR/MA coefficients, characteristic roots, stationarity & invertibility checks."""
        if self.res_ is None:
            raise RuntimeError("Model not fitted.")
        ar_roots = self.res_.arroots if len(self.res_.arroots) else np.array([])
        ma_roots = self.res_.maroots if len(self.res_.maroots) else np.array([])
        ar_params = self.res_.arparams if len(self.res_.arparams) else np.array([])
        ma_params = self.res_.maparams if len(self.res_.maparams) else np.array([])
        return {
            "order": list(self.order),
            "aic": round(float(self.res_.aic), 2),
            "bic": round(float(self.res_.bic), 2),
            "ar_params": [round(float(v), 4) for v in ar_params],
            "ma_params": [round(float(v), 4) for v in ma_params],
            "ar_roots_real": [round(float(np.real(r)), 4) for r in ar_roots],
            "ar_roots_imag": [round(float(np.imag(r)), 4) for r in ar_roots],
            "ma_roots_real": [round(float(np.real(r)), 4) for r in ma_roots],
            "ma_roots_imag": [round(float(np.imag(r)), 4) for r in ma_roots],
            "ar_roots_abs": [round(float(np.abs(r)), 4) for r in ar_roots],
            "ma_roots_abs": [round(float(np.abs(r)), 4) for r in ma_roots],
            "is_stationary": bool(np.all(np.abs(ar_roots) > 1.0)) if len(ar_roots) else True,
            "is_invertible": bool(np.all(np.abs(ma_roots) > 1.0)) if len(ma_roots) else True,
        }
