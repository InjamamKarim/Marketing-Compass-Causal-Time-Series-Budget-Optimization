"""Causal feature transformations (fit strictly on train) and helpers.

Includes:
- Strictly causal convex geometric adstock: a_t = (1 - theta) * x_t + theta * a_{t-1}
- Hill saturation curve: H(a; K, S) = a^S / (K^S + a^S)
- Analytical Hill derivative for budget optimization
- Fourier harmonic seasonal basis
- Train-only hyperparameter selector for (theta_c, K_c, S_c)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge


def geometric_adstock(x: np.ndarray, theta: float, normalized: bool = True) -> np.ndarray:
    """Apply strictly causal geometric adstock filter.

    When ``normalized=True`` (default), uses convex combination:
        a_t = (1 - theta) * x_t + theta * a_{t-1},  a_0 = (1 - theta) * x_0
    so that steady-state adstock equals steady-state spend in USD/week.
    Because a_t depends ONLY on x_0..x_t, zero future leakage is possible.
    """
    if not (0.0 <= theta < 1.0):
        raise ValueError(f"adstock theta must be in [0, 1), got {theta}")
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        raise ValueError("geometric_adstock expects a 1D array")
    out = np.empty_like(arr, dtype=float)
    weight = (1.0 - theta) if normalized else 1.0
    prev = 0.0
    for i, val in enumerate(arr):
        prev = weight * val + theta * prev
        out[i] = prev
    return out


def hill_saturation(a: np.ndarray, k: float, s: float = 1.3) -> np.ndarray:
    """Apply Hill saturation function H(a; K, S) = a^S / (K^S + a^S) in [0, 1)."""
    if k <= 0 or s <= 0:
        raise ValueError(f"Hill parameters must be positive; got k={k}, s={s}")
    arr = np.maximum(np.asarray(a, dtype=float), 0.0)
    # Numerically stable evaluation via ratio r = a / k
    r = np.where(arr > 0, arr / k, 0.0)
    # Clamp large ratios to avoid overflow while returning 1.0 identically
    r_pow = np.where(r > 1e6, np.inf, np.power(r, s))
    return np.where(np.isinf(r_pow), 1.0, r_pow / (1.0 + r_pow))


def hill_derivative(a: np.ndarray | float, k: float, s: float = 1.3) -> np.ndarray | float:
    """Analytical derivative dH(a; K, S) / da for smooth budget optimization."""
    scalar = np.ndim(a) == 0
    arr = np.maximum(np.asarray(a, dtype=float), 1e-9)
    r = arr / k
    r_s = np.power(np.minimum(r, 1e6), s)
    denom = (1.0 + r_s) ** 2
    dh = s * r_s / (arr * denom)
    return float(dh) if scalar else dh


def adstock_half_life(theta: float) -> float:
    """Carryover half-life in weeks for geometric decay parameter theta."""
    if theta <= 0.0:
        return 0.0
    return float(np.log(0.5) / np.log(theta))


def make_fourier_terms(
    week_idx: np.ndarray, period: float = 52.18, k: int = 3
) -> pd.DataFrame:
    """Build deterministic Fourier sin/cos seasonal harmonics."""
    t = np.asarray(week_idx, dtype=float)
    data: dict[str, np.ndarray] = {}
    for order in range(1, k + 1):
        angle = 2.0 * np.pi * order * t / period
        data[f"fourier_sin_{order}"] = np.sin(angle)
        data[f"fourier_cos_{order}"] = np.cos(angle)
    return pd.DataFrame(data)


@dataclass
class ChannelTransformParams:
    theta: float
    hill_k: float
    hill_s: float
    train_spend_mean: float
    train_spend_std: float


class MediaFeatureTransformer:
    """Causal adstock + Hill saturation transformer fit strictly on training data.

    Stores learned (theta_c, K_c, S_c) per channel and transforms future splits
    continuously using only past observed spend (carrying adstock state forward
    without peeking at future spend or future revenue).
    """

    def __init__(
        self,
        channels: list[str],
        control_cols: list[str],
        adstock_grid: list[float] | None = None,
        hill_k_quantiles: list[float] | None = None,
        hill_s_grid: list[float] | None = None,
        fourier_k: int = 3,
        seasonal_period: float = 52.18,
        include_fourier: bool = True,
        include_trend: bool = True,
        ridge_alpha: float = 0.005,
    ) -> None:
        self.channels = list(channels)
        self.control_cols = list(control_cols)
        self.adstock_grid = adstock_grid or [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75]
        self.hill_k_quantiles = hill_k_quantiles or [0.40, 0.75, 1.15, 1.65, 2.20]
        self.hill_s_grid = hill_s_grid or [1.10, 1.35, 1.65]
        self.fourier_k = fourier_k
        self.seasonal_period = seasonal_period
        self.include_fourier = include_fourier
        self.include_trend = include_trend
        self.ridge_alpha = ridge_alpha

        self.params_: dict[str, ChannelTransformParams] = {}
        self.control_means_: dict[str, float] = {}
        self.control_stds_: dict[str, float] = {}
        self.t_scale_: float = 1.0
        self.t_min_: float = 0.0
        self.fit_end_idx_: int | None = None
        self.is_fitted_: bool = False

    def _build_base_controls(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        if self.include_trend:
            w = df["week_idx"].to_numpy(dtype=float)
            if fit:
                self.t_min_ = float(w.min())
                self.t_scale_ = max(float(w.max() - w.min()), 1.0)
            out["trend_t"] = (w - self.t_min_) / self.t_scale_
        if self.include_fourier:
            ft = make_fourier_terms(
                df["week_idx"].to_numpy(dtype=float),
                period=self.seasonal_period,
                k=self.fourier_k,
            )
            ft.index = df.index
            out = pd.concat([out, ft], axis=1)
        for col in self.control_cols:
            vals = df[col].to_numpy(dtype=float)
            if fit:
                self.control_means_[col] = float(np.mean(vals))
                sd = float(np.std(vals))
                self.control_stds_[col] = sd if sd > 1e-8 else 1.0
            if col.startswith("holiday_") or col in {
                "bfcm",
                "christmas",
                "july4",
                "memorial_day",
                "labor_day",
                "back_to_school",
                "new_year",
                "is_holiday",
            }:
                out[col] = vals
            else:
                out[col] = (vals - self.control_means_[col]) / self.control_stds_[col]
        return out

    def fit(self, df_train: pd.DataFrame, y_train: np.ndarray | pd.Series) -> "MediaFeatureTransformer":
        """Fit adstock theta, Hill (K, S), and control scalers strictly on training rows.

        Uses coordinate ascent with non-negative media coefficient projection on the
        training residualized log-revenue (with gentle regularization to prevent
        overfitting on short training windows).
        """
        y = np.asarray(y_train, dtype=float)
        if len(y) != len(df_train):
            raise ValueError("df_train and y_train length mismatch")
        if not df_train["week_idx"].is_monotonic_increasing:
            df_train = df_train.sort_values("week_idx").reset_index(drop=True)

        base_df = self._build_base_controls(df_train, fit=True)
        # Always include smooth trend (linear + quadratic) + fourier inside hyperparameter selection nuisance basis
        nuisance_parts = [base_df]
        w = df_train["week_idx"].to_numpy(dtype=float)
        t_norm = (w - w.min()) / max(w.max() - w.min(), 1.0)
        if not self.include_trend:
            nuisance_parts.append(pd.DataFrame({"_t": t_norm}, index=df_train.index))
        nuisance_parts.append(pd.DataFrame({"_t2": (t_norm - 0.5) ** 2}, index=df_train.index))
        if not self.include_fourier:
            ft = make_fourier_terms(w, self.seasonal_period, self.fourier_k)
            ft.index = df_train.index
            nuisance_parts.append(ft)
        X_nuis = pd.concat(nuisance_parts, axis=1).to_numpy(dtype=float)
        X_nuis = np.column_stack([np.ones(len(y)), X_nuis])

        # Initialize each channel at median grid values
        spends = {ch: df_train[f"spend_{ch}"].to_numpy(dtype=float) for ch in self.channels}
        self.params_ = {}
        for ch in self.channels:
            x = spends[ch]
            mean_pos = float(np.mean(x[x > 0])) if np.any(x > 0) else 1.0
            self.params_[ch] = ChannelTransformParams(
                theta=0.35,
                hill_k=max(mean_pos, 1.0),
                hill_s=1.35,
                train_spend_mean=float(np.mean(x)),
                train_spend_std=max(float(np.std(x)), 1.0),
            )

        def _fit_score(media_mat: np.ndarray) -> float:
            # Score on FIRST-DIFFERENCED design (Δy = ΔX β + Δε) so latent random-walk
            # drift / AR(1) persistence cannot trick coordinate ascent into pushing theta -> 0.75!
            # Drop the constant column (column 0) after differencing.
            d_nuis = np.diff(X_nuis[:, 1:], axis=0)
            d_media = np.diff(media_mat, axis=0)
            d_y = np.diff(y)
            dX = np.hstack([d_nuis, d_media])
            pen = np.zeros(dX.shape[1])
            pen[: d_nuis.shape[1]] = 1e-4
            pen[d_nuis.shape[1] :] = self.ridge_alpha
            xtx = dX.T @ dX + np.diag(pen)
            beta = np.linalg.solve(xtx, dX.T @ d_y)
            # Soft penalty if any media beta turns strongly negative (marketing monotonicity)
            neg_pen = float(np.sum(np.minimum(beta[d_nuis.shape[1] :], 0.0) ** 2)) * 2.0
            resid = d_y - dX @ beta
            return float(np.mean(resid**2)) + neg_pen

        # Build current transformed matrix
        media_mat = np.column_stack(
            [
                hill_saturation(
                    geometric_adstock(spends[ch], self.params_[ch].theta),
                    self.params_[ch].hill_k,
                    self.params_[ch].hill_s,
                )
                for ch in self.channels
            ]
        )

        # Two passes of coordinate ascent over channels (fast, deterministic, interpretable)
        for _ in range(2):
            for j, ch in enumerate(self.channels):
                x = spends[ch]
                mean_pos = float(np.mean(x[x > 0])) if np.any(x > 0) else 1.0
                best_score = np.inf
                best_tuple = (
                    self.params_[ch].theta,
                    self.params_[ch].hill_k,
                    self.params_[ch].hill_s,
                )
                col_backup = media_mat[:, j].copy()
                for theta in self.adstock_grid:
                    ad = geometric_adstock(x, theta)
                    k_cands = [max(q * mean_pos, 1.0) for q in self.hill_k_quantiles]
                    for k_val in k_cands:
                        for s_val in self.hill_s_grid:
                            media_mat[:, j] = hill_saturation(ad, k_val, s_val)
                            score = _fit_score(media_mat) + 1e-6 * theta
                            if score < best_score:
                                best_score = score
                                best_tuple = (theta, k_val, s_val)
                media_mat[:, j] = col_backup
                self.params_[ch].theta, self.params_[ch].hill_k, self.params_[ch].hill_s = best_tuple
                media_mat[:, j] = hill_saturation(
                    geometric_adstock(x, best_tuple[0]), best_tuple[1], best_tuple[2]
                )

        self.fit_end_idx_ = int(df_train["week_idx"].max())
        self.is_fitted_ = True
        return self

    def transform(
        self,
        df: pd.DataFrame,
        history_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Transform spend & controls using fitted train-only parameters.

        If ``history_df`` is provided, adstock is warmed up using strictly earlier
        spend rows (``week_idx < df['week_idx'].min()``) so test/val predictions
        preserve realistic carryover without ever touching future rows.
        """
        if not self.is_fitted_:
            raise RuntimeError("MediaFeatureTransformer must be fitted before transform().")

        base = self._build_base_controls(df, fit=False)
        media_cols: dict[str, np.ndarray] = {}

        if history_df is not None and len(history_df) > 0:
            min_w = int(df["week_idx"].min())
            hist = history_df.loc[history_df["week_idx"] < min_w].sort_values("week_idx")
            combined_idx = pd.Index(range(len(hist) + len(df)))
            use_hist = len(hist) > 0
        else:
            hist = pd.DataFrame()
            use_hist = False

        for ch in self.channels:
            p = self.params_[ch]
            x_cur = df[f"spend_{ch}"].to_numpy(dtype=float)
            if use_hist:
                x_all = np.concatenate([hist[f"spend_{ch}"].to_numpy(dtype=float), x_cur])
                ad_all = geometric_adstock(x_all, p.theta)
                ad_cur = ad_all[len(hist) :]
            else:
                ad_cur = geometric_adstock(x_cur, p.theta)
            media_cols[f"media_{ch}"] = hill_saturation(ad_cur, p.hill_k, p.hill_s)

        media_df = pd.DataFrame(media_cols, index=df.index)
        return pd.concat([media_df, base], axis=1)

    def fit_transform(self, df_train: pd.DataFrame, y_train: np.ndarray | pd.Series) -> pd.DataFrame:
        return self.fit(df_train, y_train).transform(df_train)

    def media_feature_names(self) -> list[str]:
        return [f"media_{ch}" for ch in self.channels]

    def summary_table(self) -> pd.DataFrame:
        rows = []
        for ch, p in self.params_.items():
            rows.append(
                {
                    "channel": ch,
                    "theta_adstock": round(p.theta, 3),
                    "half_life_weeks": round(adstock_half_life(p.theta), 2),
                    "hill_k_usd": round(p.hill_k, 1),
                    "hill_s": round(p.hill_s, 2),
                    "train_mean_spend_usd": round(p.train_spend_mean, 1),
                }
            )
        return pd.DataFrame(rows)

    def clone_with_params(self, params: dict[str, ChannelTransformParams]) -> "MediaFeatureTransformer":
        """Create a copy with externally supplied fixed channel parameters (e.g. sensitivity/oracle)."""
        clone = MediaFeatureTransformer(
            channels=self.channels,
            control_cols=self.control_cols,
            fourier_k=self.fourier_k,
            seasonal_period=self.seasonal_period,
            include_fourier=self.include_fourier,
            include_trend=self.include_trend,
        )
        clone.params_ = {k: ChannelTransformParams(**v.__dict__) for k, v in params.items()}
        clone.control_means_ = dict(self.control_means_)
        clone.control_stds_ = dict(self.control_stds_)
        clone.t_min_ = self.t_min_
        clone.t_scale_ = self.t_scale_
        clone.fit_end_idx_ = self.fit_end_idx_
        clone.is_fitted_ = True
        return clone

    def transform_single_channel_spend(
        self,
        channel: str,
        spend_series: np.ndarray,
        theta_override: float | None = None,
        k_override: float | None = None,
        s_override: float | None = None,
    ) -> np.ndarray:
        """Transform a counterfactual spend trajectory for one channel."""
        p = self.params_[channel]
        theta = p.theta if theta_override is None else theta_override
        k = p.hill_k if k_override is None else k_override
        s = p.hill_s if s_override is None else s_override
        return hill_saturation(geometric_adstock(spend_series, theta), k, s)


def fit_joint_nonlinear_profile(
    df_train: pd.DataFrame,
    y_train: np.ndarray,
    channels: list[str],
    control_cols: list[str],
    fixed_theta: dict[str, float] | None = None,
    fourier_k: int = 3,
    seasonal_period: float = 52.18,
) -> dict[str, Any]:
    """Quick scipy profile refinement check returning log-likelihood across theta."""
    # Helper used for sensitivity checks on adstock decay
    base = make_fourier_terms(df_train["week_idx"].to_numpy(dtype=float), seasonal_period, fourier_k)
    t_vec = (df_train["week_idx"].to_numpy(dtype=float) - df_train["week_idx"].min()) / max(
        float(df_train["week_idx"].max() - df_train["week_idx"].min()), 1.0
    )
    parts = [pd.DataFrame({"intercept": 1.0, "trend": t_vec}, index=df_train.index)]
    base.index = df_train.index
    parts.append(base)
    for col in control_cols:
        v = df_train[col].to_numpy(dtype=float)
        sd = float(np.std(v))
        parts.append(pd.DataFrame({col: (v - v.mean()) / (sd if sd > 1e-8 else 1.0)}, index=df_train.index))
    X_nuis = pd.concat(parts, axis=1).to_numpy(dtype=float)
    y = np.asarray(y_train, dtype=float)
    thetas = fixed_theta or {ch: 0.35 for ch in channels}

    def obj(k_log: np.ndarray) -> float:
        cols = []
        for idx, ch in enumerate(channels):
            x = df_train[f"spend_{ch}"].to_numpy(dtype=float)
            ad = geometric_adstock(x, thetas[ch])
            cols.append(hill_saturation(ad, float(np.exp(k_log[idx])), 1.35))
        X = np.hstack([X_nuis, np.column_stack(cols)])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        return float(np.mean((y - X @ beta) ** 2))

    x0 = np.array([np.log(max(float(df_train[f"spend_{ch}"].mean()), 1.0)) for ch in channels])
    res = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 250})
    return {"mse": float(res.fun), "k_est": {ch: float(np.exp(res.x[i])) for i, ch in enumerate(channels)}}
