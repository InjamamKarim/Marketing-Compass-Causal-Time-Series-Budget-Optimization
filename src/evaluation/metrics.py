"""Point, probabilistic, quantile, and causal lift recovery metrics."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from src.models.base import PredictionResult


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    e = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean(e**2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    e = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(e)))


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    denom = np.maximum((np.abs(yt) + np.abs(yp)) * 0.5, 1e-8)
    return float(100.0 * np.mean(np.abs(yt - yp) / denom))


def mase(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    season_length: int = 52,
) -> float:
    """Mean Absolute Scaled Error relative to in-sample seasonal naive MAE."""
    yt_hist = np.asarray(y_train, dtype=float)
    if len(yt_hist) > season_length:
        scale = float(np.mean(np.abs(yt_hist[season_length:] - yt_hist[:-season_length])))
    else:
        scale = float(np.mean(np.abs(np.diff(yt_hist))))
    scale = max(scale, 1e-8)
    return mae(y_true, y_pred) / scale


def pinball_loss(y_true: np.ndarray, y_q: np.ndarray, quantile: float) -> float:
    """Check / pinball loss for a single quantile q in (0, 1)."""
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must be in (0, 1), got {quantile}")
    diff = np.asarray(y_true, dtype=float) - np.asarray(y_q, dtype=float)
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def crps_gaussian(y_true: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> float:
    """Closed-form CRPS for Normal(mean, sd^2) predictive distributions."""
    yt = np.asarray(y_true, dtype=float)
    mu = np.asarray(mean, dtype=float)
    sig = np.maximum(np.asarray(sd, dtype=float), 1e-8)
    z = (yt - mu) / sig
    vals = sig * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    return float(np.mean(vals))


def crps_ensemble(y_true: np.ndarray, draws: np.ndarray) -> float:
    """Exact empirical CRPS for sample matrix draws of shape (S, H)."""
    yt = np.asarray(y_true, dtype=float)
    X = np.asarray(draws, dtype=float)
    S, H = X.shape
    scores = np.empty(H, dtype=float)
    for t in range(H):
        xs = np.sort(X[:, t])
        term1 = float(np.mean(np.abs(xs - yt[t])))
        # O(S log S) exact pairwise dispersion: E|X - X'| = (2 / S^2) * sum_i xs_i * (2*i - S - 1)
        idx = np.arange(1, S + 1, dtype=float)
        term2 = float((2.0 / (S * S)) * np.sum(xs * (2.0 * idx - S - 1.0)))
        scores[t] = term1 - 0.5 * term2
    return float(np.mean(scores))


def picp(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Prediction Interval Coverage Probability in [0, 1]."""
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    return float(np.mean((yt >= lo) & (yt <= hi)))


def mpiw(lower: np.ndarray, upper: np.ndarray) -> float:
    """Mean Prediction Interval Width."""
    return float(np.mean(np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)))


def evaluate_prediction(
    y_true: np.ndarray,
    pred: PredictionResult,
    y_train: np.ndarray,
    season_length: int = 52,
) -> dict[str, float]:
    """Compute unified point + probabilistic + interval metrics on a prediction result."""
    yt = np.asarray(y_true, dtype=float)
    p10, p50, p90 = pred.lower_80, pred.mean, pred.upper_80
    pb_mean = float(
        np.mean(
            [
                pinball_loss(yt, p10, 0.10),
                pinball_loss(yt, p50, 0.50),
                pinball_loss(yt, p90, 0.90),
            ]
        )
    )
    if pred.draws is not None:
        crps_val = crps_ensemble(yt, pred.draws)
    else:
        approx_sd = np.maximum((pred.upper_90 - pred.lower_90) / (2.0 * 1.6448536269), 1e-8)
        crps_val = crps_gaussian(yt, pred.mean, approx_sd)

    return {
        "rmse": rmse(yt, pred.mean),
        "mae": mae(yt, pred.mean),
        "smape": smape(yt, pred.mean),
        "mase": mase(yt, pred.mean, y_train, season_length=season_length),
        "pinball": pb_mean,
        "crps": crps_val,
        "picp_80": picp(yt, pred.lower_80, pred.upper_80),
        "picp_90": picp(yt, pred.lower_90, pred.upper_90),
        "picp_95": picp(yt, pred.lower_95, pred.upper_95),
        "mpiw_95": mpiw(pred.lower_95, pred.upper_95),
    }


def lift_estimation_error(true_lift: float, est_lift: float) -> dict[str, float]:
    """Absolute, relative %, and signed bias of estimated causal lift vs ground truth."""
    bias = est_lift - true_lift
    rel_err = abs(bias) / max(abs(true_lift), 1.0) * 100.0
    return {
        "bias_usd": round(float(bias), 2),
        "abs_error_usd": round(float(abs(bias)), 2),
        "rel_error_pct": round(float(rel_err), 2),
    }
