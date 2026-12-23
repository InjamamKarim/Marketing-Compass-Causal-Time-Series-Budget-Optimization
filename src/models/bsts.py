"""Exact Bayesian Structural Time Series (BSTS) & CausalImpact model.

Implements the Scott & Varian (2014) / Brodersen et al. (2015) architecture
from first principles using exact conjugate Gibbs sampling:
  1. Local linear trend + stochastic trigonometric Fourier seasonality
  2. Exact Durbin-Koopman (2002) simulation smoother for latent state trajectories
  3. Spike-and-slab Bayesian variable selection with Zellner's g-prior
     (George & McCulloch 1993), giving exact Posterior Inclusion Probabilities (PIP)
     and Bayesian Model Averaging (BMA) over regression coefficients
  4. Conjugate Inverse-Gamma variance updates
  5. Multi-chain Gelman-Rubin split R-hat & Effective Sample Size (ESS) diagnostics
  6. Posterior predictive counterfactual trajectories (CausalImpact inference)

Zero paid dependencies, deterministic seeding, verified numerically against
statsmodels Kalman smoother.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from src.models.base import BaseCausalTimeSeriesModel, PredictionResult, intervals_from_draws


def _build_state_space_matrices(
    n_harmonics: int,
    seasonal_period: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return observation vector Z (m,) and transition matrix T (m, m)."""
    dim = 2 + 2 * n_harmonics
    Z = np.zeros(dim, dtype=float)
    Z[0] = 1.0  # level mu_t
    T = np.zeros((dim, dim), dtype=float)
    T[0, 0] = 1.0
    T[0, 1] = 1.0
    T[1, 1] = 1.0

    for k in range(1, n_harmonics + 1):
        lam = 2.0 * np.pi * k / seasonal_period
        c, s = np.cos(lam), np.sin(lam)
        i = 2 + 2 * (k - 1)
        Z[i] = 1.0
        T[i, i] = c
        T[i, i + 1] = s
        T[i + 1, i] = -s
        T[i + 1, i + 1] = c

    return Z, T


def kalman_filter_smoother_mean(
    y: np.ndarray,
    Z: np.ndarray,
    T: np.ndarray,
    Q_diag: np.ndarray,
    sigma2_obs: float,
    a0: np.ndarray,
    P0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact univariate Kalman filter + RTS state smoother mean and variance diag.

    Returns (smoothed_means [n, m], smoothed_vars_diag [n, m]).
    """
    n = len(y)
    m = len(Z)
    Q = np.diag(Q_diag)

    a_pred = np.empty((n, m), dtype=float)
    P_pred = np.empty((n, m, m), dtype=float)
    a_filt = np.empty((n, m), dtype=float)
    P_filt = np.empty((n, m, m), dtype=float)

    a_cur = a0.copy()
    P_cur = P0.copy()

    I = np.eye(m, dtype=float)
    for t in range(n):
        a_pred[t] = a_cur
        P_pred[t] = P_cur

        v = y[t] - float(Z @ a_cur)
        Pz = P_cur @ Z
        F = max(float(Z @ Pz) + sigma2_obs, 1e-12)
        K = Pz / F

        a_u = a_cur + K * v
        # Joseph-stabilized covariance update for numerical symmetry
        IKZ = I - np.outer(K, Z)
        P_u = IKZ @ P_cur @ IKZ.T + sigma2_obs * np.outer(K, K)
        P_u = 0.5 * (P_u + P_u.T)

        a_filt[t] = a_u
        P_filt[t] = P_u

        if t < n - 1:
            a_cur = T @ a_u
            P_cur = T @ P_u @ T.T + Q
            P_cur = 0.5 * (P_cur + P_cur.T)

    # Rauch-Tung-Striebel backward smoother
    a_smooth = np.empty((n, m), dtype=float)
    P_smooth = np.empty((n, m, m), dtype=float)
    a_smooth[-1] = a_filt[-1]
    P_smooth[-1] = P_filt[-1]

    for t in range(n - 2, -1, -1):
        # Solve P_pred[t+1] @ G.T = T @ P_filt[t] cleanly without explicit inverse
        G = np.linalg.solve(P_pred[t + 1] + 1e-12 * I, T @ P_filt[t]).T
        a_smooth[t] = a_filt[t] + G @ (a_smooth[t + 1] - a_pred[t + 1])
        Ps = P_filt[t] + G @ (P_smooth[t + 1] - P_pred[t + 1]) @ G.T
        P_smooth[t] = 0.5 * (Ps + Ps.T)

    return a_smooth, np.diagonal(P_smooth, axis1=1, axis2=2).copy()


def durbin_koopman_draw(
    y: np.ndarray,
    Z: np.ndarray,
    T: np.ndarray,
    Q_diag: np.ndarray,
    sigma2_obs: float,
    a0: np.ndarray,
    P0: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw exact posterior state trajectory alpha_{0:n-1} | y via Durbin-Koopman (2002)."""
    n = len(y)
    m = len(Z)

    # 1. Simulate unconditional state & observations (alpha^+, y^+)
    chol_p0 = np.sqrt(np.maximum(np.diag(P0), 0.0))
    sqrt_q = np.sqrt(np.maximum(Q_diag, 0.0))
    sqrt_obs = float(np.sqrt(max(sigma2_obs, 1e-12)))

    alpha_plus = np.empty((n, m), dtype=float)
    alpha_plus[0] = a0 + chol_p0 * rng.standard_normal(m)
    for t in range(n - 1):
        alpha_plus[t + 1] = T @ alpha_plus[t] + sqrt_q * rng.standard_normal(m)
    y_plus = alpha_plus @ Z + sqrt_obs * rng.standard_normal(n)

    # 2. Smooth difference d = y - y^+ under zero prior mean a0 = 0
    d = y - y_plus
    a_smooth_d, _ = kalman_filter_smoother_mean(
        d, Z, T, Q_diag, sigma2_obs, np.zeros(m, dtype=float), P0
    )

    # 3. Exact posterior sample: alpha~ = alpha^+ + E[alpha | y - y^+; a0=0]
    return alpha_plus + a_smooth_d


def compute_split_rhat(chains: np.ndarray) -> float:
    """Compute split Gelman-Rubin R-hat diagnostic for shape (n_chains, n_draws)."""
    c, n = chains.shape
    half = n // 2
    if c < 2 or half < 4:
        return float("nan")
    split = np.vstack([chains[:, :half], chains[:, half : 2 * half]])
    m, k = split.shape
    chain_means = split.mean(axis=1)
    chain_vars = split.var(axis=1, ddof=1)
    W = float(chain_vars.mean())
    if W < 1e-16:
        return 1.0
    B = float(k * chain_means.var(ddof=1))
    var_hat = ((k - 1.0) / k) * W + (1.0 / k) * B
    return float(np.sqrt(max(var_hat / W, 1.0)))


def compute_ess(chains: np.ndarray) -> float:
    """Compute bulk effective sample size across chains via initial positive sequence."""
    c, n = chains.shape
    if n < 10:
        return float(c * n)
    ess_total = 0.0
    for ch in chains:
        x = ch - ch.mean()
        v = float(np.dot(x, x) / n)
        if v < 1e-16:
            ess_total += float(n)
            continue
        max_lag = min(n // 2, 100)
        acf = np.array([float(np.dot(x[:-k], x[k:]) / (n * v)) for k in range(1, max_lag + 1)])
        tau = 1.0
        for k in range(0, len(acf) - 1, 2):
            pair_sum = acf[k] + acf[k + 1]
            if pair_sum <= 0.0:
                break
            tau += 2.0 * pair_sum
        ess_total += float(n / max(tau, 1.0))
    return float(min(ess_total, float(c * n)))


def _sample_inverse_gamma(alpha: float, beta: float, rng: np.random.Generator) -> float:
    """Sample IG(alpha, beta) using 1 / Gamma(shape=alpha, scale=1/beta)."""
    b = max(beta, 1e-12)
    return float(1.0 / rng.gamma(shape=max(alpha, 1e-6), scale=1.0 / b))


@dataclass
class CausalImpactResult:
    """Counterfactual impact summary (Brodersen et al., 2015)."""

    post_dates: list[str]
    actual: np.ndarray
    pred_mean: np.ndarray
    pred_lower_95: np.ndarray
    pred_upper_95: np.ndarray
    point_effect_mean: np.ndarray
    point_effect_lower_95: np.ndarray
    point_effect_upper_95: np.ndarray
    cum_effect_mean: np.ndarray
    cum_effect_lower_95: np.ndarray
    cum_effect_upper_95: np.ndarray
    abs_effect_cum: float
    abs_effect_cum_lower_95: float
    abs_effect_cum_upper_95: float
    rel_effect_pct: float
    rel_effect_lower_95_pct: float
    rel_effect_upper_95_pct: float
    tail_prob_two_sided: float
    prob_causal_effect_pct: float
    counterfactual_draws: np.ndarray  # original scale if exponentiated


class BSTSModel(BaseCausalTimeSeriesModel):
    """Exact Bayesian Structural Time Series model with spike-and-slab regression."""

    name = "bsts_causal_impact"

    def __init__(
        self,
        n_harmonics: int = 3,
        seasonal_period: float = 52.18,
        n_chains: int = 4,
        n_warmup: int = 500,
        n_samples: int = 500,
        zellner_g: float = 50.0,
        prior_inclusion_prob: float | dict[str, float] = 0.65,
        level_ig_a: float = 3.0,
        level_ig_b: float = 0.0004,
        slope_ig_a: float = 3.0,
        slope_ig_b: float = 0.00001,
        season_ig_a: float = 3.0,
        season_ig_b: float = 0.00015,
        obs_ig_a: float = 3.0,
        obs_ig_b: float = 0.0012,
        include_slope: bool = True,
        seed: int = 42,
    ) -> None:
        self.n_harmonics = n_harmonics
        self.seasonal_period = seasonal_period
        self.n_chains = n_chains
        self.n_warmup = n_warmup
        self.n_samples = n_samples
        self.zellner_g = zellner_g
        self.prior_inclusion_prob = prior_inclusion_prob
        self.level_ig_a = level_ig_a
        self.level_ig_b = level_ig_b
        self.slope_ig_a = slope_ig_a
        self.slope_ig_b = slope_ig_b
        self.season_ig_a = season_ig_a
        self.season_ig_b = season_ig_b
        self.obs_ig_a = obs_ig_a
        self.obs_ig_b = obs_ig_b
        self.include_slope = include_slope
        self.seed = seed

        # Fitted attributes
        self.cols_: list[str] = []
        self.x_mean_: np.ndarray = np.array([])
        self.x_std_: np.ndarray = np.array([])
        self.y_mean_: float = 0.0
        self.Z_: np.ndarray = np.array([])
        self.T_: np.ndarray = np.array([])
        self.beta_draws_: np.ndarray = np.array([])         # (S, p) on UN-standardized X scale
        self.gamma_draws_: np.ndarray = np.array([])        # (S, p) binary inclusion indicators
        self.beta_chains_: np.ndarray = np.array([])        # (C, n_samples, p) for R-hat/ESS
        self.sigma_obs_draws_: np.ndarray = np.array([])    # (S,)
        self.sigma_level_draws_: np.ndarray = np.array([])  # (S,)
        self.sigma_slope_draws_: np.ndarray = np.array([])  # (S,)
        self.sigma_season_draws_: np.ndarray = np.array([]) # (S,)
        self.alpha_last_draws_: np.ndarray = np.array([])   # (S, m)
        self.state_mean_: np.ndarray = np.array([])         # (n, m)
        self.level_mean_: np.ndarray = np.array([])         # (n,)
        self.season_mean_: np.ndarray = np.array([])        # (n,)
        self.intercept_shift_draws_: np.ndarray = np.array([])
        self.y_train_: np.ndarray = np.array([])
        self.X_train_raw_: np.ndarray = np.array([])
        self.residuals_: np.ndarray = np.array([])
        self.diagnostics_: dict[str, Any] = {}

    def _prior_probs(self, cols: list[str]) -> np.ndarray:
        if isinstance(self.prior_inclusion_prob, dict):
            return np.array([float(self.prior_inclusion_prob.get(c, 0.5)) for c in cols], dtype=float)
        return np.full(len(cols), float(self.prior_inclusion_prob), dtype=float)

    def _collapsed_log_marg(
        self,
        w: np.ndarray,
        X_std: np.ndarray,
        gamma: np.ndarray,
        g: float,
    ) -> float:
        """Exact collapsed log marginal likelihood log p(w | gamma) under Zellner's g-prior."""
        n = len(w)
        idx = np.flatnonzero(gamma)
        k = len(idx)
        wtw = float(np.dot(w, w))
        if k == 0:
            ssr = wtw
        else:
            Xg = X_std[:, idx]
            xtx = Xg.T @ Xg + 1e-6 * np.eye(k)
            xtw = Xg.T @ w
            coef_ols = np.linalg.solve(xtx, xtw)
            # Posterior shrinkage factor g / (g + 1)
            quad = (g / (g + 1.0)) * float(np.dot(xtw, coef_ols))
            ssr = max(wtw - quad, 0.0)
        return (
            -0.5 * k * np.log(g + 1.0)
            - (self.obs_ig_a + 0.5 * n) * np.log(self.obs_ig_b + 0.5 * ssr)
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> "BSTSModel":
        """Run multi-chain exact Gibbs sampler (Durbin-Koopman + spike-and-slab)."""
        self.cols_ = list(X.columns)
        p = len(self.cols_)
        yv = np.asarray(y, dtype=float)
        n = len(yv)
        self.y_train_ = yv.copy()
        self.y_mean_ = float(np.mean(yv))

        X_raw = X[self.cols_].to_numpy(dtype=float) if p > 0 else np.zeros((n, 0), dtype=float)
        self.X_train_raw_ = X_raw.copy()
        if p > 0:
            self.x_mean_ = X_raw.mean(axis=0)
            sd = X_raw.std(axis=0)
            self.x_std_ = np.where(sd > 1e-8, sd, 1.0)
            X_std = (X_raw - self.x_mean_) / self.x_std_
        else:
            self.x_mean_ = np.array([])
            self.x_std_ = np.array([])
            X_std = np.zeros((n, 0), dtype=float)

        Z, T = _build_state_space_matrices(self.n_harmonics, self.seasonal_period)
        self.Z_, self.T_ = Z, T
        m = len(Z)
        pi = np.clip(self._prior_probs(self.cols_), 1e-4, 1.0 - 1e-4)
        log_odds_prior = np.log(pi / (1.0 - pi))

        # Proper weakly informative initial state prior (centered at y_mean_)
        a0 = np.zeros(m, dtype=float)
        a0[0] = self.y_mean_
        p0_diag = np.full(m, 0.08**2, dtype=float)
        p0_diag[0] = 0.8**2
        p0_diag[1] = 0.01**2 if self.include_slope else 1e-10
        P0 = np.diag(p0_diag)

        total_iters = self.n_warmup + self.n_samples
        g = float(self.zellner_g)

        beta_std_chains = np.zeros((self.n_chains, self.n_samples, p), dtype=float)
        gamma_chains = np.zeros((self.n_chains, self.n_samples, p), dtype=float)
        sig_obs_chains = np.zeros((self.n_chains, self.n_samples), dtype=float)
        sig_lvl_chains = np.zeros((self.n_chains, self.n_samples), dtype=float)
        sig_slp_chains = np.zeros((self.n_chains, self.n_samples), dtype=float)
        sig_sea_chains = np.zeros((self.n_chains, self.n_samples), dtype=float)
        alpha_last_chains = np.zeros((self.n_chains, self.n_samples, m), dtype=float)
        state_accum = np.zeros((n, m), dtype=float)

        for c_idx in range(self.n_chains):
            rng = np.random.default_rng(self.seed + 1009 * c_idx)
            # Initialize chain state
            sig2_obs = self.obs_ig_b / max(self.obs_ig_a - 1.0, 1.0)
            sig2_lvl = self.level_ig_b / max(self.level_ig_a - 1.0, 1.0)
            sig2_slp = (self.slope_ig_b / max(self.slope_ig_a - 1.0, 1.0)) if self.include_slope else 1e-12
            sig2_sea = (
                (self.season_ig_b / max(self.season_ig_a - 1.0, 1.0)) if self.n_harmonics > 0 else 1e-12
            )

            gamma = (rng.uniform(size=p) < pi).astype(int) if p > 0 else np.zeros(0, dtype=int)
            beta_std = np.zeros(p, dtype=float)

            for it in range(total_iters):
                # 1. Sample latent state alpha_{0:n-1} | y - X beta, sigma^2, Q via Durbin-Koopman
                y_minus_reg = yv - (X_std @ beta_std) if p > 0 else yv
                Q_diag = np.empty(m, dtype=float)
                Q_diag[0] = sig2_lvl
                Q_diag[1] = sig2_slp if self.include_slope else 1e-12
                if self.n_harmonics > 0:
                    Q_diag[2:] = sig2_sea
                alpha = durbin_koopman_draw(y_minus_reg, Z, T, Q_diag, sig2_obs, a0, P0, rng)
                state_obs = alpha @ Z

                # 2. Sample spike-and-slab inclusion gamma, sigma2_obs, and beta | w = y - Z*alpha
                w = yv - state_obs
                if p > 0:
                    cur_lm = self._collapsed_log_marg(w, X_std, gamma, g)
                    for j in rng.permutation(p):
                        g_prop = gamma.copy()
                        g_prop[j] = 1 - gamma[j]
                        prop_lm = self._collapsed_log_marg(w, X_std, g_prop, g)
                        if g_prop[j] == 1:
                            log_odds = (prop_lm - cur_lm) + log_odds_prior[j]
                            prob_1 = float(expit(np.clip(log_odds, -35.0, 35.0)))
                        else:
                            log_odds = (cur_lm - prop_lm) + log_odds_prior[j]
                            prob_1 = float(expit(np.clip(log_odds, -35.0, 35.0)))
                        new_val = int(rng.uniform() < prob_1)
                        if new_val != gamma[j]:
                            gamma[j] = new_val
                            cur_lm = prop_lm

                    idx = np.flatnonzero(gamma)
                    k = len(idx)
                    wtw = float(np.dot(w, w))
                    beta_std.fill(0.0)
                    if k == 0:
                        ssr = wtw
                        sig2_obs = _sample_inverse_gamma(
                            self.obs_ig_a + 0.5 * n,
                            self.obs_ig_b + 0.5 * ssr,
                            rng,
                        )
                    else:
                        Xg = X_std[:, idx]
                        xtx = Xg.T @ Xg + 1e-6 * np.eye(k)
                        xtw = Xg.T @ w
                        coef_ols = np.linalg.solve(xtx, xtw)
                        shrink = g / (g + 1.0)
                        ssr = max(wtw - shrink * float(np.dot(xtw, coef_ols)), 0.0)
                        sig2_obs = _sample_inverse_gamma(
                            self.obs_ig_a + 0.5 * n,
                            self.obs_ig_b + 0.5 * ssr,
                            rng,
                        )
                        cov_post = sig2_obs * shrink * np.linalg.inv(xtx)
                        cov_post = 0.5 * (cov_post + cov_post.T)
                        mean_post = shrink * coef_ols
                        beta_std[idx] = rng.multivariate_normal(mean_post, cov_post)
                else:
                    ssr = float(np.dot(w, w))
                    sig2_obs = _sample_inverse_gamma(
                        self.obs_ig_a + 0.5 * n,
                        self.obs_ig_b + 0.5 * ssr,
                        rng,
                    )

                # 3. Sample state innovation variances (conjugate Inverse-Gamma)
                err_lvl = alpha[1:, 0] - alpha[:-1, 0] - alpha[:-1, 1]
                sig2_lvl = _sample_inverse_gamma(
                    self.level_ig_a + 0.5 * (n - 1),
                    self.level_ig_b + 0.5 * float(np.dot(err_lvl, err_lvl)),
                    rng,
                )
                if self.include_slope:
                    err_slp = alpha[1:, 1] - alpha[:-1, 1]
                    sig2_slp = _sample_inverse_gamma(
                        self.slope_ig_a + 0.5 * (n - 1),
                        self.slope_ig_b + 0.5 * float(np.dot(err_slp, err_slp)),
                        rng,
                    )
                if self.n_harmonics > 0:
                    # Residuals across all harmonic pairs
                    sea_pred = (T[2:, 2:] @ alpha[:-1, 2:].T).T
                    err_sea = alpha[1:, 2:] - sea_pred
                    sig2_sea = _sample_inverse_gamma(
                        self.season_ig_a + self.n_harmonics * (n - 1),
                        self.season_ig_b + 0.5 * float(np.sum(err_sea**2)),
                        rng,
                    )

                if it >= self.n_warmup:
                    s_idx = it - self.n_warmup
                    beta_std_chains[c_idx, s_idx] = beta_std
                    gamma_chains[c_idx, s_idx] = gamma
                    sig_obs_chains[c_idx, s_idx] = np.sqrt(sig2_obs)
                    sig_lvl_chains[c_idx, s_idx] = np.sqrt(sig2_lvl)
                    sig_slp_chains[c_idx, s_idx] = np.sqrt(sig2_slp)
                    sig_sea_chains[c_idx, s_idx] = np.sqrt(sig2_sea)
                    alpha_last_chains[c_idx, s_idx] = alpha[-1]
                    state_accum += alpha

        total_draws = self.n_chains * self.n_samples
        self.state_mean_ = state_accum / total_draws
        self.level_mean_ = self.state_mean_[:, 0].copy()
        self.season_mean_ = (
            self.state_mean_[:, 2:] @ Z[2:] if self.n_harmonics > 0 else np.zeros(n, dtype=float)
        )

        # Unstandardize regression coefficients onto original X scale
        if p > 0:
            self.beta_chains_ = beta_std_chains / self.x_std_[None, None, :]
            self.beta_draws_ = self.beta_chains_.reshape(total_draws, p)
            self.gamma_draws_ = gamma_chains.reshape(total_draws, p)
            # X_std @ beta_std == X_raw @ beta_raw + intercept_shift
            self.intercept_shift_draws_ = -(self.x_mean_ / self.x_std_) @ beta_std_chains.reshape(total_draws, p).T
        else:
            self.beta_chains_ = np.zeros((self.n_chains, self.n_samples, 0), dtype=float)
            self.beta_draws_ = np.zeros((total_draws, 0), dtype=float)
            self.gamma_draws_ = np.zeros((total_draws, 0), dtype=float)
            self.intercept_shift_draws_ = np.zeros(total_draws, dtype=float)

        self.sigma_obs_draws_ = sig_obs_chains.reshape(total_draws)
        self.sigma_level_draws_ = sig_lvl_chains.reshape(total_draws)
        self.sigma_slope_draws_ = sig_slp_chains.reshape(total_draws)
        self.sigma_season_draws_ = sig_sea_chains.reshape(total_draws)
        self.alpha_last_draws_ = alpha_last_chains.reshape(total_draws, m)

        # In-sample posterior mean fitted & residuals
        reg_mean = (
            X_raw @ self.beta_draws_.mean(axis=0) + float(self.intercept_shift_draws_.mean())
            if p > 0
            else 0.0
        )
        fitted = self.state_mean_ @ Z + reg_mean
        self.residuals_ = yv - fitted

        # Convergence diagnostics (R-hat and ESS across chains)
        rhats: dict[str, float] = {
            "sigma_obs": round(compute_split_rhat(sig_obs_chains), 4),
            "sigma_level": round(compute_split_rhat(sig_lvl_chains), 4),
        }
        esses: dict[str, float] = {
            "sigma_obs": round(compute_ess(sig_obs_chains), 1),
            "sigma_level": round(compute_ess(sig_lvl_chains), 1),
        }
        for j, col in enumerate(self.cols_):
            rhats[col] = round(compute_split_rhat(self.beta_chains_[:, :, j]), 4)
            esses[col] = round(compute_ess(self.beta_chains_[:, :, j]), 1)
        finite_rhats = [v for v in rhats.values() if np.isfinite(v)]
        self.diagnostics_ = {
            "n_chains": self.n_chains,
            "n_warmup": self.n_warmup,
            "n_samples_per_chain": self.n_samples,
            "total_draws": total_draws,
            "rhat": rhats,
            "ess": esses,
            "max_rhat": round(max(finite_rhats), 4) if finite_rhats else 1.0,
            "min_ess": round(min(esses.values()), 1) if esses else float(total_draws),
        }
        return self

    def predict_draws(self, X: pd.DataFrame, seed_offset: int = 777) -> np.ndarray:
        """Simulate exact posterior predictive draws (S, horizon) on modeled log scale."""
        h = len(X)
        S = len(self.sigma_obs_draws_)
        p = len(self.cols_)
        m = len(self.Z_)
        X_raw = X[self.cols_].to_numpy(dtype=float) if p > 0 else np.zeros((h, 0), dtype=float)
        rng = np.random.default_rng(self.seed + seed_offset)

        draws = np.empty((S, h), dtype=float)
        alpha_cur = self.alpha_last_draws_.copy()
        T = self.T_
        Z = self.Z_

        for t in range(h):
            # Advance state vector one step per draw
            noise = np.zeros((S, m), dtype=float)
            noise[:, 0] = self.sigma_level_draws_ * rng.standard_normal(S)
            if self.include_slope:
                noise[:, 1] = self.sigma_slope_draws_ * rng.standard_normal(S)
            if self.n_harmonics > 0:
                noise[:, 2:] = self.sigma_season_draws_[:, None] * rng.standard_normal((S, m - 2))
            alpha_cur = (alpha_cur @ T.T) + noise
            state_pred = alpha_cur @ Z

            if p > 0:
                reg_pred = self.beta_draws_ @ X_raw[t] + self.intercept_shift_draws_
            else:
                reg_pred = 0.0
            obs_noise = self.sigma_obs_draws_ * rng.standard_normal(S)
            draws[:, t] = state_pred + reg_pred + obs_noise

        return draws

    def predict(self, X: pd.DataFrame) -> PredictionResult:
        draws = self.predict_draws(X)
        return intervals_from_draws(
            draws,
            metadata={
                "model": self.name,
                "max_rhat": self.diagnostics_.get("max_rhat"),
                "min_ess": self.diagnostics_.get("min_ess"),
            },
        )

    def posterior_predictive_check(self, n_rep: int = 400) -> dict[str, Any]:
        """Draw replicated in-sample datasets y_rep | y and compute Bayesian p-values."""
        S = len(self.sigma_obs_draws_)
        rng = np.random.default_rng(self.seed + 999)
        idx = rng.choice(S, size=min(n_rep, S), replace=False)
        p = len(self.cols_)
        state_obs = self.state_mean_ @ self.Z_
        y_rep = np.empty((len(idx), len(self.y_train_)), dtype=float)
        for k, s in enumerate(idx):
            reg = (
                self.X_train_raw_ @ self.beta_draws_[s] + self.intercept_shift_draws_[s]
                if p > 0
                else 0.0
            )
            y_rep[k] = state_obs + reg + self.sigma_obs_draws_[s] * rng.standard_normal(len(self.y_train_))

        def _lag1_acf(arr: np.ndarray) -> float:
            xc = arr - arr.mean()
            denom = float(np.dot(xc, xc))
            return float(np.dot(xc[:-1], xc[1:]) / denom) if denom > 1e-12 else 0.0

        def _stat_bundle(arr: np.ndarray) -> dict[str, float]:
            centered = arr - arr.mean()
            sd = float(np.std(arr))
            skew = float(np.mean((centered / max(sd, 1e-8)) ** 3))
            return {
                "mean": float(np.mean(arr)),
                "sd": sd,
                "max": float(np.max(arr)),
                "min": float(np.min(arr)),
                "skew": skew,
                "lag1_acf": _lag1_acf(arr),
            }

        obs_stats = _stat_bundle(self.y_train_)
        rep_stats = {k: [] for k in obs_stats}
        for row in y_rep:
            st = _stat_bundle(row)
            for k, v in st.items():
                rep_stats[k].append(v)
        pvals = {
            k: round(float(np.mean(np.asarray(rep_stats[k]) >= obs_stats[k])), 4)
            for k in obs_stats
        }
        return {
            "obs_stats": {k: round(v, 5) for k, v in obs_stats.items()},
            "rep_means": {k: round(float(np.mean(rep_stats[k])), 5) for k in obs_stats},
            "bayesian_pvalues": pvals,
            "y_rep_samples": y_rep,
        }

    def get_residuals(self) -> np.ndarray:
        return self.residuals_.copy()

    def get_coefficients(self) -> pd.DataFrame:
        if len(self.cols_) == 0:
            return super().get_coefficients()
        rows = []
        for j, col in enumerate(self.cols_):
            bd = self.beta_draws_[:, j]
            gd = self.gamma_draws_[:, j]
            rows.append(
                {
                    "feature": col,
                    "estimate": float(np.mean(bd)),
                    "median": float(np.median(bd)),
                    "se": float(np.std(bd, ddof=1)),
                    "lower_95": float(np.quantile(bd, 0.025)),
                    "upper_95": float(np.quantile(bd, 0.975)),
                    "pip": float(np.mean(gd)),
                    "prob_positive": float(np.mean(bd > 0)),
                    "rhat": self.diagnostics_["rhat"].get(col, float("nan")),
                    "ess": self.diagnostics_["ess"].get(col, float("nan")),
                }
            )
        return pd.DataFrame(rows)

    def causal_impact(
        self,
        X_post: pd.DataFrame,
        y_post: np.ndarray | pd.Series,
        post_dates: list[str] | None = None,
        exponentiate: bool = True,
    ) -> CausalImpactResult:
        """Estimate counterfactual lift over post-intervention period (Brodersen et al., 2015)."""
        pred_draws_log = self.predict_draws(X_post, seed_offset=2026)
        y_p = np.asarray(y_post, dtype=float)
        if exponentiate:
            cf_draws = np.exp(pred_draws_log)
            act = np.exp(y_p)
        else:
            cf_draws = pred_draws_log
            act = y_p

        pt_eff = act[None, :] - cf_draws            # (S, H)
        cum_eff = np.cumsum(pt_eff, axis=1)         # (S, H)
        total_eff = cum_eff[:, -1]                  # (S,)
        total_cf = cf_draws.sum(axis=1)
        rel_eff = 100.0 * total_eff / np.maximum(total_cf, 1e-8)

        # Two-sided Bayesian tail-area probability (Brodersen et al., 2015 eq. 5)
        p_le0 = float(np.mean(total_eff <= 0.0))
        p_ge0 = float(np.mean(total_eff >= 0.0))
        tail_p = float(min(1.0, 2.0 * min(p_le0, p_ge0)))
        prob_pos = float(100.0 * (1.0 - min(p_le0, p_ge0)))

        return CausalImpactResult(
            post_dates=post_dates or [str(i) for i in range(len(y_p))],
            actual=act,
            pred_mean=cf_draws.mean(axis=0),
            pred_lower_95=np.quantile(cf_draws, 0.025, axis=0),
            pred_upper_95=np.quantile(cf_draws, 0.975, axis=0),
            point_effect_mean=pt_eff.mean(axis=0),
            point_effect_lower_95=np.quantile(pt_eff, 0.025, axis=0),
            point_effect_upper_95=np.quantile(pt_eff, 0.975, axis=0),
            cum_effect_mean=cum_eff.mean(axis=0),
            cum_effect_lower_95=np.quantile(cum_eff, 0.025, axis=0),
            cum_effect_upper_95=np.quantile(cum_eff, 0.975, axis=0),
            abs_effect_cum=float(total_eff.mean()),
            abs_effect_cum_lower_95=float(np.quantile(total_eff, 0.025)),
            abs_effect_cum_upper_95=float(np.quantile(total_eff, 0.975)),
            rel_effect_pct=float(rel_eff.mean()),
            rel_effect_lower_95_pct=float(np.quantile(rel_eff, 0.025)),
            rel_effect_upper_95_pct=float(np.quantile(rel_eff, 0.975)),
            tail_prob_two_sided=round(tail_p, 4),
            prob_causal_effect_pct=round(prob_pos, 2),
            counterfactual_draws=cf_draws,
        )
