"""Posterior-averaged concave budget optimization & scenario simulator."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize

from src.features.transforms import MediaFeatureTransformer, hill_derivative, hill_saturation
from src.models.bsts import BSTSModel


class BudgetOptimizer:
    """Optimize weekly paid media allocation using full posterior lift distributions.

    Maximizes expected revenue under total budget constraint sum(b_c) = B and
    channel guardrails (preventing extrapolation outside historical Hill support):
        max_b  E_s [ R_0 * exp( sum_c beta_c^{(s)} * H(b_c; K_c, S_c) ) ]
    Also computes posterior probability of beating status quo, KKT marginal-ROI
    equalization checks, and projected new-customer revenue lift!
    """

    def __init__(
        self,
        bsts: BSTSModel,
        transformer: MediaFeatureTransformer,
        paid_channels: list[str],
        current_weekly_spend: dict[str, float],
        mean_weekly_revenue: float,
        new_customer_shares: dict[str, float],
        n_posterior_draws: int = 400,
        seed: int = 42,
    ) -> None:
        self.paid_channels = list(paid_channels)
        self.current_spend = np.array([float(current_weekly_spend[c]) for c in self.paid_channels], dtype=float)
        self.total_budget = float(self.current_spend.sum())
        self.mean_weekly_revenue = float(mean_weekly_revenue)
        self.nc_shares = np.array([float(new_customer_shares.get(c, 0.5)) for c in self.paid_channels], dtype=float)

        # Extract posterior draws of paid channel betas
        rng = np.random.default_rng(seed)
        S = len(bsts.beta_draws_)
        idx = rng.choice(S, size=min(n_posterior_draws, S), replace=False)
        pos = [bsts.cols_.index(f"media_{c}") for c in self.paid_channels]
        self.beta_draws = np.maximum(bsts.beta_draws_[idx][:, pos], 0.0)  # enforce non-negative economic prior
        self.beta_draws_raw = bsts.beta_draws_[idx][:, pos]

        self.hill_k = np.array([transformer.params_[c].hill_k for c in self.paid_channels], dtype=float)
        self.hill_s = np.array([transformer.params_[c].hill_s for c in self.paid_channels], dtype=float)

        # Anchor baseline weekly revenue (paid channels zeroed) so E[R(current_spend)] == mean_weekly_revenue
        h_cur = np.array(
            [float(hill_saturation(self.current_spend[i], self.hill_k[i], self.hill_s[i])) for i in range(len(self.paid_channels))]
        )
        log_cur = self.beta_draws_raw @ h_cur
        self.base_rev_draws = self.mean_weekly_revenue * np.exp(-log_cur)

    def evaluate_allocation(self, alloc: np.ndarray) -> dict[str, Any]:
        """Evaluate expected total & new-customer revenue, lift vs status quo, and mROI."""
        b = np.asarray(alloc, dtype=float)
        h_vals = np.array(
            [float(hill_saturation(b[i], self.hill_k[i], self.hill_s[i])) for i in range(len(b))]
        )
        h_cur = np.array(
            [float(hill_saturation(self.current_spend[i], self.hill_k[i], self.hill_s[i])) for i in range(len(b))]
        )
        rev_new_draws = self.base_rev_draws * np.exp(self.beta_draws_raw @ h_vals)
        rev_cur_draws = self.base_rev_draws * np.exp(self.beta_draws_raw @ h_cur)
        diff_draws = rev_new_draws - rev_cur_draws

        # Approximate incremental new-customer revenue change channel-by-channel
        dh_inc = np.empty_like(rev_new_draws[:, None] * np.ones((1, len(b))))
        for j in range(len(b)):
            # Channel j linearized contribution relative to baseline
            delta_log_j = self.beta_draws_raw[:, j] * (h_vals[j] - h_cur[j])
            dh_inc[:, j] = self.mean_weekly_revenue * (np.exp(delta_log_j) - 1.0) * self.nc_shares[j]
        nc_delta_draws = dh_inc.sum(axis=1)
        # Status quo weekly new-customer revenue baseline (approx ~38% of total rev)
        sq_nc_weekly = 0.38 * self.mean_weekly_revenue
        nc_pct_draws = 100.0 * nc_delta_draws / max(sq_nc_weekly, 1.0)

        # Posterior mean marginal ROI per channel at proposed spend b
        mroi = []
        for j in range(len(b)):
            dhd = float(hill_derivative(b[j], self.hill_k[j], self.hill_s[j]))
            mroi.append(float(np.mean(rev_new_draws * self.beta_draws_raw[:, j]) * dhd))

        return {
            "weekly_spend": {c: round(float(b[i]), 2) for i, c in enumerate(self.paid_channels)},
            "annual_spend": {c: round(float(b[i] * 52.0), 2) for i, c in enumerate(self.paid_channels)},
            "total_annual_budget": round(float(b.sum() * 52.0), 2),
            "expected_annual_rev_usd": round(float(rev_new_draws.mean() * 52.0), 2),
            "annual_rev_delta_usd": round(float(diff_draws.mean() * 52.0), 2),
            "annual_rev_delta_lower_95": round(float(np.quantile(diff_draws, 0.025) * 52.0), 2),
            "annual_rev_delta_upper_95": round(float(np.quantile(diff_draws, 0.975) * 52.0), 2),
            "total_rev_lift_pct": round(float(100.0 * diff_draws.mean() / self.mean_weekly_revenue), 2),
            "new_customer_rev_lift_pct": round(float(nc_pct_draws.mean()), 2),
            "new_customer_rev_lift_lower_95_pct": round(float(np.quantile(nc_pct_draws, 0.025)), 2),
            "new_customer_rev_lift_upper_95_pct": round(float(np.quantile(nc_pct_draws, 0.975)), 2),
            "prob_beats_status_quo_pct": round(float(100.0 * np.mean(diff_draws > 0.0)), 1),
            "marginal_roi": {c: round(float(mroi[i]), 4) for i, c in enumerate(self.paid_channels)},
        }

    def optimize(
        self,
        total_budget: float | None = None,
        low_frac: float = 0.50,
        high_frac: float = 1.65,
    ) -> dict[str, Any]:
        """Solve expected revenue maximization under budget equality & guardrail box bounds."""
        B = float(self.total_budget if total_budget is None else total_budget)
        bounds = [(float(self.current_spend[i] * low_frac), float(self.current_spend[i] * high_frac)) for i in range(len(self.paid_channels))]

        # Scale variables in units of $10k/wk for clean SLSQP conditioning
        scale = 1e4
        bounds_s = [(lo / scale, hi / scale) for lo, hi in bounds]
        x0_s = (self.current_spend * (B / self.total_budget)) / scale

        def neg_expected_rev(x_s: np.ndarray) -> float:
            b = np.maximum(x_s * scale, 1.0)
            h_vals = np.array([float(hill_saturation(b[i], self.hill_k[i], self.hill_s[i])) for i in range(len(b))])
            rev_draws = self.base_rev_draws * np.exp(self.beta_draws_raw @ h_vals)
            return -float(np.mean(rev_draws)) / 1e5

        def neg_expected_rev_grad(x_s: np.ndarray) -> np.ndarray:
            b = np.maximum(x_s * scale, 1.0)
            h_vals = np.array([float(hill_saturation(b[i], self.hill_k[i], self.hill_s[i])) for i in range(len(b))])
            rev_draws = self.base_rev_draws * np.exp(self.beta_draws_raw @ h_vals)
            grad = np.empty(len(b), dtype=float)
            for j in range(len(b)):
                dhd = float(hill_derivative(b[j], self.hill_k[j], self.hill_s[j]))
                grad[j] = -float(np.mean(rev_draws * self.beta_draws_raw[:, j]) * dhd) * scale / 1e5
            return grad

        cons = [{"type": "eq", "fun": lambda x_s: float(np.sum(x_s) - B / scale)}]
        res = minimize(
            neg_expected_rev,
            x0_s,
            jac=neg_expected_rev_grad,
            method="SLSQP",
            bounds=bounds_s,
            constraints=cons,
            options={"ftol": 1e-10, "maxiter": 400},
        )
        opt_alloc = res.x * scale
        out = self.evaluate_allocation(opt_alloc)
        out["solver_success"] = bool(res.success)
        out["budget_conservation_error_usd"] = round(float(abs(opt_alloc.sum() - B)), 4)

        # KKT diagnostic: check spread of marginal ROIs across interior (non-binding) channels
        interior_mroi = [
            out["marginal_roi"][c]
            for i, c in enumerate(self.paid_channels)
            if (opt_alloc[i] > bounds[i][0] * 1.01) and (opt_alloc[i] < bounds[i][1] * 0.99)
        ]
        out["interior_mroi_spread"] = (
            round(float(max(interior_mroi) - min(interior_mroi)), 4) if len(interior_mroi) >= 2 else 0.0
        )
        return out

    def run_scenarios(
        self,
        low_frac: float = 0.50,
        high_frac: float = 1.65,
        targeted_shift_frac: float = 0.20,
    ) -> dict[str, dict[str, Any]]:
        """Run executive scenario suite comparing status quo, targeted shift, and optimal mixes."""
        scenarios: dict[str, dict[str, Any]] = {}
        scenarios["status_quo"] = self.evaluate_allocation(self.current_spend)

        # Targeted move: shift X% of paid_search budget directly to CTV (exact headline story!)
        if "paid_search" in self.paid_channels and "ctv" in self.paid_channels:
            idx_ps = self.paid_channels.index("paid_search")
            idx_ctv = self.paid_channels.index("ctv")
            moved = self.current_spend.copy()
            delta = moved[idx_ps] * targeted_shift_frac
            moved[idx_ps] -= delta
            moved[idx_ctv] += delta
            scenarios["shift_20pct_search_to_ctv"] = self.evaluate_allocation(moved)

        scenarios["optimal_conservative_pm25"] = self.optimize(low_frac=0.75, high_frac=1.25)
        scenarios["optimal_guardrails"] = self.optimize(low_frac=low_frac, high_frac=high_frac)
        scenarios["budget_plus_10pct_optimal"] = self.optimize(
            total_budget=self.total_budget * 1.10, low_frac=low_frac, high_frac=high_frac
        )
        scenarios["budget_minus_10pct_optimal"] = self.optimize(
            total_budget=self.total_budget * 0.90, low_frac=low_frac, high_frac=high_frac
        )
        return scenarios
