"""Palette-consistent matplotlib visualizations for The Marketing Compass."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from statsmodels.tsa.stattools import acf

from src.features.transforms import MediaFeatureTransformer, hill_saturation

# Cohesive editorial palette
NAVY = "#14213D"
TEAL = "#0F766E"
TEAL_LIGHT = "#CCFBF1"
AMBER = "#D97706"
CORAL = "#DC2626"
SLATE = "#64748B"
SLATE_LIGHT = "#CBD5E1"
BG = "#FAF9F7"
CARD = "#FFFFFF"
GRID = "#E2E8F0"
GREEN = "#15803D"
BLUE = "#2563EB"

CH_COLORS = {
    "ctv": TEAL,
    "paid_social": BLUE,
    "paid_search": AMBER,
    "display": "#7C3AED",
    "email": CORAL,
    "radio_decoy": SLATE,
}

CH_LABELS = {
    "ctv": "CTV",
    "paid_social": "Paid Social",
    "paid_search": "Paid Search",
    "display": "Display",
    "email": "Email (Owned)",
    "radio_decoy": "Radio (Decoy)",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": CARD,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.alpha": 0.85,
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": NAVY,
            "axes.labelsize": 9.5,
            "axes.labelcolor": "#334155",
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "legend.frameon": True,
            "legend.facecolor": CARD,
            "legend.edgecolor": "#E2E8F0",
            "legend.fontsize": 8.5,
        }
    )


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _fmt_money(v: float) -> str:
    if abs(v) >= 1e6:
        return f"${v/1e6:.2f}M"
    if abs(v) >= 1e3:
        return f"${v/1e3:.0f}K"
    return f"${v:,.0f}"


def plot_architecture(out_path: Path) -> None:
    """Create crisp pipeline architecture diagram matching project palette."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(13.5, 4.8), dpi=200)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(
        0.35,
        4.65,
        "The Marketing Compass — Causal Time Series & Budget Optimization Architecture",
        fontsize=14,
        fontweight="bold",
        color=NAVY,
    )
    ax.text(
        0.35,
        4.28,
        "Leak-free end-to-end pipeline: automated audit -> train-only adstock/Hill -> exact BSTS MCMC -> geo-holdout -> posterior budget optimizer",
        fontsize=9.2,
        color=SLATE,
    )

    boxes = [
        (0.35, 1.35, 2.15, 2.35, NAVY, "1. DATA & AUDIT", [
            "10 DMAs x 156 wks",
            "Spend, imp, clicks",
            "Macro & holidays",
            "CPM & funnel audit",
            "4-wk geo holdout",
        ]),
        (2.90, 1.35, 2.25, 2.35, BLUE, "2. CAUSAL FEATURES", [
            "Log revenue target",
            "Geometric adstock",
            "Hill saturation (K, S)",
            "ADF / KPSS tests",
            "Fit on train only",
        ]),
        (5.55, 1.35, 2.55, 2.35, TEAL, "3. MODEL ZOO", [
            "Seasonal Naive / OLS",
            "Prais-Winsten AR(1)",
            "ARMA(1,1) GLS + roots",
            "VARX + Granger + IRF",
            "Exact BSTS (DK+SSVS)",
            "HGB ML Challenger",
        ]),
        (8.50, 1.35, 2.45, 2.35, AMBER, "4. RIGOR & VALIDATION", [
            "4-fold rolling CV",
            "Purge gap = 4 wks",
            "DM & Kupiec LR tests",
            "PPC + Ljung-Box",
            "Placebos (time/space)",
            "Prior sensitivity",
        ]),
        (11.35, 1.35, 2.30, 2.35, GREEN, "5. DECISION & OPS", [
            "Shapley waterfall",
            "ROI credible intervals",
            "Concave optimizer",
            "Scenario simulator",
            "PSI / CUSUM drift",
            "Quarterly refresh",
        ]),
    ]

    for x, y, w, h, color, title, bullets in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            linewidth=1.5, edgecolor=color, facecolor=CARD,
        )
        ax.add_patch(rect)
        hdr = mpatches.FancyBboxPatch(
            (x, y + h - 0.50), w, 0.50,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            linewidth=0, facecolor=color,
        )
        ax.add_patch(hdr)
        # Flatten bottom corners of header strip visually
        ax.add_patch(mpatches.Rectangle((x - 0.02, y + h - 0.54), w + 0.04, 0.16, linewidth=0, facecolor=color))
        ax.text(x + w / 2, y + h - 0.27, title, ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
        for idx, b in enumerate(bullets):
            ax.text(x + 0.14, y + h - 0.80 - idx * 0.29, f"• {b}", va="center", color="#1E293B", fontsize=8.0)

    # Connecting arrows
    arrow_xs = [(2.54, 2.86), (5.19, 5.51), (8.14, 8.46), (10.99, 11.31)]
    for x0, x1 in arrow_xs:
        ax.annotate(
            "", xy=(x1, 2.52), xytext=(x0, 2.52),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", lw=2.0, color=NAVY),
        )

    # Bottom feedback bar (tests + governance)
    bar = mpatches.FancyBboxPatch(
        (0.35, 0.35), 13.30, 0.62,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        linewidth=1.0, edgecolor="#94A3B8", facecolor="#F1F5F9",
    )
    ax.add_patch(bar)
    ax.text(
        7.0,
        0.66,
        "Pytest Leakage & Metric Gates  |  Single Source of Truth: reports/results_summary.json  |  One-Shot Final Quarter (Wks 143–155)  |  Model Card & Assumptions",
        ha="center", va="center", fontsize=7.6, color=NAVY, fontweight="bold",
    )
    fig.tight_layout(pad=0.4)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def plot_eda_and_ccf(nat_df: pd.DataFrame, channels: list[str], out_path: Path, train_end: int) -> None:
    _apply_style()
    fig = plt.figure(figsize=(13.2, 6.6), dpi=180)
    gs = GridSpec(2, 3, height_ratios=[1.15, 1.0], hspace=0.42, wspace=0.28)

    ax_top = fig.add_subplot(gs[0, :])
    dates = pd.to_datetime(nat_df["date"])
    rev_k = nat_df["revenue"].to_numpy() / 1e3
    ax_top.plot(dates, rev_k, color=NAVY, lw=1.9, label="Weekly Revenue ($K)")
    ax_top.plot(dates, pd.Series(rev_k).rolling(8, min_periods=1).mean(), color=TEAL, lw=1.5, ls="--", label="8-wk rolling mean")
    ax_top.axvspan(dates.iloc[train_end], dates.iloc[-1], color=AMBER, alpha=0.14, label="One-shot final quarter test (13 wks)")
    ho_mask = nat_df["is_holdout_week"].to_numpy() == 1
    if ho_mask.any():
        ho_dates = dates[ho_mask]
        ax_top.axvspan(ho_dates.iloc[0], ho_dates.iloc[-1] + pd.Timedelta(days=6), color=CORAL, alpha=0.18, label="4-wk geo-holdout (CTV blackout in 3 DMAs)")
    ax_top.set_title("Weekly DTC Revenue (3 Years, 156 Weeks) with Final-Quarter & Geo-Holdout Windows")
    ax_top.set_ylabel("Revenue ($K / week)")
    ax_top.legend(loc="upper left", ncol=4)
    _clean_spines(ax_top)

    # Bottom: Cross-correlation at lags 0..8 (spend_{t-lag} vs d_log_revenue_t)
    y_diff = nat_df["log_revenue"].diff().iloc[:train_end].fillna(0.0).to_numpy()
    lags = np.arange(0, 9)
    show_chs = [c for c in ["ctv", "paid_search", "paid_social"] if c in channels]
    for i, ch in enumerate(show_chs):
        ax = fig.add_subplot(gs[1, i])
        x = nat_df[f"spend_{ch}"].iloc[:train_end].to_numpy()
        xc = (x - x.mean()) / max(x.std(), 1e-8)
        yc = (y_diff - y_diff.mean()) / max(y_diff.std(), 1e-8)
        corrs = [float(np.corrcoef(xc[: len(xc) - k], yc[k:])[0, 1]) if k > 0 else float(np.corrcoef(xc, yc)[0, 1]) for k in lags]
        ax.bar(lags, corrs, color=CH_COLORS[ch], alpha=0.88, width=0.65)
        ci = 1.96 / np.sqrt(train_end)
        ax.axhline(ci, color=SLATE, ls="--", lw=0.9)
        ax.axhline(-ci, color=SLATE, ls="--", lw=0.9)
        ax.axhline(0, color=NAVY, lw=0.7)
        ax.set_title(f"CCF: {CH_LABELS[ch]} Spend -> Revenue")
        ax.set_xlabel("Spend Lag (weeks)")
        ax.set_ylabel("Correlation")
        ax.set_xticks(lags)
        _clean_spines(ax)

    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def plot_last_click_vs_bsts(shapley: dict[str, Any], out_path: Path) -> None:
    """Hero 'Myth vs Reality' grouped bar chart comparing Last-Click, True, and BSTS shares."""
    _apply_style()
    df = pd.DataFrame(shapley["channels"])
    order = ["email", "paid_search", "ctv", "paid_social", "display", "radio_decoy"]
    df["ord"] = df["channel"].map({c: i for i, c in enumerate(order)})
    df = df.sort_values("ord").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=190)
    x = np.arange(len(df))
    w = 0.25

    lc = df["last_click_share_pct"].to_numpy()
    est = df["est_lift_share_pct"].to_numpy()
    b1 = ax.bar(x - w, lc, width=w, color=CORAL, alpha=0.88, label="Last-Click Attribution Share (%)")
    b2 = ax.bar(x, est, width=w, color=TEAL, alpha=0.92, label="BSTS Causal Lift Share (%)")
    has_true = "true_lift_usd" in df.columns
    if has_true:
        true_pct = 100.0 * df["true_lift_usd"].to_numpy() / shapley["total_actual_revenue_usd"]
        b3 = ax.bar(x + w, true_pct, width=w, color=NAVY, alpha=0.85, label="Ground-Truth DGP Lift Share (%)")

    for bars in ([b1, b2, b3] if has_true else [b1, b2]):
        for bar in bars:
            h = bar.get_height()
            if abs(h) >= 1.2:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, color=NAVY)

    ax.set_xticks(x)
    ax.set_xticklabels([CH_LABELS.get(c, c) for c in df["channel"]], fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Share of Total Revenue (%)")
    ax.set_title("Why Last-Click Fails: Email & Paid Search Overcredited While CTV Drives True Incremental Lift")
    ax.axhline(0, color=NAVY, lw=0.8)
    ax.legend(loc="upper right")
    _clean_spines(ax)
    fig.savefig(out_path, dpi=190, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def plot_spurious_precision_and_roots(
    ols_resid: np.ndarray,
    pw_resid: np.ndarray,
    arma_resid: np.ndarray,
    bsts_resid: np.ndarray,
    ols_coefs: pd.DataFrame,
    pw_coefs: pd.DataFrame,
    arma_coefs: pd.DataFrame,
    arma_diag: dict[str, Any],
    channels: list[str],
    out_path: Path,
) -> None:
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.5), dpi=180)

    # Panel A: Residual ACF comparison
    lags = np.arange(1, 13)
    for label, res, col, mk in [
        ("Naive OLS", ols_resid, CORAL, "o"),
        ("Prais-Winsten AR(1)", pw_resid, AMBER, "s"),
        ("ARMA(1,1) GLS", arma_resid, BLUE, "^"),
        ("BSTS (State Space)", bsts_resid, TEAL, "D"),
    ]:
        vals = acf(res, nlags=12, fft=False)[1:]
        axes[0].plot(lags, vals, marker=mk, ms=4.5, lw=1.5, color=col, label=label)
    ci = 1.96 / np.sqrt(len(ols_resid))
    axes[0].axhspan(-ci, ci, color=SLATE_LIGHT, alpha=0.45, label="95% white-noise band")
    axes[0].axhline(0, color=NAVY, lw=0.7)
    axes[0].set_title("A. Residual ACF: Eliminating Autocorrelation")
    axes[0].set_xlabel("Lag (weeks)")
    axes[0].set_ylabel("ACF")
    axes[0].legend(fontsize=7.6, loc="upper right")
    _clean_spines(axes[0])

    # Panel B: Standard error inflation (Spurious Precision trap!)
    short_lbl = {"paid_search": "Search", "ctv": "CTV", "paid_social": "Social", "display": "Display", "email": "Email"}
    feats = [f"media_{c}" for c in channels if c in short_lbl]
    o_map = ols_coefs.set_index("feature")["se"].to_dict()
    p_map = pw_coefs.set_index("feature")["se"].to_dict()
    a_map = arma_coefs.set_index("feature")["se"].to_dict()
    x = np.arange(len(feats))
    w = 0.26
    axes[1].bar(x - w, [o_map.get(f, 0) for f in feats], width=w, color=CORAL, alpha=0.88, label="Naive OLS SE")
    axes[1].bar(x, [p_map.get(f, 0) for f in feats], width=w, color=AMBER, alpha=0.88, label="Prais-Winsten SE")
    axes[1].bar(x + w, [a_map.get(f, 0) for f in feats], width=w, color=BLUE, alpha=0.90, label="ARMA(1,1) GLS SE")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([short_lbl[f.replace("media_", "")] for f in feats], fontsize=8.8)
    axes[1].set_ylabel("Coefficient Standard Error")
    axes[1].set_title("B. Spurious Precision: Naive OLS SE Too Narrow")
    axes[1].legend(fontsize=7.8)
    _clean_spines(axes[1])

    # Panel C: AR & MA characteristic roots (stationarity & invertibility!)
    theta = np.linspace(0, 2 * np.pi, 200)
    axes[2].plot(np.cos(theta), np.sin(theta), color=NAVY, lw=1.2, ls="--", label="Unit circle |z|=1")
    lim = 3.2
    for rx, ry in zip(arma_diag["ar_roots_real"], arma_diag["ar_roots_imag"]):
        rad = np.hypot(rx, ry)
        if rad <= lim * 0.92:
            axes[2].scatter(rx, ry, s=110, color=BLUE, marker="o", zorder=5, label=f"AR root (|z|={rad:.2f})")
        else:
            axes[2].annotate(f"AR |z|={rad:.1f} →", xy=(lim * 0.93, 0.25), ha="right", fontsize=7.8, color=BLUE, fontweight="bold")
    for rx, ry in zip(arma_diag["ma_roots_real"], arma_diag["ma_roots_imag"]):
        rad = np.hypot(rx, ry)
        if rad <= lim * 0.92:
            axes[2].scatter(rx, ry, s=110, color=TEAL, marker="D", zorder=5, label=f"MA root (|z|={rad:.2f})")
        else:
            axes[2].annotate(
                f"MA root\n|z|={rad:.1f} →\n(invertible)",
                xy=(lim * 0.95, 0.0), xytext=(1.55, 1.35),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.3),
                fontsize=7.5, color=TEAL, fontweight="bold",
            )
    axes[2].axhline(0, color=SLATE_LIGHT, lw=0.8)
    axes[2].axvline(0, color=SLATE_LIGHT, lw=0.8)
    axes[2].set_xlim(-lim, lim)
    axes[2].set_ylim(-lim, lim)
    axes[2].set_aspect("equal", "box")
    axes[2].set_xlabel("Real")
    axes[2].set_ylabel("Imaginary")
    axes[2].set_title("C. ARMA(1,1) Roots (Outside => Stable & Invertible)")
    axes[2].legend(fontsize=7.6, loc="lower left")
    _clean_spines(axes[2])

    fig.tight_layout(pad=1.0)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def plot_var_irf(var_results: dict[str, Any], out_path: Path) -> None:
    _apply_style()
    show = ["ctv", "paid_social", "paid_search", "display"]
    fig, axes = plt.subplots(1, len(show), figsize=(13.8, 3.7), dpi=180, sharey=True)
    for ax, ch in zip(axes, show):
        c = var_results["irf_curves"][ch]
        h = c["horizon"]
        ax.plot(h, c["cum_log_rev"], color=CH_COLORS[ch], lw=2.0, marker="o", ms=3.5)
        ax.fill_between(h, c["cum_lower_95"], c["cum_upper_95"], color=CH_COLORS[ch], alpha=0.18)
        ax.axhline(0, color=NAVY, lw=0.8, ls="--")
        ax.set_title(f"{CH_LABELS[ch]} (+1 SD Shock)")
        ax.set_xlabel("Weeks After Shock")
        if ch == show[0]:
            ax.set_ylabel("Cumulative log(Revenue) Response")
        _clean_spines(ax)
    fig.suptitle("VAR Orthogonalized Cumulative IRFs — Non-Parametric Adstock Carryover Check", fontweight="bold", color=NAVY, y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def plot_bsts_decomposition_and_ppc(
    tr_df: pd.DataFrame,
    bsts_model: Any,
    ppc: dict[str, Any],
    channels: list[str],
    out_path: Path,
) -> None:
    _apply_style()
    fig = plt.figure(figsize=(13.8, 6.2), dpi=180)
    gs = GridSpec(2, 3, height_ratios=[1.0, 1.0], hspace=0.44, wspace=0.30)
    dates = pd.to_datetime(tr_df["date"])

    # Top-left: Latent trend & seasonal
    ax1 = fig.add_subplot(gs[0, 0:2])
    ax1.plot(dates, np.exp(tr_df["log_revenue"]) / 1e3, color=SLATE, lw=1.0, alpha=0.65, label="Actual revenue ($K)")
    ax1.plot(dates, np.exp(bsts_model.level_mean_) / 1e3, color=NAVY, lw=2.0, label="Latent local linear trend")
    ax1.plot(dates, np.exp(bsts_model.level_mean_ + bsts_model.season_mean_) / 1e3, color=TEAL, lw=1.5, ls="--", label="Trend + stochastic seasonal")
    ax1.set_title("BSTS State Space Decomposition (Train Period)")
    ax1.set_ylabel("Revenue ($K / week)")
    ax1.legend(loc="upper left", ncol=3)
    _clean_spines(ax1)

    # Top-right: Spike-and-slab PIP bar chart
    ax2 = fig.add_subplot(gs[0, 2])
    coefs = bsts_model.get_coefficients().set_index("feature")
    pips = [float(coefs.loc[f"media_{c}", "pip"]) for c in channels]
    y_pos = np.arange(len(channels))
    ax2.barh(y_pos, pips, color=[CH_COLORS[c] for c in channels], alpha=0.90)
    ax2.axvline(0.5, color=SLATE, ls="--", lw=1.0, label="50% inclusion threshold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([CH_LABELS[c] for c in channels])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.08)
    ax2.set_xlabel("Posterior Inclusion Probability (PIP)")
    ax2.set_title("Spike-and-Slab Variable Selection")
    for i, v in enumerate(pips):
        if v >= 0.88:
            ax2.text(v - 0.03, i, f"{v:.2f}", va="center", ha="right", fontsize=8.0, color="white", fontweight="bold")
        else:
            ax2.text(v + 0.025, i, f"{v:.2f}", va="center", ha="left", fontsize=8.0, color=NAVY, fontweight="bold")
    _clean_spines(ax2)

    # Bottom-left: PPC density overlay
    ax3 = fig.add_subplot(gs[1, 0])
    y_obs = bsts_model.y_train_
    y_rep = ppc["y_rep_samples"]
    bins = np.linspace(y_obs.min() - 0.1, y_obs.max() + 0.1, 22)
    for k in range(min(40, len(y_rep))):
        hist, edges = np.histogram(y_rep[k], bins=bins, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax3.plot(centers, hist, color=TEAL, alpha=0.14, lw=0.8)
    hist_o, edges_o = np.histogram(y_obs, bins=bins, density=True)
    ax3.plot(0.5 * (edges_o[:-1] + edges_o[1:]), hist_o, color=NAVY, lw=2.2, label="Observed log(rev)")
    ax3.set_title("PPC: Replicated vs Observed Density")
    ax3.set_xlabel("log(Revenue)")
    ax3.set_ylabel("Density")
    ax3.legend(fontsize=8.0)
    _clean_spines(ax3)

    # Bottom-middle: PPC lag-1 ACF & SD check
    ax4 = fig.add_subplot(gs[1, 1])
    stat_names = ["mean", "sd", "skew", "max", "lag1_acf"]
    pvals = [ppc["bayesian_pvalues"][s] for s in stat_names]
    ax4.barh(stat_names, pvals, color=BLUE, alpha=0.82)
    ax4.axvspan(0.05, 0.95, color=GREEN, alpha=0.12, label="Healthy band [0.05, 0.95]")
    ax4.axvline(0.5, color=NAVY, ls="--", lw=1.0)
    ax4.set_xlim(0, 1.0)
    ax4.set_xlabel("Bayesian p-value P(T_rep >= T_obs | y)")
    ax4.set_title("PPC Bayesian p-values")
    ax4.legend(fontsize=7.8, loc="lower right")
    _clean_spines(ax4)

    # Bottom-right: Posterior beta densities for CTV vs Search vs Decoy
    ax5 = fig.add_subplot(gs[1, 2])
    for ch in ["ctv", "paid_search", "radio_decoy"]:
        idx = bsts_model.cols_.index(f"media_{ch}")
        draws = bsts_model.beta_draws_[:, idx]
        # Exclude exact zero spike for radio_decoy display density while annotating it
        plot_draws = draws if ch != "radio_decoy" else draws[draws != 0]
        if len(plot_draws) > 10:
            ax5.hist(plot_draws, bins=26, density=True, alpha=0.52, color=CH_COLORS[ch], label=CH_LABELS[ch])
    ax5.axvline(0, color=NAVY, ls="--", lw=1.0)
    ax5.set_ylim(0, 18)
    decoy_zero_pct = 100.0 * float(np.mean(bsts_model.beta_draws_[:, bsts_model.cols_.index("media_radio_decoy")] == 0))
    ax5.text(0.02, 16.5, f"Decoy spike at 0:\n{decoy_zero_pct:.0f}% of draws", fontsize=7.0, color=SLATE, va="top")
    ax5.set_title("Posterior beta Draws (Key Channels)")
    ax5.set_xlabel("Log-revenue coefficient beta")
    ax5.set_ylabel("Density")
    ax5.legend(fontsize=7.8, loc="upper right")
    _clean_spines(ax5)

    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def plot_backtest_and_q4_forecast(
    test_df: pd.DataFrame,
    test_preds: dict[str, Any],
    cv_summary: list[dict[str, Any]],
    out_path: Path,
) -> None:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.7), dpi=180, gridspec_kw={"width_ratios": [1.35, 1.0]})

    dates = pd.to_datetime(test_df["date"])
    y_act = test_df["revenue"].to_numpy() / 1e3
    bsts_p = test_preds["bsts_causal_impact"].to_original_scale()
    sn_p = test_preds["seasonal_naive"].to_original_scale()
    ml_p = test_preds["ml_hgb_challenger"].to_original_scale()

    ax1.fill_between(dates, bsts_p.lower_95 / 1e3, bsts_p.upper_95 / 1e3, color=TEAL, alpha=0.16, label="BSTS 95% PI")
    ax1.fill_between(dates, bsts_p.lower_80 / 1e3, bsts_p.upper_80 / 1e3, color=TEAL, alpha=0.28, label="BSTS 80% PI")
    ax1.plot(dates, y_act, color=NAVY, lw=2.2, marker="o", ms=4.5, label="Actual Revenue")
    ax1.plot(dates, bsts_p.mean / 1e3, color=TEAL, lw=2.0, ls="--", label="BSTS Forecast")
    ax1.plot(dates, sn_p.mean / 1e3, color=SLATE, lw=1.3, ls=":", label="Seasonal Naive")
    ax1.plot(dates, ml_p.mean / 1e3, color=CORAL, lw=1.4, ls="-.", label="ML HGB Challenger")
    ax1.set_title("One-Shot Final Quarter Test Forecast (13 Untouched Weeks)")
    ax1.set_ylabel("Revenue ($K / week)")
    ax1.tick_params(axis="x", rotation=25)
    ax1.legend(fontsize=7.6, ncol=2, loc="upper left")
    _clean_spines(ax1)

    cv_df = pd.DataFrame(cv_summary).sort_values("crps", ascending=True)
    colors = [TEAL if m == "bsts_causal_impact" else SLATE if m == "seasonal_naive" else BLUE for m in cv_df["model"]]
    labels = [
        {
            "bsts_causal_impact": "BSTS (State Space)",
            "arma_error_gls": "ARMA(1,1) GLS",
            "prais_winsten_ar1": "Prais-Winsten AR(1)",
            "naive_ols": "Naive OLS",
            "varx": "VARX",
            "ml_hgb_challenger": "ML HGB Challenger",
            "seasonal_naive": "Seasonal Naive",
        }.get(m, m)
        for m in cv_df["model"]
    ]
    bars = ax2.barh(labels, cv_df["crps"], color=colors, alpha=0.9)
    ax2.invert_yaxis()
    ax2.set_xlabel("CRPS (log scale — lower is better)")
    ax2.set_title("Rolling-Origin CV (4 Folds, Purge Gap = 4 wks)")
    for b in bars:
        w = b.get_width()
        ax2.text(w + 0.0005, b.get_y() + b.get_height() / 2, f"{w:.4f}", va="center", fontsize=8.0, color=NAVY)
    _clean_spines(ax2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def plot_geo_holdout_and_placebos(
    geo_res: dict[str, Any],
    placebo_time: list[dict[str, Any]],
    out_path: Path,
) -> None:
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.5), dpi=180)

    # Panel A: Geo holdout treated vs synthetic-control BSTS counterfactual
    s = geo_res["series"]
    dt = pd.to_datetime(s["dates"])
    act = np.asarray(s["actual_rev"]) / 1e3
    cf = np.asarray(s["cf_mean"]) / 1e3
    lo = np.asarray(s["cf_lower_95"]) / 1e3
    hi = np.asarray(s["cf_upper_95"]) / 1e3
    post_start = pd.to_datetime(s["post_dates"][0])
    axes[0].plot(dt, act, color=NAVY, lw=2.0, label="Treated DMAs (Actual)")
    axes[0].plot(dt, cf, color=TEAL, lw=1.9, ls="--", label="Synthetic Control BSTS")
    axes[0].fill_between(dt, lo, hi, color=TEAL, alpha=0.22, label="95% CI")
    axes[0].axvline(post_start, color=CORAL, ls=":", lw=1.5)
    axes[0].axvspan(post_start, dt[-1], color=CORAL, alpha=0.10, label="4-wk CTV Blackout")
    axes[0].set_title("A. Geo-Holdout CausalImpact (3 Treated DMAs)")
    axes[0].set_ylabel("Revenue ($K / week)")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend(fontsize=7.4, loc="lower left")
    _clean_spines(axes[0])

    # Panel B: Placebo-in-space bar chart
    p_geos = geo_res["placebo_space_geos"]
    names = ["REAL TREATED\n(CTV=0)"] + [g["geo"].replace("_", " ") for g in p_geos]
    vals = [geo_res["rel_effect_pct"]] + [g["rel_effect_pct"] for g in p_geos]
    cols = [CORAL] + [SLATE for _ in p_geos]
    y_pos = np.arange(len(names))
    axes[1].barh(y_pos, vals, color=cols, alpha=0.88)
    axes[1].axvline(0, color=NAVY, lw=0.8)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(names, fontsize=8.0)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Relative 4-wk Revenue Effect (%)")
    axes[1].set_title(f"B. Placebo-in-Space (rank p = {geo_res['placebo_space_rank_pvalue']:.3f})")
    _clean_spines(axes[1])

    # Panel C: Placebo-in-time errorbar chart
    pt_labels = [p["start_date"] for p in placebo_time]
    pt_eff = [p["cum_effect_usd"] / 1e3 for p in placebo_time]
    pt_lo = [p["cum_effect_usd"] / 1e3 - p["lower_95_usd"] / 1e3 for p in placebo_time]
    pt_hi = [p["upper_95_usd"] / 1e3 - p["cum_effect_usd"] / 1e3 for p in placebo_time]
    xp = np.arange(len(pt_labels))
    axes[2].errorbar(xp, pt_eff, yerr=[pt_lo, pt_hi], fmt="o", color=TEAL, ecolor=NAVY, elinewidth=1.8, capsize=6, ms=7)
    axes[2].axhline(0, color=CORAL, ls="--", lw=1.2, label="Null (0 lift)")
    axes[2].set_xticks(xp)
    axes[2].set_xticklabels(pt_labels, rotation=15, fontsize=8.3)
    axes[2].set_ylabel("Fake 4-wk Cumulative Lift ($K)")
    axes[2].set_title("C. Placebo-in-Time (All 95% CIs Cover 0)")
    axes[2].legend(fontsize=8.0)
    _clean_spines(axes[2])

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def plot_sensitivity_and_optimizer(
    sensitivity_rows: list[dict[str, Any]],
    transformer: MediaFeatureTransformer,
    scenarios: dict[str, dict[str, Any]],
    paid_channels: list[str],
    out_path: Path,
) -> None:
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7), dpi=180)

    # Panel A: Prior sensitivity forest plot for CTV & Paid Search
    sdf = pd.DataFrame(sensitivity_rows)
    settings = list(dict.fromkeys(sdf["prior_setting"].tolist()))
    y_idx = np.arange(len(settings))
    for ch, offset, col in [("ctv", -0.14, TEAL), ("paid_search", 0.14, AMBER)]:
        sub = sdf[sdf["channel"] == ch].set_index("prior_setting").reindex(settings)
        m = sub["beta_mean"].to_numpy()
        lo = m - sub["beta_lower_95"].to_numpy()
        hi = sub["beta_upper_95"].to_numpy() - m
        axes[0].errorbar(m, y_idx + offset, xerr=[lo, hi], fmt="o", color=col, capsize=3.5, lw=1.5, ms=5.5, label=CH_LABELS[ch])
    axes[0].set_yticks(y_idx)
    axes[0].set_yticklabels(settings, fontsize=8.2)
    axes[0].invert_yaxis()
    axes[0].axvline(0, color=SLATE, ls="--", lw=0.8)
    axes[0].set_xlabel("Posterior beta (mean & 95% CI)")
    axes[0].set_title("A. Bayesian Prior Sensitivity")
    axes[0].legend(fontsize=8.0)
    _clean_spines(axes[0])

    # Panel B: Hill saturation curves with current vs optimal markers
    sq = scenarios["status_quo"]["weekly_spend"]
    opt = scenarios["optimal_guardrails"]["weekly_spend"]
    x_grid = np.linspace(0, 60000, 200)
    for ch in ["ctv", "paid_search", "paid_social"]:
        p = transformer.params_[ch]
        yg = hill_saturation(x_grid, p.hill_k, p.hill_s)
        axes[1].plot(x_grid / 1e3, yg, color=CH_COLORS[ch], lw=1.9, label=CH_LABELS[ch])
        ysq = float(hill_saturation(sq[ch], p.hill_k, p.hill_s))
        yop = float(hill_saturation(opt[ch], p.hill_k, p.hill_s))
        axes[1].scatter(sq[ch] / 1e3, ysq, color=CH_COLORS[ch], s=55, edgecolor=NAVY, zorder=5)
        axes[1].scatter(opt[ch] / 1e3, yop, color=CH_COLORS[ch], s=75, marker="^", edgecolor=NAVY, zorder=6)
    axes[1].set_xlabel("Weekly Spend ($K)")
    axes[1].set_ylabel("Saturation H(spend; K, S)")
    axes[1].set_title("B. Hill Curves (● Status Quo, ▲ Optimal)")
    axes[1].legend(fontsize=8.0)
    _clean_spines(axes[1])

    # Panel C: Annual paid budget reallocation bar chart
    x = np.arange(len(paid_channels))
    w = 0.26
    sq_a = [scenarios["status_quo"]["annual_spend"][c] / 1e6 for c in paid_channels]
    mv_a = [scenarios["shift_20pct_search_to_ctv"]["annual_spend"][c] / 1e6 for c in paid_channels]
    op_a = [scenarios["optimal_guardrails"]["annual_spend"][c] / 1e6 for c in paid_channels]
    axes[2].bar(x - w, sq_a, width=w, color=SLATE, alpha=0.85, label="Status Quo ($4M)")
    axes[2].bar(x, mv_a, width=w, color=AMBER, alpha=0.88, label="20% Search -> CTV")
    axes[2].bar(x + w, op_a, width=w, color=TEAL, alpha=0.92, label="Posterior Optimal ($4M)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([CH_LABELS[c] for c in paid_channels], fontsize=8.5)
    axes[2].set_ylabel("Annual Spend ($M / yr)")
    axes[2].set_title("C. Budget Reallocation Scenarios")
    axes[2].legend(fontsize=7.6)
    _clean_spines(axes[2])

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def plot_where_money_went_infographic(
    shapley: dict[str, Any],
    scenarios: dict[str, Any],
    geo_res: dict[str, Any],
    headline_ratio: float,
    out_path: Path,
) -> None:
    """Signature executive storytelling deliverable: Shapley Waterfall + ROI table + headline."""
    _apply_style()
    fig = plt.figure(figsize=(12.6, 9.2), dpi=200)
    fig.patch.set_facecolor(BG)
    gs = GridSpec(3, 1, height_ratios=[0.62, 1.55, 1.25], hspace=0.46)

    # Header banner
    ax_h = fig.add_subplot(gs[0])
    ax_h.set_xlim(0, 1)
    ax_h.set_ylim(0, 1)
    ax_h.axis("off")
    ax_h.add_patch(
        mpatches.FancyBboxPatch((0.0, 0.02), 1.0, 0.96, boxstyle="round,pad=0.0,rounding_size=0.03", facecolor=NAVY, edgecolor="none", transform=ax_h.transAxes)
    )
    ax_h.text(0.028, 0.72, "WHERE DID THE MONEY GO?   •   THE MARKETING COMPASS", color="#94A3B8", fontsize=8.8, fontweight="bold", transform=ax_h.transAxes, parse_math=False)
    shift = scenarios["shift_20pct_search_to_ctv"]
    delta_str = f"${shift['annual_rev_delta_usd']/1e3:+,.0f}K/yr"
    headline = (
        f"CTV's incremental ROI is {headline_ratio:.1f}× paid search's; reallocating 20% of search budget to CTV\n"
        f"projects {delta_str} in total revenue ({shift['new_customer_rev_lift_pct']:+.1f}% new-customer revenue)."
    )
    ax_h.text(0.028, 0.19, headline, color="white", fontsize=11.0, fontweight="bold", transform=ax_h.transAxes, linespacing=1.35, parse_math=False)

    # Middle: Exact Shapley Waterfall Chart
    ax_w = fig.add_subplot(gs[1])
    ch_rows = sorted(shapley["channels"], key=lambda r: r["est_lift_usd"], reverse=True)
    labels = ["Baseline\n(Org.+Season\n+Macro)"] + [CH_LABELS[r["channel"]].replace(" (Owned)", "\n(Owned)").replace(" (Decoy)", "\n(Decoy)") for r in ch_rows] + ["Actual\nRevenue"]
    base_val = shapley["baseline_revenue_usd"] / 1e6
    deltas = [r["est_lift_usd"] / 1e6 for r in ch_rows]
    total_val = shapley["total_actual_revenue_usd"] / 1e6

    bottoms = [0.0]
    heights = [base_val]
    colors = [SLATE]
    running = base_val
    for r, d in zip(ch_rows, deltas):
        if d >= 0:
            bottoms.append(running)
            heights.append(d)
            colors.append(CH_COLORS[r["channel"]])
        else:
            bottoms.append(running + d)
            heights.append(-d)
            colors.append(CORAL)
        running += d
    bottoms.append(0.0)
    heights.append(total_val)
    colors.append(NAVY)

    x = np.arange(len(labels))
    bars = ax_w.bar(x, heights, bottom=bottoms, color=colors, width=0.62, edgecolor="white", linewidth=0.8)

    # Connector lines
    run_line = base_val
    for i, d in enumerate(deltas):
        ax_w.plot([i + 0.31, i + 0.69], [run_line, run_line], color="#94A3B8", lw=0.9, ls="--")
        run_line += d
    ax_w.plot([len(deltas) + 0.31, len(deltas) + 0.69], [total_val, total_val], color="#94A3B8", lw=0.9, ls="--")

    # Value labels
    ax_w.text(0, base_val + 0.45, f"${base_val:.2f}M", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY)
    run_lbl = base_val
    for i, d in enumerate(deltas, start=1):
        top_y = run_lbl + d if d >= 0 else run_lbl
        ax_w.text(i, top_y + 0.35, f"{d:+.2f}M", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=NAVY)
        run_lbl += d
    ax_w.text(len(labels) - 1, total_val + 0.45, f"${total_val:.2f}M", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=NAVY)

    ax_w.set_xticks(x)
    ax_w.set_xticklabels(labels, fontsize=8.8, fontweight="bold")
    ax_w.set_ylim(0, total_val * 1.15)
    ax_w.set_ylabel("Cumulative Training Revenue ($M, 143 weeks)")
    ax_w.set_title("Exact Shapley Revenue Decomposition — Order-Independent Causal Attribution (Additivity Error < $0.01)")
    _clean_spines(ax_w)

    # Bottom: Channel ROI Table with 95% credible intervals
    ax_t = fig.add_subplot(gs[2])
    ax_t.axis("off")
    ax_t.set_title("Channel Causal ROI & Incremental Lift Table (95% Credible Intervals, Synthetic DTC Benchmark)", pad=10)
    col_labels = ["Channel", "Spend", "Est. Lift (95% CI)", "Est. ROI (95% CI)", "mROI", "PIP", "Last-Click %"]
    cell_text = []
    for r in ch_rows:
        cell_text.append(
            [
                CH_LABELS[r["channel"]],
                _fmt_money(r["spend_usd"]),
                f"{_fmt_money(r['est_lift_usd'])}  [{_fmt_money(r['est_lift_lower_95'])}, {_fmt_money(r['est_lift_upper_95'])}]",
                f"{r['est_roi']:.2f}×  [{r['est_roi_lower_95']:.2f}, {r['est_roi_upper_95']:.2f}]",
                f"{r['est_mroi']:.2f}×",
                f"{r['pip']:.2f}",
                f"{r['last_click_share_pct']:.1f}%",
            ]
        )
    tbl = ax_t.table(
        cellText=cell_text,
        colLabels=col_labels,
        colWidths=[0.14, 0.09, 0.27, 0.21, 0.08, 0.08, 0.13],
        cellLoc="center",
        loc="center",
        bbox=[0.0, 0.17, 1.0, 0.78],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.1)
    for (row_i, col_i), cell in tbl.get_celld().items():
        cell.set_edgecolor("#E2E8F0")
        cell.get_text().set_parse_math(False)
        if row_i == 0:
            cell.set_facecolor(NAVY)
            cell.set_text_props(color="white", fontweight="bold")
        elif row_i % 2 == 1:
            cell.set_facecolor(CARD)
        else:
            cell.set_facecolor("#F8FAFC")

    ax_t.text(
        0.0,
        0.02,
        (
            f"Validated against a 4-week geo-holdout experiment (CTV blackout in 3 DMAs: "
            f"est. loss {_fmt_money(geo_res['est_treated_rev_loss_4w'])}, "
            f"iROI = {geo_res['est_holdout_iroi']:.2f}×, "
            f"placebo-in-space rank p = {geo_res['placebo_space_rank_pvalue']:.3f}). "
            f"Synthetic ground-truth benchmark simulating a $4M/yr DTC brand."
        ),
        fontsize=7.9,
        color=SLATE,
        style="italic",
        transform=ax_t.transAxes,
        parse_math=False,
    )

    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
