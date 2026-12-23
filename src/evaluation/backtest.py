"""Rolling-origin CV with purge gap + one-shot final quarter test harness."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import evaluate_prediction
from src.evaluation.tests_stat import diebold_mariano_test, kupiec_uc_test
from src.features.transforms import MediaFeatureTransformer
from src.models.arma_regression import ARMAErrorRegression, PraisWinstenModel
from src.models.base import PredictionResult
from src.models.baselines import NaiveOLSModel, SeasonalNaiveModel
from src.models.bsts import BSTSModel
from src.models.ml_challenger import MLChallengerModel
from src.models.varx import VARXRevenueModel


def build_rolling_folds(
    n_train_total: int,
    n_folds: int = 4,
    horizon: int = 4,
    purge_gap: int = 4,
) -> list[dict[str, int]]:
    """Construct expanding-window rolling-origin folds with strict purge gap >= horizon.

    Guarantees: train_end + purge_gap <= val_start for every fold.
    """
    if purge_gap < horizon:
        raise ValueError(f"purge_gap ({purge_gap}) must be >= horizon ({horizon}) to prevent leakage.")
    folds: list[dict[str, int]] = []
    # Anchor last validation fold at end of train_total (excluding final quarter holdout!)
    step = horizon
    for k in range(n_folds - 1, -1, -1):
        val_end = n_train_total - k * step
        val_start = val_end - horizon
        train_end = val_start - purge_gap
        if train_end < 65:
            raise ValueError(f"Insufficient training observations ({train_end}) for fold {k}.")
        folds.append(
            {
                "fold": n_folds - k,
                "train_start": 0,
                "train_end": train_end,       # exclusive
                "purge_start": train_end,
                "purge_end": val_start,       # exclusive
                "val_start": val_start,
                "val_end": val_end,           # exclusive
            }
        )
    return folds


def _make_model_zoo(cfg: dict[str, Any], seed_offset: int = 0) -> dict[str, tuple[Any, bool]]:
    """Instantiate all models. Boolean flag indicates whether model handles trend/season natively."""
    bc = cfg["models"]["bsts"]
    mc = cfg["models"]["ml_challenger"]
    arma_order = tuple(cfg["models"]["arma_order"])
    seed = int(cfg["project"]["seed"]) + seed_offset
    return {
        "seasonal_naive": (SeasonalNaiveModel(season_length=52), False),
        "naive_ols": (NaiveOLSModel(), False),
        "prais_winsten_ar1": (PraisWinstenModel(), False),
        "arma_error_gls": (ARMAErrorRegression(order=arma_order), False),
        "varx": (VARXRevenueModel(maxlags=cfg["models"]["varx_maxlags"]), False),
        "ml_hgb_challenger": (
            MLChallengerModel(
                max_depth=mc["max_depth"],
                learning_rate=mc["learning_rate"],
                max_iter=mc["max_iter"],
                min_samples_leaf=mc["min_samples_leaf"],
                seed=seed,
            ),
            False,
        ),
        "bsts_causal_impact": (
            BSTSModel(
                n_harmonics=cfg["features"]["fourier_k"],
                seasonal_period=cfg["features"]["seasonal_period"],
                n_chains=2,  # faster during CV folds; full 4 chains on final fit!
                n_warmup=300,
                n_samples=300,
                zellner_g=bc["zellner_g"],
                prior_inclusion_prob=bc["prior_inclusion_prob"],
                level_ig_a=bc["level_ig_a"],
                level_ig_b=bc["level_ig_b"],
                slope_ig_a=bc["slope_ig_a"],
                slope_ig_b=bc["slope_ig_b"],
                season_ig_a=bc["season_ig_a"],
                season_ig_b=bc["season_ig_b"],
                obs_ig_a=bc["obs_ig_a"],
                obs_ig_b=bc["obs_ig_b"],
                seed=seed,
            ),
            True,
        ),
    }


def _concat_predictions(preds: list[PredictionResult]) -> PredictionResult:
    return PredictionResult(
        mean=np.concatenate([p.mean for p in preds]),
        lower_80=np.concatenate([p.lower_80 for p in preds]),
        upper_80=np.concatenate([p.upper_80 for p in preds]),
        lower_90=np.concatenate([p.lower_90 for p in preds]),
        upper_90=np.concatenate([p.upper_90 for p in preds]),
        lower_95=np.concatenate([p.lower_95 for p in preds]),
        upper_95=np.concatenate([p.upper_95 for p in preds]),
        draws=np.concatenate([p.draws for p in preds], axis=1)
        if all(p.draws is not None for p in preds)
        else None,
    )


def run_rolling_cv_and_final_test(
    nat_df: pd.DataFrame,
    cfg: dict[str, Any],
    channels: list[str],
    control_cols: list[str],
) -> dict[str, Any]:
    """Run leak-free rolling-origin CV + one-shot final quarter test."""
    n_total = len(nat_df)
    n_test = int(cfg["project"]["final_quarter_weeks"])
    n_train_total = n_total - n_test

    folds = build_rolling_folds(
        n_train_total=n_train_total,
        n_folds=int(cfg["backtest"]["n_folds"]),
        horizon=int(cfg["backtest"]["horizon"]),
        purge_gap=int(cfg["backtest"]["purge_gap"]),
    )

    fc_cfg = cfg["features"]
    oos_preds: dict[str, list[PredictionResult]] = {}
    oos_y: list[np.ndarray] = []
    fold_records: list[dict[str, Any]] = []

    for f in folds:
        tr_df = nat_df.iloc[f["train_start"] : f["train_end"]].copy()
        va_df = nat_df.iloc[f["val_start"] : f["val_end"]].copy()
        hist_before_val = nat_df.iloc[: f["val_start"]].copy()
        y_tr = tr_df["log_revenue"].to_numpy(dtype=float)
        y_va = va_df["log_revenue"].to_numpy(dtype=float)
        oos_y.append(y_va)

        # Fit transformers STRICTLY on training fold rows!
        tfm_reg = MediaFeatureTransformer(
            channels=channels,
            control_cols=control_cols,
            adstock_grid=fc_cfg["adstock_grid"],
            hill_k_quantiles=fc_cfg["hill_k_quantiles"],
            hill_s_grid=fc_cfg["hill_s_grid"],
            fourier_k=fc_cfg["fourier_k"],
            seasonal_period=fc_cfg["seasonal_period"],
            include_fourier=True,
            include_trend=True,
        )
        X_tr_reg = tfm_reg.fit_transform(tr_df, y_tr)
        X_va_reg = tfm_reg.transform(va_df, history_df=hist_before_val)

        # BSTS carries trend & seasonality inside the state space -> reuse learned adstock/Hill!
        tfm_bsts = tfm_reg.clone_with_params(tfm_reg.params_)
        tfm_bsts.include_fourier = False
        tfm_bsts.include_trend = False
        X_tr_bsts = tfm_bsts.transform(tr_df)
        X_va_bsts = tfm_bsts.transform(va_df, history_df=hist_before_val)

        # Note: for multi-step predictions bridging purge gap of length purge_gap,
        # ARMA/VARX/BSTS should step through the gap cleanly using past-only X_gap!
        gap_df = nat_df.iloc[f["train_end"] : f["val_start"]].copy()
        X_gap_reg = tfm_reg.transform(gap_df, history_df=nat_df.iloc[: f["train_end"]])
        X_gap_bsts = tfm_bsts.transform(gap_df, history_df=nat_df.iloc[: f["train_end"]])
        X_gap_va_reg = pd.concat([X_gap_reg, X_va_reg], axis=0)
        X_gap_va_bsts = pd.concat([X_gap_bsts, X_va_bsts], axis=0)

        zoo = _make_model_zoo(cfg, seed_offset=f["fold"] * 17)
        for m_name, (model, is_bsts) in zoo.items():
            X_tr_use = X_tr_bsts if is_bsts else X_tr_reg
            X_fc_use = X_gap_va_bsts if is_bsts else X_gap_va_reg
            if m_name == "varx":
                model.fit(X_tr_use, y_tr, organic_sessions=tr_df["organic_sessions"].to_numpy(dtype=float))
                p_full = model.predict(X_fc_use)
            elif m_name in {"seasonal_naive", "naive_ols", "ml_hgb_challenger"}:
                model.fit(X_tr_use, y_tr)
                p_full = model.predict(X_va_bsts if is_bsts else X_va_reg)
            else:
                model.fit(X_tr_use, y_tr)
                p_full = model.predict(X_fc_use)

            # Slice strictly to validation horizon (last h steps)
            h = len(y_va)
            if len(p_full.mean) > h:
                p_va = PredictionResult(
                    mean=p_full.mean[-h:],
                    lower_80=p_full.lower_80[-h:],
                    upper_80=p_full.upper_80[-h:],
                    lower_90=p_full.lower_90[-h:],
                    upper_90=p_full.upper_90[-h:],
                    lower_95=p_full.lower_95[-h:],
                    upper_95=p_full.upper_95[-h:],
                    draws=p_full.draws[:, -h:] if p_full.draws is not None else None,
                )
            else:
                p_va = p_full

            oos_preds.setdefault(m_name, []).append(p_va)
            fm = evaluate_prediction(y_va, p_va, y_tr)
            fm.update({"fold": f["fold"], "model": m_name})
            fold_records.append(fm)

    # Aggregate CV summary across all folds (concatenated strictly OOS predictions)
    y_all_oos = np.concatenate(oos_y)
    y_train_ref = nat_df["log_revenue"].to_numpy(dtype=float)[:n_train_total]
    cv_summary: list[dict[str, Any]] = []
    concat_preds: dict[str, PredictionResult] = {}
    for m_name, plist in oos_preds.items():
        cp = _concat_predictions(plist)
        concat_preds[m_name] = cp
        metrics = evaluate_prediction(y_all_oos, cp, y_train_ref)
        kup = kupiec_uc_test(y_all_oos, cp.lower_90, cp.upper_90, nominal_coverage=0.90)
        cv_summary.append(
            {
                "model": m_name,
                **{k: round(v, 5) for k, v in metrics.items()},
                "kupiec_90_pvalue": kup["pvalue"],
                "kupiec_90_calibrated": kup["calibrated_at_5pct"],
            }
        )

    # Diebold-Mariano tests: BSTS vs every challenger on squared error (log scale)
    dm_vs_bsts: list[dict[str, Any]] = []
    bsts_pred_oos = concat_preds["bsts_causal_impact"].mean
    for m_name, cp in concat_preds.items():
        if m_name == "bsts_causal_impact":
            continue
        dm = diebold_mariano_test(
            y_all_oos,
            bsts_pred_oos,
            cp.mean,
            horizon=int(cfg["backtest"]["horizon"]),
            power=2,
        )
        dm_vs_bsts.append({"competitor": m_name, **dm})

    # === ONE-SHOT FINAL QUARTER TEST (strictly untouched weeks n_train_total .. n_total-1) ===
    tr_full = nat_df.iloc[:n_train_total].copy()
    te_full = nat_df.iloc[n_train_total:].copy()
    y_tr_full = tr_full["log_revenue"].to_numpy(dtype=float)
    y_te_full = te_full["log_revenue"].to_numpy(dtype=float)

    tfm_full_reg = MediaFeatureTransformer(
        channels=channels,
        control_cols=control_cols,
        adstock_grid=fc_cfg["adstock_grid"],
        hill_k_quantiles=fc_cfg["hill_k_quantiles"],
        hill_s_grid=fc_cfg["hill_s_grid"],
        fourier_k=fc_cfg["fourier_k"],
        seasonal_period=fc_cfg["seasonal_period"],
        include_fourier=True,
        include_trend=True,
    )
    X_tr_full_reg = tfm_full_reg.fit_transform(tr_full, y_tr_full)
    X_te_full_reg = tfm_full_reg.transform(te_full, history_df=tr_full)

    tfm_full_bsts = tfm_full_reg.clone_with_params(tfm_full_reg.params_)
    tfm_full_bsts.include_fourier = False
    tfm_full_bsts.include_trend = False
    X_tr_full_bsts = tfm_full_bsts.transform(tr_full)
    X_te_full_bsts = tfm_full_bsts.transform(te_full, history_df=tr_full)

    # Full 4-chain BSTS for final test & inference
    bc = cfg["models"]["bsts"]
    final_bsts = BSTSModel(
        n_harmonics=fc_cfg["fourier_k"],
        seasonal_period=fc_cfg["seasonal_period"],
        n_chains=bc["n_chains"],
        n_warmup=bc["n_warmup"],
        n_samples=bc["n_samples"],
        zellner_g=bc["zellner_g"],
        prior_inclusion_prob=bc["prior_inclusion_prob"],
        level_ig_a=bc["level_ig_a"],
        level_ig_b=bc["level_ig_b"],
        slope_ig_a=bc["slope_ig_a"],
        slope_ig_b=bc["slope_ig_b"],
        season_ig_a=bc["season_ig_a"],
        season_ig_b=bc["season_ig_b"],
        obs_ig_a=bc["obs_ig_a"],
        obs_ig_b=bc["obs_ig_b"],
        seed=int(cfg["project"]["seed"]),
    ).fit(X_tr_full_bsts, y_tr_full)

    final_zoo = _make_model_zoo(cfg, seed_offset=0)
    final_zoo["bsts_causal_impact"] = (final_bsts, True)

    test_summary: list[dict[str, Any]] = []
    test_preds: dict[str, PredictionResult] = {}
    fitted_models: dict[str, Any] = {}
    for m_name, (model, is_bsts) in final_zoo.items():
        X_tr_u = X_tr_full_bsts if is_bsts else X_tr_full_reg
        X_te_u = X_te_full_bsts if is_bsts else X_te_full_reg
        if m_name == "bsts_causal_impact":
            pred = model.predict(X_te_u)
        elif m_name == "varx":
            model.fit(X_tr_u, y_tr_full, organic_sessions=tr_full["organic_sessions"].to_numpy(dtype=float))
            pred = model.predict(X_te_u)
        else:
            model.fit(X_tr_u, y_tr_full)
            pred = model.predict(X_te_u)
        test_preds[m_name] = pred
        fitted_models[m_name] = model
        metrics = evaluate_prediction(y_te_full, pred, y_tr_full)
        kup = kupiec_uc_test(y_te_full, pred.lower_90, pred.upper_90, nominal_coverage=0.90)
        # Dollar-scale MAPE on test quarter
        rev_true = np.exp(y_te_full)
        rev_pred = np.exp(pred.mean) if pred.draws is None else np.mean(np.exp(pred.draws), axis=0)
        rev_mape = float(np.mean(np.abs(rev_true - rev_pred) / rev_true) * 100.0)
        test_summary.append(
            {
                "model": m_name,
                **{k: round(v, 5) for k, v in metrics.items()},
                "revenue_mape_pct": round(rev_mape, 2),
                "kupiec_90_pvalue": kup["pvalue"],
            }
        )

    dm_test_q4: list[dict[str, Any]] = []
    for m_name, pred in test_preds.items():
        if m_name == "bsts_causal_impact":
            continue
        dm = diebold_mariano_test(y_te_full, test_preds["bsts_causal_impact"].mean, pred.mean, horizon=1, power=2)
        dm_test_q4.append({"competitor": m_name, **dm})

    return {
        "folds": folds,
        "fold_records": fold_records,
        "cv_summary": cv_summary,
        "dm_vs_bsts_cv": dm_vs_bsts,
        "test_summary": test_summary,
        "dm_vs_bsts_test": dm_test_q4,
        "y_all_oos": y_all_oos,
        "cv_preds": concat_preds,
        "test_preds": test_preds,
        "final_models": fitted_models,
        "tfm_full_reg": tfm_full_reg,
        "tfm_full_bsts": tfm_full_bsts,
        "X_tr_full_reg": X_tr_full_reg,
        "X_tr_full_bsts": X_tr_full_bsts,
        "X_te_full_reg": X_te_full_reg,
        "X_te_full_bsts": X_te_full_bsts,
        "train_df": tr_full,
        "test_df": te_full,
    }
