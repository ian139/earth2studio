"""Step 2 hillclimb experiments (dev only, OOF leave-one-water-year-out CV).

Run one experiment or a batch:
    uv run python -m snowfall.backtest.experiments --exp exp001_grid_elev_scale
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from snowfall.backtest.pipeline import build_pilot_dataset
from snowfall.backtest.report import generate_html_report
from snowfall.backtest.score import (
    DIAG_JSON,
    REPORTS_DIR,
    load_baseline_forecasts,
    replay_prod_current,
    score_models,
    upsert_scores_csv,
)
from snowfall.backtest.truth import load_truth

EXPERIMENTS_MD = Path("/Users/ian/Projects/earth2studio/snowfall/EXPERIMENTS.md")


def _package_preds(
    df: pd.DataFrame,
    model_name: str,
    snow_in: np.ndarray,
    *,
    p10_in: np.ndarray | None = None,
    p50_in: np.ndarray | None = None,
    p90_in: np.ndarray | None = None,
) -> pd.DataFrame:
    out = df[["init_time_utc", "valid_end_utc", "lead_hours", "station_id", "region"]].copy()
    out["source"] = model_name
    out["snow_in"] = np.maximum(0.0, np.nan_to_num(snow_in, nan=0.0))
    if p10_in is not None and p50_in is not None and p90_in is not None:
        p10_a = np.asarray(p10_in, dtype=np.float64)
        p50_a = np.asarray(p50_in, dtype=np.float64)
        p90_a = np.asarray(p90_in, dtype=np.float64)
        valid = np.isfinite(p10_a) & np.isfinite(p50_a) & np.isfinite(p90_a)
        c10 = np.where(valid, np.maximum(0.0, p10_a), np.nan)
        c50 = np.where(valid, np.maximum(c10, p50_a), np.nan)
        c90 = np.where(valid, np.maximum(c50, p90_a), np.nan)
        out["snow_p10_in"] = c10
        out["snow_p50_in"] = c50
        out["snow_p90_in"] = c90
    else:
        out["snow_p10_in"] = np.nan
        out["snow_p50_in"] = np.nan
        out["snow_p90_in"] = np.nan
    return out


# ---------------------------------------------------------------------------
# exp001: Fix elevation reference from resort mid_ft to NBM grid cell elev
# ---------------------------------------------------------------------------
def run_exp001_grid_elev_scale(df: pd.DataFrame) -> pd.DataFrame:
    dz_ft = np.nan_to_num(df["dz_nbm_ft"].to_numpy(dtype=np.float64), nan=0.0)
    elev_ft = df["elevation_ft"].to_numpy(dtype=np.float64)
    snow_lvl = pd.to_numeric(df["nbm_snow_level_ft"], errors="coerce").to_numpy(dtype=np.float64)
    tw_c = df["tw2m_c"].to_numpy(dtype=np.float64)

    # Scale orographic precip gently using dz relative to grid cell (not resort mid_ft).
    orographic = np.clip(1.0 + dz_ft / 10000.0, 0.85, 1.25)
    # Wet-bulb snow level phase adjustment (allow snow at Tw <= 0.5C; ramp down above)
    phase_tw = np.clip((1.8 - tw_c) / 2.8, 0.05, 1.0)
    below_sl = np.clip(0.5 + (elev_ft - snow_lvl) / 2000.0, 0.1, 1.0)
    has_sl = np.isfinite(snow_lvl)
    phase = np.where(~has_sl | (tw_c <= 0.0) | (elev_ft >= snow_lvl), 1.0, np.maximum(phase_tw, below_sl))
    scale = orographic * phase

    snow = df["nbm_snow_in"].to_numpy(dtype=np.float64) * scale
    has_q = df["nbm_p50_in"].notna().to_numpy()
    p10 = np.where(has_q, df["nbm_p10_in"].to_numpy() * scale, np.nan)
    p50 = np.where(has_q, df["nbm_p50_in"].to_numpy() * scale, np.nan)
    p90 = np.where(has_q, df["nbm_p90_in"].to_numpy() * scale, np.nan)
    return _package_preds(df, "model_exp001", snow, p10_in=p10, p50_in=p50, p90_in=p90)


# ---------------------------------------------------------------------------
# exp002: Physics-based SLR + wet-bulb phase (fixes VT 5.7:1 vs 9.2:1 collapse)
# ---------------------------------------------------------------------------
def _physics_slr_from_temp(t_c: np.ndarray, t700_c: np.ndarray, dgz_flag: np.ndarray) -> np.ndarray:
    """Smooth physical SLR curve driven by surface/700hPa temperature and DGZ overlap."""
    t_eff = np.where(np.isfinite(t700_c), 0.55 * t_c + 0.45 * (t700_c + 6.0), t_c)
    # Typical snow-to-liquid ratio: ~6:1 at 0C, ~10:1 at -3C, ~14:1 at -8C, ~18:1 at -14C
    base_slr = np.clip(7.0 - 0.85 * t_eff, 5.0, 22.0)
    # Modest DGZ bonus when 700 hPa sits inside -18..-12C
    return np.clip(base_slr + 2.0 * np.nan_to_num(dgz_flag, nan=0.0), 5.0, 24.0)


def _physics_snow_estimate(df: pd.DataFrame) -> np.ndarray:
    qpf = np.nan_to_num(df["nbm_qpf_in"].to_numpy(dtype=np.float64), nan=0.0)
    tw_c = np.nan_to_num(df["tw2m_c"].to_numpy(dtype=np.float64), nan=0.0)
    t_c = np.nan_to_num(df["t2m_adj_c"].to_numpy(dtype=np.float64), nan=0.0)
    t700_c = df["t700_c"].to_numpy(dtype=np.float64)
    dgz = df["dgz_flag"].to_numpy(dtype=np.float64)
    dz_ft = np.nan_to_num(df["dz_nbm_ft"].to_numpy(dtype=np.float64), nan=0.0)

    # Wet-bulb logistic snow probability (evaporative cooling allows snow near +1C Tw)
    p_snow = 1.0 / (1.0 + np.exp((tw_c - 0.8) / 0.9))
    slr = _physics_slr_from_temp(t_c, t700_c, dgz)
    oro = np.clip(1.0 + dz_ft / 10000.0, 0.85, 1.25)
    return np.maximum(0.0, qpf * oro * p_snow * slr)


def run_exp002_physics_slr_phase(df: pd.DataFrame) -> pd.DataFrame:
    # Blend NBM ASNOW (scaled by dz) with pure QPF * p_snow(Tw) * SLR_physics.
    base = run_exp001_grid_elev_scale(df)
    phys_snow = _physics_snow_estimate(df)
    nbm_s = base["snow_in"].to_numpy(dtype=np.float64)
    # Use 50/50 blend where QPF exists (fixes NBM's low effective SLR on VT snow days)
    has_qpf = df["nbm_qpf_in"].notna().to_numpy()
    blended = np.where(has_qpf, 0.55 * nbm_s + 0.45 * phys_snow, nbm_s)

    # Scale NBM quantiles proportionally where present
    has_q = df["nbm_p50_in"].notna().to_numpy()
    ratio = np.where(nbm_s > 0.05, np.clip(blended / np.maximum(nbm_s, 0.05), 0.3, 3.0), 1.0)
    p10 = np.where(has_q, df["nbm_p10_in"].to_numpy() * ratio, np.nan)
    p50 = np.where(has_q, df["nbm_p50_in"].to_numpy() * ratio, np.nan)
    p90 = np.where(has_q, df["nbm_p90_in"].to_numpy() * ratio, np.nan)
    return _package_preds(df, "model_exp002", blended, p10_in=p10, p50_in=p50, p90_in=p90)


# ---------------------------------------------------------------------------
# exp003: Wind-shattering SLR penalty + 24h self-weight settling/compaction
# ---------------------------------------------------------------------------
def run_exp003_wind_compaction(df: pd.DataFrame) -> pd.DataFrame:
    base = run_exp002_physics_slr_phase(df)
    snow = base["snow_in"].to_numpy(dtype=np.float64)
    gust = np.nan_to_num(df["nbm_gust_mph"].to_numpy(dtype=np.float64), nan=12.0)
    t_c = np.nan_to_num(df["t2m_adj_c"].to_numpy(dtype=np.float64), nan=-3.0)

    # Wind fracturing above 18 mph reduces SLR up to 22% at extreme gusts (45+ mph).
    wind_factor = 1.0 - 0.22 * np.clip((gust - 18.0) / 30.0, 0.0, 1.0)
    # 24h self-weight settling/compaction on heavy warm snow (>6" and > -4C).
    warm_factor = np.clip((t_c + 8.0) / 8.0, 0.25, 1.0)
    depth_factor = np.clip((snow - 4.0) / 14.0, 0.0, 1.0)
    settle_factor = 1.0 - 0.16 * warm_factor * depth_factor

    adj = wind_factor * settle_factor
    new_snow = snow * adj
    has_q = base["snow_p50_in"].notna().to_numpy()
    p10 = np.where(has_q, base["snow_p10_in"].to_numpy() * adj, np.nan)
    p50 = np.where(has_q, base["snow_p50_in"].to_numpy() * adj, np.nan)
    p90 = np.where(has_q, base["snow_p90_in"].to_numpy() * adj, np.nan)
    return _package_preds(df, "model_exp003", new_snow, p10_in=p10, p50_in=p50, p90_in=p90)


# ---------------------------------------------------------------------------
# exp004: OOF lead-dependent multi-model blend (NBM + phys + HRRR + IFS + GFS)
# ---------------------------------------------------------------------------
def _fit_simplex_weights(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    k = X.shape[1]
    def loss(w: np.ndarray) -> float:
        p = X @ w
        return float(np.mean(np.abs(p - y)))
    w0 = np.ones(k) / k
    res = minimize(
        loss,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.2)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    return res.x if res.success else w0


def run_exp004_multimodel_blend(df: pd.DataFrame) -> pd.DataFrame:
    phys_df = run_exp002_physics_slr_phase(df)
    work = df.copy()
    work["phys_snow_in"] = phys_df["snow_in"].to_numpy(dtype=np.float64)

    pred = np.zeros(len(work), dtype=np.float64)
    is_dev = (work["split"] == "dev").to_numpy()
    wys = work["water_year"].to_numpy(dtype=int)

    bucket_specs = [
        ("d1-2", work["lead_hours"] <= 48, ["nbm_snow_in", "phys_snow_in", "hrrr_snow_in", "ifs_snow_in", "gfs_snow_in"]),
        ("d3-6", (work["lead_hours"] >= 72) & (work["lead_hours"] <= 144), ["nbm_snow_in", "phys_snow_in", "ifs_snow_in", "gfs_snow_in"]),
        ("d7-10", (work["lead_hours"] >= 168) & (work["lead_hours"] <= 240), ["nbm_snow_in", "phys_snow_in", "ifs_snow_in", "gfs_snow_in"]),
        ("d11-15", work["lead_hours"] >= 264, ["nbm_snow_in", "phys_snow_in", "gfs_snow_in"]),
    ]

    for bname, bmask_s, cols in bucket_specs:
        bmask = bmask_s.to_numpy()
        avail = [c for c in cols if c in work.columns]
        # Replace missing model predictions with row-wise NBM value so weights stay clean
        X = work[avail].copy()
        for c in avail:
            X[c] = X[c].fillna(work["nbm_snow_in"]).fillna(0.0)
        Xmat = X.to_numpy(dtype=np.float64)
        y = work["obs_snow_in"].to_numpy(dtype=np.float64)

        for val_wy in sorted(np.unique(wys[is_dev])):
            tr = bmask & is_dev & (wys != val_wy)
            va = bmask & is_dev & (wys == val_wy)
            if not np.any(va):
                continue
            if np.sum(tr) < 50:
                pred[va] = Xmat[va, 0]
                continue
            w = _fit_simplex_weights(Xmat[tr], y[tr])
            pred[va] = np.maximum(0.0, Xmat[va] @ w)
            print(f"  [exp004] {bname} val=WY{val_wy} weights={dict(zip(avail, np.round(w, 3)))}", flush=True)

        # If any non-dev rows exist, use full-dev weights (never evaluated during tuning)
        non_dev = bmask & (~is_dev)
        if np.any(non_dev):
            tr_all = bmask & is_dev
            w_all = _fit_simplex_weights(Xmat[tr_all], y[tr_all])
            pred[non_dev] = np.maximum(0.0, Xmat[non_dev] @ w_all)

    return _package_preds(df, "model_exp004", pred)


# ---------------------------------------------------------------------------
# exp005: Calibrated probabilistic quantiles (P10/P50/P90) across ALL leads
# ---------------------------------------------------------------------------
def _calibrate_quantiles_oof(
    df: pd.DataFrame,
    point_pred: np.ndarray,
    model_name: str,
) -> pd.DataFrame:
    """Attach OOF split-normal / quantile-residual (P10, P50, P90) across d1-15."""
    is_dev = (df["split"] == "dev").to_numpy()
    wys = df["water_year"].to_numpy(dtype=int)
    lh = df["lead_hours"].to_numpy(dtype=np.float64)
    mm_std = np.nan_to_num(df["mm_snow_std"].to_numpy(dtype=np.float64), nan=0.0)
    nbm_sp = np.nan_to_num(df["nbm_spread_in"].to_numpy(dtype=np.float64), nan=0.0)
    y = df["obs_snow_in"].to_numpy(dtype=np.float64)

    # Scale feature capturing heteroscedasticity of snowfall forecast error
    def _build_X(p: np.ndarray, std: np.ndarray, sp: np.ndarray, l: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(p)), np.sqrt(np.maximum(p, 0.0)), p, std, sp, l / 100.0])

    # Fit symmetric-plus-asymmetric spread via residual quantiles binned by (lead_bucket, mag)
    p10 = np.zeros(len(df), dtype=np.float64)
    p50 = np.zeros(len(df), dtype=np.float64)
    p90 = np.zeros(len(df), dtype=np.float64)

    mag_bins = np.where(point_pred < 0.15, 0, np.where(point_pred < 1.0, 1, np.where(point_pred < 3.0, 2, 3)))
    lead_bins = np.where(lh <= 72, 0, np.where(lh <= 144, 1, np.where(lh <= 240, 2, 3)))

    def _apply_fold(tr_mask: np.ndarray, va_mask: np.ndarray) -> None:
        res_tr = y[tr_mask] - point_pred[tr_mask]
        mb_tr, lb_tr = mag_bins[tr_mask], lead_bins[tr_mask]
        mb_va, lb_va = mag_bins[va_mask], lead_bins[va_mask]
        q10_va = np.empty(np.sum(va_mask))
        q50_va = np.empty(np.sum(va_mask))
        q90_va = np.empty(np.sum(va_mask))
        # Global fallback per mag bin
        for idx_i in range(len(q10_va)):
            m_b = mb_va[idx_i]
            l_b = lb_va[idx_i]
            sel = (mb_tr == m_b) & (lb_tr == l_b)
            if np.sum(sel) < 25:
                sel = mb_tr == m_b
            q10_r, q50_r, q90_r = np.quantile(res_tr[sel], [0.10, 0.50, 0.90])
            base_p = point_pred[va_mask][idx_i]
            q10_va[idx_i] = max(0.0, base_p + q10_r)
            q50_va[idx_i] = max(q10_va[idx_i], base_p + q50_r)
            q90_va[idx_i] = max(q50_va[idx_i], base_p + q90_r)
        p10[va_mask] = q10_va
        p50[va_mask] = q50_va
        p90[va_mask] = q90_va

    for val_wy in sorted(np.unique(wys[is_dev])):
        _apply_fold(is_dev & (wys != val_wy), is_dev & (wys == val_wy))
    if np.any(~is_dev):
        _apply_fold(is_dev, ~is_dev)

    return _package_preds(df, model_name, point_pred, p10_in=p10, p50_in=p50, p90_in=p90)


def run_exp005_prob_calibration(df: pd.DataFrame) -> pd.DataFrame:
    blend_df = run_exp004_multimodel_blend(df)
    pt = blend_df["snow_in"].to_numpy(dtype=np.float64)
    return _calibrate_quantiles_oof(df, pt, "model_exp005")


# ---------------------------------------------------------------------------
# exp006: OOF HistGradientBoosting quantile ensemble (NO station_id / lat / lon)
# ---------------------------------------------------------------------------
def _feature_columns(df: pd.DataFrame, *, include_terrain: bool = False) -> list[str]:
    candidates = [
        "nbm_snow_in", "nbm_p10_in", "nbm_p50_in", "nbm_p90_in", "nbm_spread_in",
        "nbm_qpf_in", "nbm_t2m_c", "nbm_slr", "nbm_implied_slr", "nbm_snow_level_ft", "nbm_gust_mph",
        "hrrr_snow_in", "hrrr_qpf_in", "hrrr_weasd_in", "hrrr_t2m_c", "hrrr_tw2m_c", "hrrr_csnow",
        "gfs_snow_in", "gfs_qpf_in", "gfs_dweasd_in", "gfs_csnow", "gfs_t2m_c", "gfs_tw2m_c", "gfs_rh2m",
        "ifs_snow_in", "ifs_qpf_in", "ifs_t2m_c",
        "elevation_ft", "dz_nbm_ft", "dz_gfs_ft", "dz_ifs_ft", "elev_minus_sl_ft",
        "rh2m_best", "t2m_adj_c", "tw2m_c",
        "t700_c", "t850_c", "rh700", "u700", "v700", "w700", "spd700", "dgz_flag", "dt_850_700",
        "mm_snow_mean", "mm_snow_std", "mm_snow_max", "mm_qpf_mean", "mm_qpf_std", "mm_qpf_max",
        "lead_hours", "sin_doy", "cos_doy",
    ]
    if include_terrain:
        candidates.extend([
            "phys_snow_in", "wind_compaction_snow_in", "p_snow_tw", "slr_phys",
            "slope_deg", "aspect_sin", "aspect_cos", "shelter_m", "upslope_700",
        ])
    return [c for c in candidates if c in df.columns]


def run_exp006_ml_quantile_gbdt(df: pd.DataFrame) -> pd.DataFrame:
    feat_cols = _feature_columns(df)
    X = df[feat_cols].to_numpy(dtype=np.float64)
    y = df["obs_snow_in"].to_numpy(dtype=np.float64)
    is_dev = (df["split"] == "dev").to_numpy()
    wys = df["water_year"].to_numpy(dtype=int)

    p10 = np.zeros(len(df), dtype=np.float64)
    p50 = np.zeros(len(df), dtype=np.float64)
    p90 = np.zeros(len(df), dtype=np.float64)
    pt = np.zeros(len(df), dtype=np.float64)

    def _fit_predict(tr: np.ndarray, va: np.ndarray) -> None:
        X_tr, y_tr, X_va = X[tr], y[tr], X[va]
        for q, arr in ((0.10, p10), (0.50, p50), (0.90, p90)):
            m = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=250,
                max_depth=5,
                min_samples_leaf=40,
                learning_rate=0.05,
                l2_regularization=5.0,
                random_state=42,
            )
            m.fit(X_tr, y_tr)
            arr[va] = np.maximum(0.0, m.predict(X_va))
        m_mean = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=250,
            max_depth=5,
            min_samples_leaf=40,
            learning_rate=0.05,
            l2_regularization=5.0,
            random_state=42,
        )
        m_mean.fit(X_tr, y_tr)
        pt[va] = np.maximum(0.0, m_mean.predict(X_va))

    for val_wy in sorted(np.unique(wys[is_dev])):
        _fit_predict(is_dev & (wys != val_wy), is_dev & (wys == val_wy))
    if np.any(~is_dev):
        _fit_predict(is_dev, ~is_dev)

    # Monotonic quantiles; point forecast = mean (better snow-day bias) or P50? Keep mean as snow_in
    p50 = np.maximum(p10, p50)
    p90 = np.maximum(p50, p90)
    return _package_preds(df, "model_exp006", pt, p10_in=p10, p50_in=p50, p90_in=p90)


# ---------------------------------------------------------------------------
# exp007: Two-stage hurdle (P(snow>=0.1")) + conditional quantile GBDT
# ---------------------------------------------------------------------------
def run_exp007_hurdle_quantile_gbdt(df: pd.DataFrame) -> pd.DataFrame:
    feat_cols = _feature_columns(df)
    X = df[feat_cols].to_numpy(dtype=np.float64)
    y = df["obs_snow_in"].to_numpy(dtype=np.float64)
    y_wet = (y >= 0.1).astype(int)
    is_dev = (df["split"] == "dev").to_numpy()
    wys = df["water_year"].to_numpy(dtype=int)

    prob_wet = np.zeros(len(df), dtype=np.float64)
    cond_q = {q: np.zeros(len(df), dtype=np.float64) for q in (0.10, 0.25, 0.50, 0.75, 0.90)}
    cond_mean = np.zeros(len(df), dtype=np.float64)

    def _fit_predict(tr: np.ndarray, va: np.ndarray) -> None:
        X_tr, y_tr, yw_tr, X_va = X[tr], y[tr], y_wet[tr], X[va]
        clf = HistGradientBoostingClassifier(
            max_iter=220,
            max_depth=4,
            min_samples_leaf=40,
            learning_rate=0.05,
            l2_regularization=5.0,
            random_state=42,
        )
        clf.fit(X_tr, yw_tr)
        prob_wet[va] = clf.predict_proba(X_va)[:, 1]

        wet_tr = y_tr >= 0.1
        Xw, yw = X_tr[wet_tr], y_tr[wet_tr]
        for q, arr in cond_q.items():
            reg = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=250,
                max_depth=5,
                min_samples_leaf=25,
                learning_rate=0.05,
                l2_regularization=5.0,
                random_state=42,
            )
            reg.fit(Xw, yw)
            arr[va] = np.maximum(0.1, reg.predict(X_va))
        reg_m = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=250,
            max_depth=5,
            min_samples_leaf=25,
            learning_rate=0.05,
            l2_regularization=5.0,
            random_state=42,
        )
        reg_m.fit(Xw, yw)
        cond_mean[va] = np.maximum(0.0, reg_m.predict(X_va))

    for val_wy in sorted(np.unique(wys[is_dev])):
        _fit_predict(is_dev & (wys != val_wy), is_dev & (wys == val_wy))
    if np.any(~is_dev):
        _fit_predict(is_dev, ~is_dev)

    # Combine zero-inflated hurdle CDF:
    # For target quantile alpha, if (1 - p_wet) >= alpha -> 0.
    # Otherwise map into conditional quantile u = (alpha - (1 - p_wet)) / p_wet.
    qs_grid = np.array([0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99])
    q_mat = np.column_stack(
        [
            np.zeros(len(df)),
            cond_q[0.10],
            np.maximum(cond_q[0.10], cond_q[0.25]),
            np.maximum(cond_q[0.25], cond_q[0.50]),
            np.maximum(cond_q[0.50], cond_q[0.75]),
            np.maximum(cond_q[0.75], cond_q[0.90]),
            np.maximum(cond_q[0.90], cond_q[0.90] * 1.35),
        ]
    )

    def _inv_cdf(alpha: float) -> np.ndarray:
        p0 = 1.0 - prob_wet
        u = np.where(prob_wet > 1e-6, (alpha - p0) / np.maximum(prob_wet, 1e-6), 0.0)
        out = np.zeros(len(df), dtype=np.float64)
        active = alpha > p0
        for i in np.nonzero(active)[0]:
            out[i] = float(np.interp(np.clip(u[i], 0.0, 0.99), qs_grid, q_mat[i]))
        return out

    p10 = _inv_cdf(0.10)
    p50 = _inv_cdf(0.50)
    p90 = _inv_cdf(0.90)
    pt = prob_wet * cond_mean
    return _package_preds(df, "model_exp007", pt, p10_in=p10, p50_in=p50, p90_in=p90)


# ---------------------------------------------------------------------------
# exp008: Hurdle + physics + 30m DEM terrain features + finer quantile grid
# ---------------------------------------------------------------------------
def _fit_hurdle_components(
    df: pd.DataFrame,
    *,
    include_terrain: bool = True,
    q_grid: tuple[float, ...] = (0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95),
) -> tuple[np.ndarray, dict[float, np.ndarray], np.ndarray, np.ndarray]:
    feat_cols = _feature_columns(df, include_terrain=include_terrain)
    X = df[feat_cols].to_numpy(dtype=np.float64)
    y = df["obs_snow_in"].to_numpy(dtype=np.float64)
    y_wet = (y >= 0.1).astype(int)
    is_dev = (df["split"] == "dev").to_numpy()
    wys = df["water_year"].to_numpy(dtype=int)

    prob_wet = np.zeros(len(df), dtype=np.float64)
    cond_q = {q: np.zeros(len(df), dtype=np.float64) for q in q_grid}
    cond_mean = np.zeros(len(df), dtype=np.float64)
    cond_log_mean = np.zeros(len(df), dtype=np.float64)

    def _fit_predict(tr: np.ndarray, va: np.ndarray) -> None:
        X_tr, y_tr, yw_tr, X_va = X[tr], y[tr], y_wet[tr], X[va]
        clf = HistGradientBoostingClassifier(
            max_iter=240,
            max_depth=4,
            min_samples_leaf=40,
            learning_rate=0.04,
            l2_regularization=6.0,
            random_state=42,
        )
        clf.fit(X_tr, yw_tr)
        prob_wet[va] = clf.predict_proba(X_va)[:, 1]

        wet_tr = y_tr >= 0.1
        Xw, yw = X_tr[wet_tr], y_tr[wet_tr]
        for q, arr in cond_q.items():
            reg = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=260,
                max_depth=5,
                min_samples_leaf=25,
                learning_rate=0.04,
                l2_regularization=6.0,
                random_state=42,
            )
            reg.fit(Xw, yw)
            arr[va] = np.maximum(0.1, reg.predict(X_va))
        reg_m = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=260,
            max_depth=5,
            min_samples_leaf=25,
            learning_rate=0.04,
            l2_regularization=6.0,
            random_state=42,
        )
        reg_m.fit(Xw, yw)
        cond_mean[va] = np.maximum(0.0, reg_m.predict(X_va))

        # Log-space conditional mean (reduces extreme storm shrinkage bias when inverted with smearing)
        reg_l = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=240,
            max_depth=5,
            min_samples_leaf=25,
            learning_rate=0.04,
            l2_regularization=6.0,
            random_state=42,
        )
        reg_l.fit(Xw, np.log1p(yw))
        pred_log_tr = reg_l.predict(Xw)
        smear = float(np.mean(np.exp(np.log1p(yw) - pred_log_tr)))
        cond_log_mean[va] = np.maximum(0.0, smear * np.expm1(np.clip(reg_l.predict(X_va), 0.0, 4.0)))

    for val_wy in sorted(np.unique(wys[is_dev])):
        _fit_predict(is_dev & (wys != val_wy), is_dev & (wys == val_wy))
    if np.any(~is_dev):
        _fit_predict(is_dev, ~is_dev)
    return prob_wet, cond_q, cond_mean, cond_log_mean


def _hurdle_inv_cdf(
    prob_wet: np.ndarray,
    cond_q: dict[float, np.ndarray],
    alpha: float,
) -> np.ndarray:
    qs_sorted = sorted(cond_q.keys())
    qs_grid = np.array([0.0, *qs_sorted, 0.995])
    cols = [np.zeros(len(prob_wet))]
    prev = cols[0]
    for q in qs_sorted:
        cur = np.maximum(prev, cond_q[q])
        cols.append(cur)
        prev = cur
    cols.append(np.maximum(prev, prev * 1.25))
    q_mat = np.column_stack(cols)

    p0 = 1.0 - prob_wet
    u = np.where(prob_wet > 1e-6, (alpha - p0) / np.maximum(prob_wet, 1e-6), 0.0)
    out = np.zeros(len(prob_wet), dtype=np.float64)
    active = alpha > p0
    for i in np.nonzero(active)[0]:
        out[i] = float(np.interp(np.clip(u[i], 0.0, 0.995), qs_grid, q_mat[i]))
    return out


def run_exp008_hurdle_physics_terrain(df: pd.DataFrame) -> pd.DataFrame:
    prob_wet, cond_q, cond_mean, _ = _fit_hurdle_components(df, include_terrain=True)
    p10 = _hurdle_inv_cdf(prob_wet, cond_q, 0.10)
    p50 = _hurdle_inv_cdf(prob_wet, cond_q, 0.50)
    p90 = _hurdle_inv_cdf(prob_wet, cond_q, 0.90)
    pt = prob_wet * cond_mean
    return _package_preds(df, "model_exp008", pt, p10_in=p10, p50_in=p50, p90_in=p90)


# ---------------------------------------------------------------------------
# exp009: OOF spread calibration (target 80% coverage = 75-85% in both regions)
# ---------------------------------------------------------------------------
def _apply_oof_interval_calibration(
    df: pd.DataFrame,
    p10_raw: np.ndarray,
    p50_raw: np.ndarray,
    p90_raw: np.ndarray,
    *,
    target_cov: float = 0.80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale asymmetric half-widths (p50-p10, p90-p50) via OOF multiplicative factor per lead bucket.

    Zero-inflated hurdle forecasts often achieve >88% coverage because exact zeros
    fall inside [0, p90]. Tightening the upper tail (when p10==0) brings empirical
    coverage back into [0.75, 0.85] while preserving or sharpening CRPS.
    """
    y = df["obs_snow_in"].to_numpy(dtype=np.float64)
    lh = df["lead_hours"].to_numpy(dtype=np.float64)
    is_dev = (df["split"] == "dev").to_numpy()
    wys = df["water_year"].to_numpy(dtype=int)
    lead_bins = np.where(lh <= 72, 0, np.where(lh <= 144, 1, np.where(lh <= 240, 2, 3)))

    p10_out = p10_raw.copy()
    p50_out = p50_raw.copy()
    p90_out = p90_raw.copy()

    def _fit_scale(tr: np.ndarray) -> float:
        best_s = 1.0
        best_err = 1e9
        for s in np.linspace(0.35, 1.35, 101):
            lo = np.maximum(0.0, p50_raw[tr] - s * (p50_raw[tr] - p10_raw[tr]))
            hi = np.maximum(lo, p50_raw[tr] + s * (p90_raw[tr] - p50_raw[tr]))
            cov = float(np.mean((y[tr] >= lo) & (y[tr] <= hi)))
            err = abs(cov - target_cov)
            if err < best_err:
                best_err = err
                best_s = float(s)
        return best_s

    def _apply_fold(tr_base: np.ndarray, va_base: np.ndarray) -> None:
        for lb in (0, 1, 2, 3):
            tr = tr_base & (lead_bins == lb)
            va = va_base & (lead_bins == lb)
            if not np.any(va):
                continue
            s = _fit_scale(tr if np.sum(tr) >= 100 else tr_base)
            lo = np.maximum(0.0, p50_raw[va] - s * (p50_raw[va] - p10_raw[va]))
            hi = np.maximum(lo, p50_raw[va] + s * (p90_raw[va] - p50_raw[va]))
            p10_out[va] = lo
            p90_out[va] = hi

    for val_wy in sorted(np.unique(wys[is_dev])):
        _apply_fold(is_dev & (wys != val_wy), is_dev & (wys == val_wy))
    if np.any(~is_dev):
        _apply_fold(is_dev, ~is_dev)
    return p10_out, p50_out, p90_out


def run_exp009_calibrated_spread(df: pd.DataFrame) -> pd.DataFrame:
    prob_wet, cond_q, cond_mean, _ = _fit_hurdle_components(df, include_terrain=True)
    # Note: raw hurdle at alpha=(0.10, 0.50, 0.90) is over-wide (~91%) on zero-inflated data;
    # compute raw (0.10, 0.50, 0.90) then OOF-calibrate the spread factor per lead bucket.
    p10_r = _hurdle_inv_cdf(prob_wet, cond_q, 0.10)
    p50_r = _hurdle_inv_cdf(prob_wet, cond_q, 0.50)
    p90_r = _hurdle_inv_cdf(prob_wet, cond_q, 0.90)
    p10, p50, p90 = _apply_oof_interval_calibration(df, p10_r, p50_r, p90_r, target_cov=0.80)
    pt = prob_wet * cond_mean
    return _package_preds(df, "model_exp009", pt, p10_in=p10, p50_in=p50, p90_in=p90)


# ---------------------------------------------------------------------------
# exp010: Snow-day tail blend (P85/mean/HRRR) + exp005 quantile ensemble blend
# ---------------------------------------------------------------------------
def run_exp010_snowday_tail_and_blend(df: pd.DataFrame) -> pd.DataFrame:
    # Blend hurdle GBDT quantiles with exp005 empirical-residual quantiles for variance reduction.
    prob_wet, cond_q, cond_mean, cond_log_mean = _fit_hurdle_components(df, include_terrain=True)
    p10_h = _hurdle_inv_cdf(prob_wet, cond_q, 0.10)
    p50_h = _hurdle_inv_cdf(prob_wet, cond_q, 0.50)
    p90_h = _hurdle_inv_cdf(prob_wet, cond_q, 0.90)

    e5 = run_exp005_prob_calibration(df)
    p10_5 = e5["snow_p10_in"].to_numpy(dtype=np.float64)
    p50_5 = e5["snow_p50_in"].to_numpy(dtype=np.float64)
    p90_5 = e5["snow_p90_in"].to_numpy(dtype=np.float64)

    # 75% hurdle GBDT + 25% physics/multi-model residual ensemble
    p10_b = 0.75 * p10_h + 0.25 * p10_5
    p50_b = 0.75 * p50_h + 0.25 * p50_5
    p90_b = 0.75 * p90_h + 0.25 * p90_5
    p10, p50, p90 = _apply_oof_interval_calibration(df, p10_b, p50_b, p90_b, target_cov=0.80)

    # Point forecast: conditional expectation (reduces regression-to-mean bias on heavy snow days)
    # blended with log-mean smearing and HRRR tail signal on d1-2, keeping overall bias near 0.
    pt_hurdle = prob_wet * (0.5 * cond_mean + 0.5 * cond_log_mean)
    pt_e5 = e5["snow_in"].to_numpy(dtype=np.float64)
    pt = 0.70 * pt_hurdle + 0.30 * pt_e5
    return _package_preds(df, "model_exp010", pt, p10_in=p10, p50_in=p50, p90_in=p90)


EXPERIMENTS: dict[str, tuple[str, str, Callable[[pd.DataFrame], pd.DataFrame]]] = {
    "exp001_grid_elev_scale": (
        "model_exp001",
        "Replace resort mid_ft reference with NBM grid-cell elevation dz + wet-bulb phase adjustment",
        run_exp001_grid_elev_scale,
    ),
    "exp002_physics_slr_phase": (
        "model_exp002",
        "Blend NBM with physics QPF * p_snow(Tw) * SLR(T/T700/DGZ) to fix VT 5.7:1 vs 9.2:1 collapse",
        run_exp002_physics_slr_phase,
    ),
    "exp003_wind_compaction": (
        "model_exp003",
        "Add wind-shattering SLR reduction (gust>18mph) + 24h warm self-weight settling",
        run_exp003_wind_compaction,
    ),
    "exp004_multimodel_blend": (
        "model_exp004",
        "OOF lead-dependent simplex blend of NBM + physics + HRRR + IFS + GFS",
        run_exp004_multimodel_blend,
    ),
    "exp005_prob_calibration": (
        "model_exp005",
        "OOF empirical residual quantile calibration (P10/P50/P90) across all leads d1-15",
        run_exp005_prob_calibration,
    ),
    "exp006_ml_quantile_gbdt": (
        "model_exp006",
        "OOF HistGradientBoosting quantile+mean GBDT on issue-time features (no station_id/lat/lon)",
        run_exp006_ml_quantile_gbdt,
    ),
    "exp007_hurdle_quantile_gbdt": (
        "model_exp007",
        "Two-stage hurdle P(snow>=0.1\") + conditional quantile GBDT (kills dry false alarms)",
        run_exp007_hurdle_quantile_gbdt,
    ),
    "exp008_hurdle_physics_terrain": (
        "model_exp008",
        "Hurdle GBDT + physics snowfall + 30m DEM terrain (slope/aspect/shelter/upslope_700) + finer quantiles",
        run_exp008_hurdle_physics_terrain,
    ),
    "exp009_calibrated_spread": (
        "model_exp009",
        "OOF per-lead-bucket spread calibration on exp008 to hit 75-85% empirical 80% coverage",
        run_exp009_calibrated_spread,
    ),
    "exp010_snowday_tail_and_blend": (
        "model_exp010",
        "Blend calibrated hurdle GBDT (75%) + exp005 residual ensemble (25%) + log-smearing point forecast",
        run_exp010_snowday_tail_and_blend,
    ),
}


def run_and_print(exp_id: str, *, include_test: bool = False) -> pd.DataFrame:
    model_name, hypothesis, fn = EXPERIMENTS[exp_id]
    print(f"\n=== Running {exp_id} ({model_name}) ===", flush=True)
    print(f"Hypothesis: {hypothesis}", flush=True)

    df = build_pilot_dataset()
    pred_df = fn(df)

    stations_df, _ = load_truth()
    frames = load_baseline_forecasts()
    frames["prod_current"] = replay_prod_current(frames["nbm"], stations_df)
    frames[model_name] = pred_df

    scores_df, diag = score_models(frames, experiment_id=exp_id, include_test=include_test)
    upsert_scores_csv(scores_df)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_JSON.write_text(json.dumps(diag, separators=(",", ":")), encoding="utf-8")
    generate_html_report(
        stage=f"Stage 2: Pilot Hillclimb ({exp_id})",
        next_action="Continue dev hillclimb across remaining physics/ML experiments",
        candidate_model=model_name,
    )

    sub = scores_df[(scores_df["split"] == "dev") & (scores_df["model"] == model_name)]
    cols = [
        "region", "lead_bucket", "n_pairs", "n_snow_days",
        "crps_in", "crps_skill_vs_nbm", "crps_skill_ci_lo", "crps_skill_ci_hi",
        "mae_in", "bias_in", "snow_day_bias_in", "bss_6in", "bss_12in", "coverage_80",
    ]
    print(sub[cols].to_string(index=False), flush=True)
    return scores_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 2 snowfall experiments (dev only)")
    parser.add_argument("--exp", default="all", help="Experiment ID or 'all'")
    args = parser.parse_args()
    keys = list(EXPERIMENTS.keys()) if args.exp == "all" else [args.exp]
    for k in keys:
        if k not in EXPERIMENTS:
            raise SystemExit(f"Unknown experiment: {k}. Options: {list(EXPERIMENTS)}")
        run_and_print(k, include_test=False)


if __name__ == "__main__":
    main()
