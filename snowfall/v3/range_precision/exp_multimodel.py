"""Track 3: Multi-model (HRRR + GFS + GEFS) & ensemble-spread-conditioned range precision.

Evaluates strictly on dev (WY2024-WY2026, non-sealed stations per splits_v3.json)
using leave-one-winter-out OOF CV across 1, 3, 7, and 11-day cumulative windows.
NEVER touches or evaluates WY2023 / sealed_test.

Models compared on identical dev OOF pairs for BOTH 80% (P10-P90) and 50% (P25-P75):
  1. ranges_eb_oof         : OOF refit of live ranges.py (s3_eb_rel_k60) for P10/P25/P50/P75/P90
  2. v3_h4_hurdle          : Existing v3 h4_nbm_hrrr_gfs_gefs hurdle-GBDT architecture
  3. cqr_nbm_only          : Ablation control (NBM+terrain+freezing features only, scaled CQR)
  4. cqr_multimodel_hgb    : Multi-model HistGBT quantiles + inner-OOF scaled CQR
  5. hurdle_cqr_multimodel : Hurdle multi-model (raw+res) HistGBT + inner-OOF scaled CQR
  6. hetero_hurdle_lognorm : Hurdle + heteroscedastic LogNormal (scale driven by GEFS spread + model disagreement)
  7. hetero_emos_gefs      : Parametric censored-normal EMOS with GEFS spread + model disagreement + freezing margin

Outputs:
  snowfall/v3/range_precision/results_multimodel.csv
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from snowfall.backtest.experiments import _hurdle_inv_cdf
from snowfall.backtest.score import _compute_crps_array
from snowfall.verify.metrics import fair_crps
from snowfall.v3.features_v3 import (
    FEATS_GEFS,
    FEATS_GFS,
    FEATS_HRRR,
    FEATS_NBM_TERRAIN,
    build_stage4_daily,
    build_stage4_windows,
)
from snowfall.v3.honest_range import CLIMATE_GROUPS, _BASE_MAG_EDGES, _mag_bins
from snowfall.v3.metrics_v3 import WINDOWS_DAYS

OUT_DIR = Path(__file__).resolve().parent
RESULTS_CSV = OUT_DIR / "results_multimodel.csv"

Q_LEVELS_5: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)
Q_COLS_5: tuple[str, ...] = (
    "snow_p10_in",
    "snow_p25_in",
    "snow_p50_in",
    "snow_p75_in",
    "snow_p90_in",
)
_Q_GRID_HURDLE: tuple[float, ...] = (0.05, 0.15, 0.25, 0.50, 0.75, 0.85, 0.95)

_GRP_NAMES = sorted(set(CLIMATE_GROUPS.values()))
_GRP_ID = {g: float(i) for i, g in enumerate(_GRP_NAMES)}
_REG_NAMES = sorted(CLIMATE_GROUPS.keys())
_REG_ID = {r: float(i) for i, r in enumerate(_REG_NAMES)}

_QUANTILE_EVAL_GRID = np.linspace(0.05, 0.95, 19)
_Z_5 = np.array([-1.28155, -0.67449, 0.0, 0.67449, 1.28155], dtype=np.float64)
_Z_19 = norm.ppf(_QUANTILE_EVAL_GRID)


# ---------------------------------------------------------------------------
# Feature enrichment (strictly issue-time, zero target leakage)
# ---------------------------------------------------------------------------

FEATS_NBM_EXTRA = [
    "nbm_f48_spread_in",
    "elev_minus_sl_min",
    "freezing_frac",
    "cold_frac",
    "borderline_frac",
    "log_nbm_total",
]

FEATS_MM_SPREAD_EXTRA = [
    "abs_nbm_gfs_diff",
    "abs_nbm_hrrr_f48_diff",
    "nbm_hrrr_f48_diff",
    "abs_nbm_gefs_diff",
    "rel_nbm_gfs_diff",
    "rel_nbm_gefs_diff",
    "gefs_cv_qpf",
    "gefs_spr_t2m_max",
    "mm_cv",
    "mm_mean_snow",
    "mm_max_minus_min",
]


def build_dev_windows_enriched() -> dict[int, pd.DataFrame]:
    """Build dev-only (WY2024-WY2026) enriched 1, 3, 7, 11-day cumulative datasets."""
    daily = build_stage4_daily()
    # Precompute daily helpers strictly from issue-time fields
    daily = daily.copy()
    daily["_nbm_f48_snow"] = np.where(
        daily["lead_hours"] <= 48,
        np.maximum(0.0, np.nan_to_num(daily["nbm_snow_in"], nan=0.0)),
        0.0,
    )
    daily["_nbm_f48_sp"] = np.where(
        (daily["lead_hours"] <= 48)
        & daily["nbm_p90_in"].notna()
        & daily["nbm_p10_in"].notna(),
        np.maximum(0.0, daily["nbm_p90_in"] - daily["nbm_p10_in"]),
        0.0,
    )
    t2 = daily["t2m_adj_c"].to_numpy(dtype=np.float64)
    daily["_is_freezing"] = np.where(np.isfinite(t2), (t2 <= 0.0).astype(np.float64), np.nan)
    daily["_is_cold"] = np.where(np.isfinite(t2), (t2 <= -2.0).astype(np.float64), np.nan)
    daily["_is_borderline"] = np.where(
        np.isfinite(t2), ((t2 > -2.0) & (t2 <= 2.5)).astype(np.float64), np.nan
    )

    wdfs_dev: dict[int, pd.DataFrame] = {}
    key = ["station_id", "init_time_utc"]
    for w in WINDOWS_DAYS:
        wd = build_stage4_windows(daily, w)
        # Strict dev filter: WY2024-WY2026 non-sealed stations ONLY
        dev = wd[wd["split"] == "dev"].reset_index(drop=True)
        wys = sorted(dev["water_year"].unique().tolist())
        assert wys == [2024, 2025, 2026], f"Unexpected dev water years: {wys}"
        assert (dev["split"] == "dev").all(), "Non-dev row leaked into dev set!"

        # Aggregate extra issue-time features for this window
        sub = daily[daily["lead_hours"] <= 24 * int(w)]
        ex = sub.groupby(key, sort=False).agg(
            nbm_f48_total_in=("_nbm_f48_snow", "sum"),
            nbm_f48_spread_in=("_nbm_f48_sp", "sum"),
            elev_minus_sl_min=("elev_minus_sl_ft", "min"),
            freezing_frac=("_is_freezing", "mean"),
            cold_frac=("_is_cold", "mean"),
            borderline_frac=("_is_borderline", "mean"),
            gefs_spr_t2m_max=("gefs_spr_t2m_c", "max"),
        ).reset_index()
        dev = dev.merge(ex, on=key, how="left")

        scale = 0.5 * math.sqrt(w)
        nbm = np.maximum(0.0, np.nan_to_num(dev["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
        gfs = np.maximum(0.0, np.nan_to_num(dev["gfs_total_in"].to_numpy(dtype=np.float64), nan=nbm))
        gefs = np.maximum(
            0.0, np.nan_to_num(dev["gefs_avg_snow10_total_in"].to_numpy(dtype=np.float64), nan=nbm)
        )
        hrrr = np.maximum(0.0, np.nan_to_num(dev["hrrr_total_in"].to_numpy(dtype=np.float64), nan=0.0))
        nbm48 = np.maximum(0.0, np.nan_to_num(dev["nbm_f48_total_in"].to_numpy(dtype=np.float64), nan=0.0))
        gefs_qpf = np.maximum(
            0.0, np.nan_to_num(dev["gefs_avg_qpf_total_in"].to_numpy(dtype=np.float64), nan=0.0)
        )
        gefs_qpf_spr = np.maximum(
            0.0, np.nan_to_num(dev["gefs_spr_qpf_total_in"].to_numpy(dtype=np.float64), nan=0.0)
        )

        denom = np.maximum(scale, nbm)
        dev["log_nbm_total"] = np.log1p(nbm)
        dev["abs_nbm_gfs_diff"] = np.abs(nbm - gfs)
        dev["nbm_hrrr_f48_diff"] = nbm48 - hrrr
        dev["abs_nbm_hrrr_f48_diff"] = np.abs(nbm48 - hrrr)
        dev["abs_nbm_gefs_diff"] = np.abs(nbm - gefs)
        dev["rel_nbm_gfs_diff"] = dev["abs_nbm_gfs_diff"] / denom
        dev["rel_nbm_gefs_diff"] = dev["abs_nbm_gefs_diff"] / denom
        dev["gefs_cv_qpf"] = gefs_qpf_spr / np.maximum(0.05 * math.sqrt(w), gefs_qpf)
        dev["mm_cv"] = np.nan_to_num(dev["mm_total_std"].to_numpy(dtype=np.float64), nan=0.0) / denom
        mat = np.column_stack([nbm, gfs, gefs])
        dev["mm_mean_snow"] = np.mean(mat, axis=1)
        dev["mm_max_minus_min"] = np.max(mat, axis=1) - np.min(mat, axis=1)
        dev["climate_group_id"] = dev["climate_group"].map(_GRP_ID).fillna(0.0)
        dev["region_id"] = dev["region"].map(_REG_ID).fillna(0.0)

        wdfs_dev[w] = dev.reset_index(drop=True)
    return wdfs_dev


# ---------------------------------------------------------------------------
# Strict 5-quantile + 4-window monotonicity enforcement & verification
# ---------------------------------------------------------------------------

def enforce_monotonicity_5q(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce 1d <= 3d <= 7d <= 11d AND 0 <= P10 <= P25 <= P50 <= P75 <= P90."""
    out = df.copy()
    out["_orig_pos"] = np.arange(len(out), dtype=np.int64)
    out = out.sort_values(
        ["station_id", "init_time_utc", "window_days"], kind="mergesort"
    ).reset_index(drop=True)

    keys_st = out["station_id"].to_numpy()
    keys_it = out["init_time_utc"].to_numpy()
    n = len(out)
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = (keys_st[1:] != keys_st[:-1]) | (keys_it[1:] != keys_it[:-1])
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], n)

    arrs = [out[c].to_numpy(dtype=np.float64, copy=True) for c in Q_COLS_5]
    # First clamp non-negative and sort quantiles row-wise
    mat = np.maximum(0.0, np.nan_to_num(np.column_stack(arrs), nan=0.0))
    for j in range(1, 5):
        mat[:, j] = np.maximum(mat[:, j - 1], mat[:, j])

    # Then enforce cumulative non-decreasing across windows per (station_id, init_time_utc)
    for s, e in zip(starts, ends):
        blk = np.maximum.accumulate(mat[s:e], axis=0)
        for j in range(1, 5):
            blk[:, j] = np.maximum(blk[:, j - 1], blk[:, j])
        mat[s:e] = blk

    for j, c in enumerate(Q_COLS_5):
        out[c] = mat[:, j]
    # Recompute expected snow_in monotonically from the 5 quantiles
    out["snow_in"] = (
        0.15 * mat[:, 0]
        + 0.20 * mat[:, 1]
        + 0.30 * mat[:, 2]
        + 0.20 * mat[:, 3]
        + 0.15 * mat[:, 4]
    )
    out = (
        out.sort_values("_orig_pos", kind="mergesort")
        .drop(columns=["_orig_pos"])
        .reset_index(drop=True)
    )
    return out


def assert_monotonic_5q(df: pd.DataFrame, tol: float = 1e-9) -> None:
    """Assert zero violations of 0 <= P10 <= P25 <= P50 <= P75 <= P90 and 1d <= 3d <= 7d <= 11d."""
    s = df.sort_values(
        ["station_id", "init_time_utc", "window_days"], kind="mergesort"
    ).reset_index(drop=True)
    mat = np.column_stack([s[c].to_numpy(dtype=np.float64) for c in Q_COLS_5])
    assert np.all(np.isfinite(mat)), "Non-finite quantiles found!"
    assert int(np.sum(mat[:, 0] < -tol)) == 0, "Negative P10 found!"
    for j in range(1, 5):
        viols = int(np.sum(mat[:, j] < mat[:, j - 1] - tol))
        assert viols == 0, f"Quantile crossing between {Q_COLS_5[j-1]} and {Q_COLS_5[j]}: {viols}"

    keys_st = s["station_id"].to_numpy()
    keys_it = s["init_time_utc"].to_numpy()
    same = (keys_st[1:] == keys_st[:-1]) & (keys_it[1:] == keys_it[:-1])
    diffs = mat[1:] - mat[:-1]
    w_viols = int(np.sum(same[:, None] & (diffs < -tol)))
    assert w_viols == 0, f"Window monotonicity violations: {w_viols}"


# ---------------------------------------------------------------------------
# Model 1: OOF Empirical-Bayes relative-error table (live ranges.py OOF baseline)
# ---------------------------------------------------------------------------

def _rel_bin_stats_5q(err: np.ndarray, nbm: np.ndarray, y: np.ndarray, w: int) -> dict[str, float]:
    denom = np.maximum(0.5 * math.sqrt(max(1, w)), nbm)
    rel = err / denom
    qs = np.quantile(rel, list(Q_LEVELS_5))
    return {
        "rq10": float(qs[0]),
        "rq25": float(qs[1]),
        "rq50": float(qs[2]),
        "rq75": float(qs[3]),
        "rq90": float(qs[4]),
        "zfrac": float(np.mean(y <= 0.0)),
        "n": int(len(err)),
    }


def fit_eb_rel_5q(train_df: pd.DataFrame, *, window_days: int, shrink_k: float = 60.0) -> dict[str, Any]:
    """Exact Stage 3 eb_rel_k60 table extended to 5 quantiles (P10, P25, P50, P75, P90)."""
    y = train_df["obs_total_in"].to_numpy(dtype=np.float64)
    n = np.maximum(0.0, train_df["nbm_total_in"].to_numpy(dtype=np.float64))
    err = y - n
    mb = _mag_bins(n, window_days)
    reg = train_df["region"].astype(str).to_numpy()
    grp = train_df["climate_group"].astype(str).to_numpy()
    n_bins = len(_BASE_MAG_EDGES) - 1
    stat_keys = ("rq10", "rq25", "rq50", "rq75", "rq90", "zfrac")

    overall = _rel_bin_stats_5q(err, n, y, window_days)
    global_rel: dict[int, dict[str, float]] = {}
    for b in range(n_bins):
        sel = mb == b
        global_rel[b] = _rel_bin_stats_5q(err[sel], n[sel], y[sel], window_days) if np.sum(sel) >= 15 else dict(overall)

    group_rel: dict[str, dict[int, dict[str, float]]] = {}
    for g in sorted(np.unique(grp)):
        gr: dict[int, dict[str, float]] = {}
        for b in range(n_bins):
            sel = (grp == g) & (mb == b)
            cnt = int(np.sum(sel))
            prior = global_rel[b]
            if cnt >= 10:
                sr = _rel_bin_stats_5q(err[sel], n[sel], y[sel], window_days)
                wg = cnt / (cnt + 30.0)
                gr[b] = {k: wg * sr[k] + (1.0 - wg) * prior[k] for k in stat_keys}
                gr[b]["n"] = cnt
            else:
                gr[b] = dict(prior)
                gr[b]["n"] = cnt
        group_rel[g] = gr

    reg_rel: dict[str, dict[int, dict[str, float]]] = {}
    for r in sorted(np.unique(reg)):
        gname = CLIMATE_GROUPS[r]
        rr: dict[int, dict[str, float]] = {}
        for b in range(n_bins):
            sel = (reg == r) & (mb == b)
            cnt = int(np.sum(sel))
            prior = group_rel.get(gname, global_rel)[b]
            if cnt >= 5:
                sr = _rel_bin_stats_5q(err[sel], n[sel], y[sel], window_days)
                wr = cnt / (cnt + float(shrink_k))
                rr[b] = {k: wr * sr[k] + (1.0 - wr) * prior[k] for k in stat_keys}
                rr[b]["n"] = cnt
            else:
                rr[b] = dict(prior)
                rr[b]["n"] = cnt
        reg_rel[r] = rr

    return {
        "window_days": int(window_days),
        "global_rel": global_rel,
        "group_rel": group_rel,
        "reg_rel": reg_rel,
    }


def apply_eb_rel_5q(table: dict[str, Any], eval_df: pd.DataFrame) -> pd.DataFrame:
    w = int(table["window_days"])
    n = np.maximum(0.0, eval_df["nbm_total_in"].to_numpy(dtype=np.float64))
    mb = _mag_bins(n, w)
    regs = eval_df["region"].astype(str).to_numpy()
    grps = eval_df["climate_group"].astype(str).to_numpy()
    denom = np.maximum(0.5 * math.sqrt(max(1, w)), n)

    out_q = np.empty((len(eval_df), 5), dtype=np.float64)
    for i in range(len(eval_df)):
        b = int(mb[i])
        sr = table["reg_rel"].get(regs[i], table["group_rel"].get(grps[i], table["global_rel"]))[b]
        zf = sr["zfrac"]
        q10 = 0.0 if zf >= 0.10 else max(0.0, n[i] + sr["rq10"] * denom[i])
        q25 = 0.0 if zf >= 0.25 else max(q10, n[i] + sr["rq25"] * denom[i])
        q50 = max(q25, n[i] + sr["rq50"] * denom[i])
        q75 = max(q50, n[i] + sr["rq75"] * denom[i])
        q90 = max(q75, n[i] + sr["rq90"] * denom[i])
        out_q[i] = (q10, q25, q50, q75, q90)

    return _make_pred_df(eval_df, w, out_q)


# ---------------------------------------------------------------------------
# Model 2: Existing v3 h4_nbm_hrrr_gfs_gefs hurdle-GBDT (unpacked to 5 quantiles)
# ---------------------------------------------------------------------------

def _fit_hurdle_gbdt_5q(
    train_df: pd.DataFrame,
    feat_cols: list[str],
    *,
    window_days: int,
    w_res: float = 0.60,
) -> dict[str, Any]:
    cols = [c for c in feat_cols if c in train_df.columns]
    X = train_df[cols].to_numpy(dtype=np.float64)
    y = train_df["obs_total_in"].to_numpy(dtype=np.float64)
    anc = np.maximum(0.0, np.nan_to_num(train_df["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
    wet_thr = 0.1 if window_days == 1 else 0.25

    clf = HistGradientBoostingClassifier(
        max_iter=200, max_depth=4, min_samples_leaf=40, learning_rate=0.05,
        l2_regularization=8.0, random_state=42,
    )
    clf.fit(X, (y >= wet_thr).astype(int))

    wet = y >= wet_thr
    Xw, yw, rw = X[wet], y[wet], y[wet] - anc[wet]
    raw_q, res_q = {}, {}
    for q in _Q_GRID_HURDLE:
        mr = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=180, max_depth=4,
            min_samples_leaf=30, learning_rate=0.05, l2_regularization=8.0, random_state=42,
        )
        mr.fit(Xw, yw)
        raw_q[q] = mr
        ms = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=180, max_depth=4,
            min_samples_leaf=30, learning_rate=0.05, l2_regularization=8.0, random_state=42,
        )
        ms.fit(Xw, rw)
        res_q[q] = ms

    return {
        "window_days": int(window_days),
        "feat_cols": cols,
        "wet_thr": wet_thr,
        "w_res": float(w_res),
        "clf": clf,
        "raw_q": raw_q,
        "res_q": res_q,
    }


def _predict_hurdle_gbdt_5q_raw(bundle: dict[str, Any], eval_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    cols = bundle["feat_cols"]
    X = eval_df[cols].to_numpy(dtype=np.float64)
    anc = np.maximum(0.0, np.nan_to_num(eval_df["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
    wet_thr = float(bundle["wet_thr"])
    w_res = float(bundle["w_res"])

    pw = bundle["clf"].predict_proba(X)[:, 1]
    raw_q = {q: np.maximum(wet_thr, m.predict(X)) for q, m in bundle["raw_q"].items()}
    res_q = {q: np.maximum(wet_thr, anc + m.predict(X)) for q, m in bundle["res_q"].items()}

    out_q = np.empty((len(eval_df), 5), dtype=np.float64)
    for j, tau in enumerate(Q_LEVELS_5):
        rq = np.where(pw < (1.0 - tau), 0.0, _hurdle_inv_cdf(pw, raw_q, tau))
        sq = np.where(pw < (1.0 - tau), 0.0, _hurdle_inv_cdf(pw, res_q, tau))
        out_q[:, j] = np.where(pw < (1.0 - tau), 0.0, w_res * sq + (1.0 - w_res) * rq)

    for j in range(1, 5):
        out_q[:, j] = np.maximum(out_q[:, j - 1], out_q[:, j])
    return out_q, pw


# ---------------------------------------------------------------------------
# Scaled Conformalized Quantile Regression (inner-OOF, zero leakage)
# ---------------------------------------------------------------------------

def _fit_direct_q_hgb(
    train_df: pd.DataFrame,
    feat_cols: list[str],
    *,
    window_days: int,
) -> dict[str, Any]:
    """Fit direct residual quantile HistGBT (predicts y - nbm so P25/P50/P75 never collapse to 0)."""
    cols = [c for c in feat_cols if c in train_df.columns]
    X = train_df[cols].to_numpy(dtype=np.float64)
    y = train_df["obs_total_in"].to_numpy(dtype=np.float64)
    anc = np.maximum(0.0, np.nan_to_num(train_df["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
    r = y - anc
    models = {}
    for q in Q_LEVELS_5:
        m = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=200, max_depth=4,
            min_samples_leaf=35, learning_rate=0.045, l2_regularization=10.0, random_state=42,
        )
        m.fit(X, r)
        models[q] = m
    return {"window_days": int(window_days), "feat_cols": cols, "models": models}


def _predict_direct_q_hgb_raw(bundle: dict[str, Any], eval_df: pd.DataFrame) -> np.ndarray:
    X = eval_df[bundle["feat_cols"]].to_numpy(dtype=np.float64)
    anc = np.maximum(0.0, np.nan_to_num(eval_df["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
    mat = np.column_stack([np.maximum(0.0, anc + bundle["models"][q].predict(X)) for q in Q_LEVELS_5])
    # Keep truly dry NBM=0 forecasts tight at lower quantiles
    for j in range(1, 5):
        mat[:, j] = np.maximum(mat[:, j - 1], mat[:, j])
    return mat


def _fit_scaled_cqr_params(
    y_cal: np.ndarray,
    q_cal: np.ndarray,
    nbm_cal: np.ndarray,
    window_days: int,
) -> dict[str, float]:
    """Fit locally-scaled CQR factors for 80% (P10-P90) and 50% (P25-P75) on inner-OOF cal set.

    Calibrates on snow-threat rows (nbm >= 0.5 * sqrt(w), strictly issue-time!) so that
    snow-day coverage hits honest 80% / 50% without zero-inflation pulling factors too low,
    while scaling by local predicted spread s_i = max(q_hi - q_lo, eps) keeps high-agreement
    cold storms sharp and uncertain/warm storms appropriately wide.
    """
    eps80 = 0.25 * math.sqrt(window_days)
    eps50 = 0.15 * math.sqrt(window_days)
    snow_threat = nbm_cal >= (0.5 * math.sqrt(window_days))
    if np.sum(snow_threat) < 100:
        snow_threat = (q_cal[:, 4] > 0.1) | (nbm_cal > 0.1)

    def _cal_factor(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, alpha: float, eps: float) -> float:
        s = np.maximum(hi - lo, eps)
        score = np.maximum(lo - y, y - hi) / s
        n = len(score)
        level = min(1.0, math.ceil((1.0 - alpha) * (n + 1)) / n)
        c = float(np.quantile(score, level))
        return float(np.clip(c, -0.30, 0.80))

    c80 = _cal_factor(q_cal[snow_threat, 0], q_cal[snow_threat, 4], y_cal[snow_threat], alpha=0.20, eps=eps80)
    c50 = _cal_factor(q_cal[snow_threat, 1], q_cal[snow_threat, 3], y_cal[snow_threat], alpha=0.50, eps=eps50)
    return {"c80": c80, "c50": c50, "eps80": eps80, "eps50": eps50}


def _apply_scaled_cqr(
    q_raw: np.ndarray,
    nbm: np.ndarray,
    cqr: dict[str, float],
) -> np.ndarray:
    """Apply scaled CQR to raw (P10, P25, P50, P75, P90) predictions, preserving ordering & dry zeros."""
    out = q_raw.copy()
    active = (q_raw[:, 4] > 0.1) | (nbm > 0.1)
    s80 = np.maximum(q_raw[:, 4] - q_raw[:, 0], cqr["eps80"])
    s50 = np.maximum(q_raw[:, 3] - q_raw[:, 1], cqr["eps50"])

    # Only adjust active/snow-threat rows; keep dry zeros clean
    p10 = np.where(active, np.maximum(0.0, q_raw[:, 0] - cqr["c80"] * s80), q_raw[:, 0])
    p90 = np.where(active, np.maximum(0.0, q_raw[:, 4] + cqr["c80"] * s80), q_raw[:, 4])
    p25 = np.where(active, np.maximum(0.0, q_raw[:, 1] - cqr["c50"] * s50), q_raw[:, 1])
    p75 = np.where(active, np.maximum(0.0, q_raw[:, 3] + cqr["c50"] * s50), q_raw[:, 3])
    p50 = q_raw[:, 2]

    # Enforce P10 <= P25 <= P50 <= P75 <= P90 cleanly
    p25 = np.minimum(p25, p50)
    p10 = np.minimum(p10, p25)
    p75 = np.maximum(p75, p50)
    p90 = np.maximum(p90, p75)

    out[:, 0] = np.maximum(0.0, p10)
    out[:, 1] = np.maximum(out[:, 0], p25)
    out[:, 2] = np.maximum(out[:, 1], p50)
    out[:, 3] = np.maximum(out[:, 2], p75)
    out[:, 4] = np.maximum(out[:, 3], p90)
    return out


def _fit_predict_cqr_fold(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    feat_cols: list[str],
    *,
    window_days: int,
    use_hurdle: bool,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Inner-OOF CQR inside a single outer training fold (strictly zero leakage)."""
    inner_wys = sorted(tr_df["water_year"].unique())
    q_inner = np.zeros((len(tr_df), 5), dtype=np.float64)
    for iwy in inner_wys:
        itr = tr_df[tr_df["water_year"] != iwy]
        iva_mask = (tr_df["water_year"] == iwy).to_numpy()
        iva = tr_df.loc[iva_mask]
        if use_hurdle:
            b_in = _fit_hurdle_gbdt_5q(itr, feat_cols, window_days=window_days)
            q_in, _ = _predict_hurdle_gbdt_5q_raw(b_in, iva)
        else:
            b_in = _fit_direct_q_hgb(itr, feat_cols, window_days=window_days)
            q_in = _predict_direct_q_hgb_raw(b_in, iva)
        q_inner[iva_mask] = q_in

    cqr = _fit_scaled_cqr_params(
        tr_df["obs_total_in"].to_numpy(dtype=np.float64),
        q_inner,
        np.maximum(0.0, tr_df["nbm_total_in"].to_numpy(dtype=np.float64)),
        window_days,
    )

    if use_hurdle:
        b_full = _fit_hurdle_gbdt_5q(tr_df, feat_cols, window_days=window_days)
        q_va_raw, _ = _predict_hurdle_gbdt_5q_raw(b_full, va_df)
    else:
        b_full = _fit_direct_q_hgb(tr_df, feat_cols, window_days=window_days)
        q_va_raw = _predict_direct_q_hgb_raw(b_full, va_df)

    q_va = _apply_scaled_cqr(
        q_va_raw,
        np.maximum(0.0, va_df["nbm_total_in"].to_numpy(dtype=np.float64)),
        cqr,
    )
    return _make_pred_df(va_df, window_days, q_va), cqr


# ---------------------------------------------------------------------------
# Model 6: Hurdle + Heteroscedastic LogNormal (scale driven by GEFS spread + disagreement)
# ---------------------------------------------------------------------------

_HETERO_SCALE_FEATS = (
    "log_nbm_total",
    "log_gefs_spr_snow",
    "gefs_rel_spr",
    "gefs_spr_t2m_mean",
    "log_abs_nbm_gfs",
    "log_abs_nbm_hrrr",
    "log_abs_nbm_gefs",
    "log_mm_std",
    "elev_minus_sl_kft",
    "borderline_frac",
    "freezing_frac",
    "warm_nose_frac",
    "log_nbm_f48_sp",
)


def _scale_design_matrix(df: pd.DataFrame) -> np.ndarray:
    """Standardized physical uncertainty features for heteroscedastic log-scale model."""
    nbm = np.maximum(0.0, np.nan_to_num(df["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
    gspr = np.maximum(0.0, np.nan_to_num(df["gefs_spr_snow10_total_in"].to_numpy(dtype=np.float64), nan=0.0))
    grel = np.clip(np.nan_to_num(df["gefs_rel_spr"].to_numpy(dtype=np.float64), nan=0.5), 0.0, 4.0)
    gt2m = np.clip(np.nan_to_num(df["gefs_spr_t2m_mean"].to_numpy(dtype=np.float64), nan=1.0), 0.0, 10.0)
    dgfs = np.maximum(0.0, np.nan_to_num(df["abs_nbm_gfs_diff"].to_numpy(dtype=np.float64), nan=0.0))
    dhrrr = np.maximum(0.0, np.nan_to_num(df["abs_nbm_hrrr_f48_diff"].to_numpy(dtype=np.float64), nan=0.0))
    dgefs = np.maximum(0.0, np.nan_to_num(df["abs_nbm_gefs_diff"].to_numpy(dtype=np.float64), nan=0.0))
    mstd = np.maximum(0.0, np.nan_to_num(df["mm_total_std"].to_numpy(dtype=np.float64), nan=0.0))
    esl = np.clip(np.nan_to_num(df["elev_minus_sl_mean"].to_numpy(dtype=np.float64), nan=1000.0) / 1000.0, -5.0, 8.0)
    bfr = np.nan_to_num(df["borderline_frac"].to_numpy(dtype=np.float64), nan=0.2)
    ffr = np.nan_to_num(df["freezing_frac"].to_numpy(dtype=np.float64), nan=0.6)
    wn = np.nan_to_num(df["warm_nose_frac"].to_numpy(dtype=np.float64), nan=0.0)
    f48sp = np.maximum(0.0, np.nan_to_num(df["nbm_f48_spread_in"].to_numpy(dtype=np.float64), nan=0.0))

    # Climate group one-hot (excluding first group for identifiability)
    grp_cols = [(df["climate_group"].astype(str) == g).to_numpy(dtype=np.float64) for g in _GRP_NAMES[1:]]
    cols = [
        np.ones(len(df), dtype=np.float64),
        np.log1p(nbm),
        np.log1p(gspr),
        grel,
        gt2m,
        np.log1p(dgfs),
        np.log1p(dhrrr),
        np.log1p(dgefs),
        np.log1p(mstd),
        esl,
        bfr,
        ffr,
        wn,
        np.log1p(f48sp),
        *grp_cols,
    ]
    return np.column_stack(cols)


def _fit_predict_hetero_hurdle_lognorm_fold(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    feat_cols: list[str],
    *,
    window_days: int,
    delta: float = 0.5,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Hurdle + Heteroscedastic LogNormal with inner-OOF scale NLL optimization."""
    cols = [c for c in feat_cols if c in tr_df.columns]
    wet_thr = 0.1 if window_days == 1 else 0.25

    y_tr = tr_df["obs_total_in"].to_numpy(dtype=np.float64)
    z_tr = np.log(np.maximum(0.0, y_tr) + delta)
    wet_tr = y_tr >= wet_thr

    # 1. Inner-OOF location predictions mu_hat on wet rows so scale sigma(X) fits true OOF errors!
    mu_inner_oof = np.full(len(tr_df), np.nan, dtype=np.float64)
    inner_wys = sorted(tr_df["water_year"].unique())
    for iwy in inner_wys:
        m_itr = (tr_df["water_year"] != iwy).to_numpy() & wet_tr
        m_iva = (tr_df["water_year"] == iwy).to_numpy() & wet_tr
        reg_in = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=200, max_depth=4,
            min_samples_leaf=30, learning_rate=0.045, l2_regularization=10.0, random_state=42,
        )
        reg_in.fit(tr_df.loc[m_itr, cols].to_numpy(dtype=np.float64), z_tr[m_itr])
        mu_inner_oof[m_iva] = reg_in.predict(tr_df.loc[m_iva, cols].to_numpy(dtype=np.float64))

    # 2. Fit heteroscedastic log-scale model log(sigma) = X_s @ beta by exact Gaussian NLL on inner-OOF residuals
    r_oof = z_tr[wet_tr] - mu_inner_oof[wet_tr]
    Xs_tr = _scale_design_matrix(tr_df.loc[wet_tr])
    # Standardize non-intercept columns for clean L2 regularization
    mu_xs = np.mean(Xs_tr[:, 1:], axis=0)
    sd_xs = np.maximum(np.std(Xs_tr[:, 1:], axis=0), 1e-6)
    Xs_std = np.column_stack([np.ones(len(Xs_tr)), (Xs_tr[:, 1:] - mu_xs) / sd_xs])

    p0 = np.zeros(Xs_std.shape[1], dtype=np.float64)
    p0[0] = math.log(max(0.15, float(np.std(r_oof))))

    def _nll(beta: np.ndarray) -> tuple[float, np.ndarray]:
        ls = np.clip(Xs_std @ beta, -2.2, 1.4)
        inv_s2 = np.exp(-2.0 * ls)
        r2_inv_s2 = (r_oof ** 2) * inv_s2
        loss = float(np.mean(ls + 0.5 * r2_inv_s2)) + 0.005 * float(np.sum(beta[1:] ** 2))
        # Exact gradient w.r.t. beta
        d_ls = (1.0 - r2_inv_s2) / len(r_oof)
        grad = Xs_std.T @ d_ls
        grad[1:] += 0.01 * beta[1:]
        return loss, grad

    res = minimize(_nll, p0, method="L-BFGS-B", jac=True, options={"maxiter": 150})
    beta_hat = res.x

    # 3. Fit full-fold wet classifier and log-location regressor
    clf = HistGradientBoostingClassifier(
        max_iter=200, max_depth=4, min_samples_leaf=40, learning_rate=0.05,
        l2_regularization=8.0, random_state=42,
    )
    clf.fit(tr_df[cols].to_numpy(dtype=np.float64), wet_tr.astype(int))

    reg_full = HistGradientBoostingRegressor(
        loss="squared_error", max_iter=200, max_depth=4,
        min_samples_leaf=30, learning_rate=0.045, l2_regularization=10.0, random_state=42,
    )
    reg_full.fit(tr_df.loc[wet_tr, cols].to_numpy(dtype=np.float64), z_tr[wet_tr])

    # 4. Predict analytic hurdle-LogNormal quantiles on va_df
    X_va = va_df[cols].to_numpy(dtype=np.float64)
    pw = clf.predict_proba(X_va)[:, 1]
    mu_va = reg_full.predict(X_va)
    Xs_va = _scale_design_matrix(va_df)
    Xs_va_std = np.column_stack([np.ones(len(Xs_va)), (Xs_va[:, 1:] - mu_xs) / sd_xs])
    sig_va = np.exp(np.clip(Xs_va_std @ beta_hat, -2.2, 1.4))

    out_q = np.empty((len(va_df), 5), dtype=np.float64)
    for j, tau in enumerate(Q_LEVELS_5):
        u = np.clip((tau - (1.0 - pw)) / np.maximum(pw, 1e-6), 1e-4, 1.0 - 1e-4)
        q_pos = np.maximum(0.0, np.exp(mu_va + sig_va * norm.ppf(u)) - delta)
        out_q[:, j] = np.where(tau <= (1.0 - pw), 0.0, q_pos)

    for j in range(1, 5):
        out_q[:, j] = np.maximum(out_q[:, j - 1], out_q[:, j])
    return _make_pred_df(va_df, window_days, out_q), beta_hat


# ---------------------------------------------------------------------------
# Model 7: Parametric Heteroscedastic Censored-Normal EMOS (5-quantile pinball)
# ---------------------------------------------------------------------------

def _emos_design(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    nbm = np.maximum(0.0, np.nan_to_num(df["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
    gfs = np.maximum(0.0, np.nan_to_num(df["gfs_total_in"].to_numpy(dtype=np.float64), nan=nbm))
    gefs = np.maximum(0.0, np.nan_to_num(df["gefs_avg_snow10_total_in"].to_numpy(dtype=np.float64), nan=nbm))
    hrrr_diff = np.nan_to_num(df["nbm_hrrr_f48_diff"].to_numpy(dtype=np.float64), nan=0.0)
    dz = np.clip(np.nan_to_num(df["dz_nbm_ft"].to_numpy(dtype=np.float64), nan=0.0) / 1000.0, -3.0, 5.0)
    gspr = np.maximum(0.0, np.nan_to_num(df["gefs_spr_snow10_total_in"].to_numpy(dtype=np.float64), nan=0.5))
    gt2m = np.clip(np.nan_to_num(df["gefs_spr_t2m_mean"].to_numpy(dtype=np.float64), nan=1.0), 0.0, 8.0)
    bfr = np.nan_to_num(df["borderline_frac"].to_numpy(dtype=np.float64), nan=0.2)
    esl = np.clip(np.nan_to_num(df["elev_minus_sl_mean"].to_numpy(dtype=np.float64), nan=1000.0) / 2000.0, -3.0, 4.0)

    X_mu = np.column_stack([np.ones(len(df)), nbm, -hrrr_diff, gfs - nbm, gefs - nbm, dz])
    X_sig = np.column_stack([
        np.ones(len(df)),
        np.sqrt(np.maximum(0.0, nbm)),
        gspr,
        np.abs(nbm - gfs),
        np.abs(hrrr_diff),
        np.abs(nbm - gefs),
        gt2m,
        bfr,
        esl,
    ])
    return X_mu, X_sig


def _fit_emos_5q(train_df: pd.DataFrame, *, window_days: int) -> dict[str, Any]:
    def _fit_one(sub: pd.DataFrame) -> np.ndarray:
        Xm, Xs = _emos_design(sub)
        y = sub["obs_total_in"].to_numpy(dtype=np.float64)
        p0 = np.array([
            0.0, 1.0, 0.1, 0.05, 0.05, 0.05,
            0.3 * math.sqrt(window_days), 0.5, 0.4, 0.2, 0.1, 0.1, 0.1, 0.2, -0.1,
        ])

        def _obj(p: np.ndarray) -> float:
            mu = Xm @ p[:6]
            sig = np.exp(np.clip((Xs @ p[6:]) / 4.0, -2.5, 3.5))
            loss = 0.0
            for tau, z in zip(Q_LEVELS_5, _Z_5):
                qhat = np.maximum(0.0, mu + z * sig)
                e = y - qhat
                loss += float(np.mean(np.where(e >= 0.0, tau * e, (tau - 1.0) * e)))
            return loss + 0.002 * float(np.sum(p[2:] ** 2))

        res = minimize(_obj, p0, method="BFGS", options={"maxiter": 80})
        return res.x

    p_glob = _fit_one(train_df)
    p_grp: dict[str, np.ndarray] = {}
    for g, sub in train_df.groupby("climate_group"):
        p_grp[str(g)] = _fit_one(sub) if len(sub) >= 120 else p_glob
    return {"window_days": int(window_days), "params_global": p_glob, "params_by_grp": p_grp}


def _predict_emos_5q(bundle: dict[str, Any], eval_df: pd.DataFrame) -> pd.DataFrame:
    Xm, Xs = _emos_design(eval_df)
    grps = eval_df["climate_group"].astype(str).to_numpy()
    out_q = np.empty((len(eval_df), 5), dtype=np.float64)
    for g in np.unique(grps):
        m = grps == g
        p = bundle["params_by_grp"].get(str(g), bundle["params_global"])
        mu = Xm[m] @ p[:6]
        sig = np.exp(np.clip((Xs[m] @ p[6:]) / 4.0, -2.5, 3.5))
        for j, z in enumerate(_Z_5):
            out_q[m, j] = np.maximum(0.0, mu + z * sig)
    for j in range(1, 5):
        out_q[:, j] = np.maximum(out_q[:, j - 1], out_q[:, j])
    return _make_pred_df(eval_df, int(bundle["window_days"]), out_q)


# ---------------------------------------------------------------------------
# Prediction DataFrame helper & Metrics (Width, Coverage, Winkler, CRPS)
# ---------------------------------------------------------------------------

def _make_pred_df(eval_df: pd.DataFrame, window_days: int, q5: np.ndarray) -> pd.DataFrame:
    pt = (
        0.15 * q5[:, 0]
        + 0.20 * q5[:, 1]
        + 0.30 * q5[:, 2]
        + 0.20 * q5[:, 3]
        + 0.15 * q5[:, 4]
    )
    return pd.DataFrame(
        {
            "station_id": eval_df["station_id"].to_numpy(),
            "init_time_utc": eval_df["init_time_utc"].to_numpy(),
            "region": eval_df["region"].to_numpy(),
            "window_days": int(window_days),
            "snow_in": pt,
            "snow_p10_in": q5[:, 0],
            "snow_p25_in": q5[:, 1],
            "snow_p50_in": q5[:, 2],
            "snow_p75_in": q5[:, 3],
            "snow_p90_in": q5[:, 4],
        }
    )


def _winkler_score(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    width = hi - lo
    under = np.maximum(0.0, lo - y)
    over = np.maximum(0.0, y - hi)
    return width + (2.0 / alpha) * (under + over)


def _crps_5q_array(q5: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute CRPS from 5 quantiles (P10, P25, P50, P75, P90) via piecewise-normal 19-member grid."""
    # Interpolate in z-space across the 4 interior segments and extrapolate outer 0.05/0.95 linearly in z
    n = len(y)
    members = np.empty((n, len(_Z_19)), dtype=np.float64)
    p10, p25, p50, p75, p90 = q5[:, 0], q5[:, 1], q5[:, 2], q5[:, 3], q5[:, 4]
    s_lo_outer = np.maximum(0.0, (p25 - p10) / (_Z_5[1] - _Z_5[0]))
    s_lo_inner = np.maximum(0.0, (p50 - p25) / (_Z_5[2] - _Z_5[1]))
    s_hi_inner = np.maximum(0.0, (p75 - p50) / (_Z_5[3] - _Z_5[2]))
    s_hi_outer = np.maximum(0.0, (p90 - p75) / (_Z_5[4] - _Z_5[3]))

    for k, z in enumerate(_Z_19):
        if z <= _Z_5[1]:
            members[:, k] = p25 + s_lo_outer * (z - _Z_5[1])
        elif z <= _Z_5[2]:
            members[:, k] = p50 + s_lo_inner * (z - _Z_5[2])
        elif z <= _Z_5[3]:
            members[:, k] = p50 + s_hi_inner * (z - _Z_5[2])
        else:
            members[:, k] = p75 + s_hi_outer * (z - _Z_5[3])
    members = np.maximum(0.0, members)
    return fair_crps(members, y, member_axis=-1)


def _score_slice(
    df: pd.DataFrame,
    pred_df: pd.DataFrame,
    mask: np.ndarray,
    *,
    model_name: str,
    window_days: int,
    slice_type: str,
    slice_name: str,
) -> dict[str, Any] | None:
    n_tot = int(np.sum(mask))
    if n_tot == 0:
        return None
    y = df.loc[mask, "obs_total_in"].to_numpy(dtype=np.float64)
    p = pred_df.loc[mask]
    q5 = np.column_stack([p[c].to_numpy(dtype=np.float64) for c in Q_COLS_5])
    p10, p25, p50, p75, p90 = q5[:, 0], q5[:, 1], q5[:, 2], q5[:, 3], q5[:, 4]

    w80 = p90 - p10
    w50 = p75 - p25
    cov80 = ((y >= p10 - 1e-9) & (y <= p90 + 1e-9)).astype(np.float64)
    cov50 = ((y >= p25 - 1e-9) & (y <= p75 + 1e-9)).astype(np.float64)
    wink80 = _winkler_score(p10, p90, y, alpha=0.20)
    wink50 = _winkler_score(p25, p75, y, alpha=0.50)

    crps3 = _compute_crps_array(p.assign(obs_snow_in=y))
    crps5 = _crps_5q_array(q5, y)

    sd = y >= 1.0
    b6 = y >= 6.0
    b20 = y >= 20.0

    nbm = np.maximum(0.0, np.nan_to_num(df.loc[mask, "nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))

    def _m(arr: np.ndarray, m: np.ndarray) -> float | None:
        return round(float(np.mean(arr[m])), 4) if np.any(m) else None

    def _rel(w_arr: np.ndarray, m: np.ndarray) -> float | None:
        if not np.any(m):
            return None
        return round(float(np.median(w_arr[m] / np.maximum(1.0, p50[m]))), 4)

    return {
        "model": model_name,
        "window_days": int(window_days),
        "slice_type": slice_type,
        "slice_name": slice_name,
        "n_pairs": n_tot,
        "n_snow_days": int(np.sum(sd)),
        "n_6in_plus": int(np.sum(b6)),
        "n_20in_plus": int(np.sum(b20)),
        "mean_nbm_in": round(float(np.mean(nbm)), 4),
        "mean_obs_in": round(float(np.mean(y)), 4),
        # 80% interval (P10-P90)
        "width80_all": round(float(np.mean(w80)), 4),
        "width80_snow_day": _m(w80, sd),
        "width80_6in": _m(w80, b6),
        "width80_20in": _m(w80, b20),
        "rel_width80_all": round(float(np.median(w80 / np.maximum(1.0, p50))), 4),
        "rel_width80_6in": _rel(w80, b6),
        "cov80_all": round(float(np.mean(cov80)), 4),
        "cov80_snow_day": _m(cov80, sd),
        "cov80_6in": _m(cov80, b6),
        "cov80_20in": _m(cov80, b20),
        "winkler80_all": round(float(np.mean(wink80)), 4),
        "winkler80_snow_day": _m(wink80, sd),
        "winkler80_6in": _m(wink80, b6),
        # 50% interval (P25-P75)
        "width50_all": round(float(np.mean(w50)), 4),
        "width50_snow_day": _m(w50, sd),
        "width50_6in": _m(w50, b6),
        "width50_20in": _m(w50, b20),
        "rel_width50_all": round(float(np.median(w50 / np.maximum(1.0, p50))), 4),
        "rel_width50_6in": _rel(w50, b6),
        "cov50_all": round(float(np.mean(cov50)), 4),
        "cov50_snow_day": _m(cov50, sd),
        "cov50_6in": _m(cov50, b6),
        "cov50_20in": _m(cov50, b20),
        "winkler50_all": round(float(np.mean(wink50)), 4),
        "winkler50_snow_day": _m(wink50, sd),
        "winkler50_6in": _m(wink50, b6),
        # Distributional & center accuracy
        "crps_3q_in": round(float(np.mean(crps3)), 4),
        "crps_5q_in": round(float(np.mean(crps5)), 4),
        "p50_mae_in": round(float(np.mean(np.abs(p50 - y))), 4),
        "p50_bias_6in": _m(p50 - y, b6),
    }


def _define_issue_time_regimes(df: pd.DataFrame, window_days: int) -> tuple[np.ndarray, np.ndarray]:
    """Strictly issue-time storm regimes among forecasted snow events (nbm >= 1.0 * sqrt(w)).

    - high_agree_cold: cold (t2m_adj_mean <= -2C and elev_minus_sl_mean >= 500ft)
                       AND low spread (gefs_rel_spr <= med and mm_cv <= med)
    - uncertain_or_warm: warm/borderline (t2m_adj_mean > -1C or elev_minus_sl_mean < 500ft)
                         OR high spread (gefs_rel_spr >= p75 or mm_cv >= p75)
    """
    snow_fcst = df["nbm_total_in"].to_numpy(dtype=np.float64) >= (1.0 * math.sqrt(window_days))
    t2 = np.nan_to_num(df["t2m_adj_mean"].to_numpy(dtype=np.float64), nan=-2.0)
    esl = np.nan_to_num(df["elev_minus_sl_mean"].to_numpy(dtype=np.float64), nan=1000.0)
    grel = np.nan_to_num(df["gefs_rel_spr"].to_numpy(dtype=np.float64), nan=0.5)
    mcv = np.nan_to_num(df["mm_cv"].to_numpy(dtype=np.float64), nan=0.3)

    g_med = float(np.median(grel[snow_fcst]))
    m_med = float(np.median(mcv[snow_fcst]))
    g_p75 = float(np.quantile(grel[snow_fcst], 0.75))
    m_p75 = float(np.quantile(mcv[snow_fcst], 0.75))

    high_agree_cold = snow_fcst & (t2 <= -2.0) & (esl >= 500.0) & (grel <= g_med) & (mcv <= m_med)
    uncertain_or_warm = snow_fcst & (
        (t2 > -1.0) | (esl < 500.0) | (grel >= g_p75) | (mcv >= m_p75)
    )
    return high_agree_cold, uncertain_or_warm


# ---------------------------------------------------------------------------
# Main Experiment Runner
# ---------------------------------------------------------------------------

def run_experiment() -> pd.DataFrame:
    t0 = time.time()
    print("[track3] Building dev-only (WY2024-WY2026) enriched datasets...", flush=True)
    wdfs = build_dev_windows_enriched()
    for w in WINDOWS_DAYS:
        d = wdfs[w]
        print(
            f"  W={w:2d}d | dev={len(d):5d} | sd={int((d['obs_total_in']>=1).sum()):5d} "
            f"| 6in+={int((d['obs_total_in']>=6).sum()):4d} | 20in+={int((d['obs_total_in']>=20).sum()):4d}",
            flush=True,
        )

    cat_feats = ["climate_group_id", "region_id"]
    feats_nbm_only = FEATS_NBM_TERRAIN + FEATS_NBM_EXTRA + cat_feats
    feats_v3_h4 = FEATS_NBM_TERRAIN + FEATS_HRRR + FEATS_GFS + FEATS_GEFS + cat_feats
    feats_mm_full = (
        FEATS_NBM_TERRAIN + FEATS_NBM_EXTRA + FEATS_HRRR + FEATS_GFS + FEATS_GEFS
        + FEATS_MM_SPREAD_EXTRA + cat_feats
    )

    key = ["station_id", "init_time_utc"]
    oof_models: dict[str, pd.DataFrame] = {}

    def _run_oof_model(name: str, fold_fn) -> pd.DataFrame:
        ts = time.time()
        parts = []
        for w in WINDOWS_DAYS:
            df = wdfs[w]
            pw = []
            for val_wy in sorted(df["water_year"].unique()):
                tr = df[df["water_year"] != val_wy].reset_index(drop=True)
                va = df[df["water_year"] == val_wy].reset_index(drop=True)
                pw.append(fold_fn(tr, va, w))
            merged = df[key].merge(pd.concat(pw, ignore_index=True), on=key, how="left")
            parts.append(merged)
        full = enforce_monotonicity_5q(pd.concat(parts, ignore_index=True))
        assert_monotonic_5q(full)
        print(f"  [done] {name:24s} in {time.time() - ts:5.1f}s (0 monotonicity violations)", flush=True)
        return full

    # 1. ranges_eb_oof (OOF refit of live ranges.py / s3_eb_rel_k60 for 5 quantiles)
    oof_models["ranges_eb_oof"] = _run_oof_model(
        "ranges_eb_oof",
        lambda tr, va, w: apply_eb_rel_5q(fit_eb_rel_5q(tr, window_days=w, shrink_k=60.0), va),
    )

    # 2. v3_h4_hurdle (existing v3 h4_nbm_hrrr_gfs_gefs architecture)
    oof_models["v3_h4_hurdle"] = _run_oof_model(
        "v3_h4_hurdle",
        lambda tr, va, w: _make_pred_df(
            va, w, _predict_hurdle_gbdt_5q_raw(_fit_hurdle_gbdt_5q(tr, feats_v3_h4, window_days=w), va)[0]
        ),
    )

    # 3. cqr_nbm_only (Track 2 ablation control: NBM-only + scaled CQR)
    oof_models["cqr_nbm_only"] = _run_oof_model(
        "cqr_nbm_only",
        lambda tr, va, w: _fit_predict_cqr_fold(tr, va, feats_nbm_only, window_days=w, use_hurdle=False)[0],
    )

    # 4. cqr_multimodel_hgb (Track 3a: direct multi-model HistGBT quantiles + scaled CQR)
    cqr_logs: list[tuple[str, int, int, dict[str, float]]] = []
    def _cqr_mm_direct(tr, va, w):
        pred, cqr = _fit_predict_cqr_fold(tr, va, feats_mm_full, window_days=w, use_hurdle=False)
        cqr_logs.append(("cqr_multimodel_hgb", w, int(va["water_year"].iloc[0]), cqr))
        return pred
    oof_models["cqr_multimodel_hgb"] = _run_oof_model("cqr_multimodel_hgb", _cqr_mm_direct)

    # 5. hurdle_cqr_multimodel (Track 3a+: hurdle multi-model HistGBT + scaled CQR)
    def _cqr_mm_hurdle(tr, va, w):
        pred, cqr = _fit_predict_cqr_fold(tr, va, feats_mm_full, window_days=w, use_hurdle=True)
        cqr_logs.append(("hurdle_cqr_multimodel", w, int(va["water_year"].iloc[0]), cqr))
        return pred
    oof_models["hurdle_cqr_multimodel"] = _run_oof_model("hurdle_cqr_multimodel", _cqr_mm_hurdle)

    # 6. hetero_hurdle_lognorm (Track 3b: Hurdle + Heteroscedastic LogNormal)
    hetero_betas: dict[int, list[np.ndarray]] = {w: [] for w in WINDOWS_DAYS}
    def _hetero_fold(tr, va, w):
        pred, beta = _fit_predict_hetero_hurdle_lognorm_fold(tr, va, feats_mm_full, window_days=w)
        hetero_betas[w].append(beta)
        return pred
    oof_models["hetero_hurdle_lognorm"] = _run_oof_model("hetero_hurdle_lognorm", _hetero_fold)

    # 7. hetero_emos_gefs (Track 3b: Parametric Censored-Normal EMOS with GEFS spread + disagreement)
    oof_models["hetero_emos_gefs"] = _run_oof_model(
        "hetero_emos_gefs",
        lambda tr, va, w: _predict_emos_5q(_fit_emos_5q(tr, window_days=w), va),
    )

    # Print learned heteroscedastic log-scale coefficients (averaged across OOF folds)
    print("\n=== LEARNED HETEROSCEDASTIC LOG-SCALE COEFFICIENTS (standardized features, mean across 3 folds) ===")
    feat_labels = ["intercept", *_HETERO_SCALE_FEATS, *[f"grp_{g}" for g in _GRP_NAMES[1:]]]
    for w in WINDOWS_DAYS:
        bmean = np.mean(hetero_betas[w], axis=0)
        top = sorted(zip(feat_labels[1:14], bmean[1:14]), key=lambda kv: abs(kv[1]), reverse=True)[:7]
        top_s = ", ".join(f"{k}={v:+.3f}" for k, v in top)
        print(f"  W={w:2d}d (base_sig={math.exp(bmean[0]):.2f}): {top_s}")

    # Score all models on identical dev OOF pairs: overall, regimes, and per-region
    rows: list[dict[str, Any]] = []
    for w in WINDOWS_DAYS:
        df = wdfs[w]
        all_mask = np.ones(len(df), dtype=bool)
        cold_mask, unc_mask = _define_issue_time_regimes(df, w)
        regions = sorted(df["region"].unique())

        for mname, full_pred in oof_models.items():
            pw = full_pred[full_pred["window_days"] == w].reset_index(drop=True)
            assert len(pw) == len(df), f"Row mismatch for {mname} W={w}"

            # Overall
            r = _score_slice(df, pw, all_mask, model_name=mname, window_days=w, slice_type="overall", slice_name="all_15_regions")
            if r:
                rows.append(r)

            # Regimes: high-agreement cold vs uncertain/warm
            for rname, rmask in (("high_agree_cold", cold_mask), ("uncertain_or_warm", unc_mask)):
                r = _score_slice(df, pw, rmask, model_name=mname, window_days=w, slice_type="regime", slice_name=rname)
                if r:
                    rows.append(r)

            # Per-region breakdown
            for rg in regions:
                rm = (df["region"] == rg).to_numpy()
                r = _score_slice(df, pw, rm, model_name=mname, window_days=w, slice_type="region", slice_name=str(rg))
                if r:
                    rows.append(r)

    res_df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(RESULTS_CSV, index=False)

    # Print clean summary tables
    print("\n=== OVERALL DEV OOF SUMMARY (ALL 15 REGIONS POOLED) ===")
    ov = res_df[res_df["slice_type"] == "overall"]
    cols_show = [
        "window_days", "model",
        "width80_snow_day", "width80_6in", "width80_20in", "cov80_all", "cov80_snow_day", "cov80_6in", "winkler80_all",
        "width50_snow_day", "width50_6in", "width50_20in", "cov50_all", "cov50_snow_day", "cov50_6in", "winkler50_all",
        "crps_3q_in", "crps_5q_in", "p50_mae_in",
    ]
    for w in WINDOWS_DAYS:
        print(f"\n--- W = {w}d ---")
        print(ov[ov["window_days"] == w][cols_show].to_string(index=False))

    print("\n=== REGIME SPLIT: HIGH-AGREEMENT COLD vs UNCERTAIN/WARM STORMS ===")
    rg_df = res_df[res_df["slice_type"] == "regime"]
    cols_reg = [
        "window_days", "slice_name", "model", "n_pairs", "mean_nbm_in",
        "width80_all", "rel_width80_all", "cov80_all", "winkler80_all",
        "width50_all", "rel_width50_all", "cov50_all", "winkler50_all", "crps_5q_in",
    ]
    for w in (3, 11):
        print(f"\n--- W = {w}d ---")
        print(rg_df[rg_df["window_days"] == w][cols_reg].to_string(index=False))

    print(f"\n[track3] Saved {len(res_df)} rows to {RESULTS_CSV} in {time.time() - t0:.1f}s", flush=True)
    return res_df


if __name__ == "__main__":
    run_experiment()
