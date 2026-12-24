"""Direct 1, 3, 7, and 11-day cumulative snowfall models, 6in+ bias fix, and scoring."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from snowfall.backtest.baselines_err import (
    apply_nbm_err_range_table,
    build_nbm_err_range_oof,
    fit_nbm_err_range_table,
)
from snowfall.backtest.eval_expansion import build_batch_dataset
from snowfall.backtest.expand import (
    BATCH1_FORECASTS_DIR,
    BATCH1_SPLITS_JSON,
    BATCH1_STATIONS_PARQUET,
    BATCH1_TRUTH_PARQUET,
)
from snowfall.backtest.experiments import _feature_columns, _hurdle_inv_cdf
from snowfall.backtest.final_model import _fit_predict_pair_hurdles
from snowfall.backtest.pipeline import build_pilot_dataset
from snowfall.backtest.report import generate_html_report
from snowfall.backtest.site_current import build_site_current_windows
from snowfall.backtest.score import (
    REPORTS_DIR,
    _assign_lead_bucket,
    _brier_skill,
    _compute_crps_array,
    _prob_exceed,
    _quantiles_to_members,
    git_short_commit,
)
from snowfall.verify.metrics import fair_crps

WINDOWS_DAYS: tuple[int, ...] = (1, 3, 7, 11)
MODEL_REGIONS: tuple[str, ...] = ("wasatch", "green_mountains")
NBM_ONLY_REGIONS: tuple[str, ...] = ("pacific_northwest", "colorado_rockies", "sierra_california")
ALL_REGIONS: tuple[str, ...] = (*MODEL_REGIONS, *NBM_ONLY_REGIONS)

WINDOW_SCORES_CSV = REPORTS_DIR / "window_scores.csv"


def enforce_window_monotonicity(
    df: pd.DataFrame,
    triplets: list[tuple[str, str, str, str | None]] | None = None,
) -> pd.DataFrame:
    """Enforce 1d <= 3d <= 7d <= 11d and 0 <= p10 <= p50 <= p90 per (station_id, init_time_utc)."""
    if df.empty:
        return df.copy()
    if triplets is None:
        triplets = [("snow_p10_in", "snow_p50_in", "snow_p90_in", "snow_in")]

    out = df.copy()
    out["_orig_pos"] = np.arange(len(out), dtype=np.int64)
    out = out.sort_values(["station_id", "init_time_utc", "window_days"], kind="mergesort").reset_index(drop=True)

    # Identify contiguous (station_id, init_time_utc) blocks
    keys_st = out["station_id"].to_numpy()
    keys_it = out["init_time_utc"].to_numpy()
    n = len(out)
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = (keys_st[1:] != keys_st[:-1]) | (keys_it[1:] != keys_it[:-1])
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], n)

    for p10_col, p50_col, p90_col, mean_col in triplets:
        has_q = all(c in out.columns for c in (p10_col, p50_col, p90_col))
        if has_q:
            a10 = out[p10_col].to_numpy(dtype=np.float64, copy=True)
            a50 = out[p50_col].to_numpy(dtype=np.float64, copy=True)
            a90 = out[p90_col].to_numpy(dtype=np.float64, copy=True)
            if np.any(np.isfinite(a10)) or np.any(np.isfinite(a50)) or np.any(np.isfinite(a90)):
                for s, e in zip(starts, ends):
                    v10 = np.maximum.accumulate(np.maximum(0.0, np.nan_to_num(a10[s:e], nan=0.0)))
                    v50 = np.maximum.accumulate(np.maximum(v10, np.nan_to_num(a50[s:e], nan=0.0)))
                    v90 = np.maximum.accumulate(np.maximum(v50, np.nan_to_num(a90[s:e], nan=0.0)))
                    a10[s:e] = v10
                    a50[s:e] = v50
                    a90[s:e] = v90
                out[p10_col] = a10
                out[p50_col] = a50
                out[p90_col] = a90
        if mean_col is not None and mean_col in out.columns:
            am = out[mean_col].to_numpy(dtype=np.float64, copy=True)
            if np.any(np.isfinite(am)):
                for s, e in zip(starts, ends):
                    am[s:e] = np.maximum.accumulate(np.maximum(0.0, np.nan_to_num(am[s:e], nan=0.0)))
                out[mean_col] = am

    out = out.sort_values("_orig_pos", kind="mergesort").drop(columns=["_orig_pos"]).reset_index(drop=True)
    return out


def count_window_monotonicity_violations(
    df: pd.DataFrame,
    triplets: list[tuple[str, str, str, str | None]] | None = None,
    *,
    tol: float = 1e-9,
) -> int:
    """Count violations of 1d <= 3d <= 7d <= 11d or 0 <= p10 <= p50 <= p90."""
    if df.empty:
        return 0
    if triplets is None:
        triplets = [("snow_p10_in", "snow_p50_in", "snow_p90_in", "snow_in")]
    s = df.sort_values(["station_id", "init_time_utc", "window_days"], kind="mergesort").reset_index(drop=True)
    violations = 0
    for _, grp in s.groupby(["station_id", "init_time_utc"], sort=False):
        for p10_col, p50_col, p90_col, mean_col in triplets:
            cols_to_check = []
            if all(c in grp.columns for c in (p10_col, p50_col, p90_col)):
                v10 = grp[p10_col].to_numpy(dtype=np.float64)
                v50 = grp[p50_col].to_numpy(dtype=np.float64)
                v90 = grp[p90_col].to_numpy(dtype=np.float64)
                violations += int(np.sum(v10 < -tol))
                violations += int(np.sum(v50 < v10 - tol))
                violations += int(np.sum(v90 < v50 - tol))
                cols_to_check.extend([v10, v50, v90])
            if mean_col is not None and mean_col in grp.columns:
                vm = grp[mean_col].to_numpy(dtype=np.float64)
                violations += int(np.sum(vm < -tol))
                cols_to_check.append(vm)
            for arr in cols_to_check:
                if len(arr) > 1:
                    violations += int(np.sum(np.diff(arr) < -tol))
    return violations


def _window_feature_columns(df: pd.DataFrame) -> list[str]:
    """Strictly issue-time cumulative window features (ZERO station_id/lat/lon)."""
    candidates = [
        "nbm_total_in", "nbm_qpf_total_in", "nbm_max_day_in", "nbm_n_wet_days",
        "gfs_total_in", "gfs_qpf_total_in", "ifs_total_in", "ifs_qpf_total_in",
        "hrrr_total_in", "hrrr_days_avail", "phys_total_in", "wind_compaction_total_in",
        "t2m_adj_mean", "t2m_adj_min", "t2m_adj_max", "tw2m_mean", "tw2m_min",
        "nbm_slr_mean", "nbm_snow_level_mean", "nbm_gust_mean", "nbm_gust_max",
        "t700_mean", "rh700_mean", "spd700_mean", "w700_mean", "dgz_frac",
        "mm_total_mean", "mm_total_std", "nbm_f24_48_spread",
        "elevation_ft", "dz_nbm_ft", "dz_gfs_ft", "dz_ifs_ft",
        "slope_deg", "aspect_sin", "aspect_cos", "shelter_m", "upslope_700_mean",
        "sin_doy", "cos_doy",
    ]
    return [c for c in candidates if c in df.columns]


def build_window_dataset(
    daily_df: pd.DataFrame,
    window_days: int,
    *,
    require_obs: bool = True,
) -> pd.DataFrame:
    """Aggregate complete W-day forecast windows from daily_df (no partial windows)."""
    max_lead = 24 * int(window_days)
    sub = daily_df[daily_df["lead_hours"] <= max_lead].copy()
    if sub.empty:
        return pd.DataFrame()

    # For live_forward (require_obs=False), obs_snow_in may be absent.
    has_obs = "obs_snow_in" in sub.columns
    has_split = "split" in sub.columns

    # Precompute daily helper columns
    sub["_wet_nbm"] = (np.nan_to_num(sub["nbm_snow_in"], nan=0.0) >= 0.25).astype(float)
    sub["_hrrr_avail"] = sub["hrrr_snow_in"].notna().astype(float) if "hrrr_snow_in" in sub else 0.0
    sub["_nbm_sp"] = sub["nbm_spread_in"].fillna(0.0) if "nbm_spread_in" in sub else 0.0

    # Group by (station_id, init_time_utc)
    agg_dict: dict[str, Any] = {
        "lead_hours": "count",
        "region": "first",
        "nbm_snow_in": "sum",
        "nbm_qpf_in": "sum",
        "_wet_nbm": "sum",
        "t2m_adj_c": ["mean", "min", "max"],
        "tw2m_c": ["mean", "min"],
        "nbm_slr": "mean",
        "nbm_snow_level_ft": "mean",
        "nbm_gust_mph": ["mean", "max"],
        "t700_c": "mean",
        "rh700": "mean",
        "spd700": "mean",
        "w700": "mean",
        "dgz_flag": "mean",
        "_nbm_sp": "sum",
        "elevation_ft": "first",
        "dz_nbm_ft": "first",
        "dz_gfs_ft": "first",
        "dz_ifs_ft": "first",
        "sin_doy": "first",
        "cos_doy": "first",
        "valid_end_utc": "max",
    }
    if has_obs:
        agg_dict["obs_snow_in"] = "sum"
        agg_dict["water_year"] = "first"
    if has_split:
        # Strict: window belongs to 'test' if ANY day in window is 'test', else 'dev'
        sub["_is_test"] = (sub["split"] == "test").astype(int)
        agg_dict["_is_test"] = "max"
    for c in ("gfs_snow_in", "gfs_qpf_in", "ifs_snow_in", "ifs_qpf_in", "hrrr_snow_in", "phys_snow_in", "wind_compaction_snow_in", "slope_deg", "aspect_sin", "aspect_cos", "shelter_m", "upslope_700"):
        if c in sub.columns:
            agg_dict[c] = "sum" if c.endswith("_in") else ("mean" if c == "upslope_700" else "first")
    if "hrrr_snow_in" in sub.columns:
        agg_dict["_hrrr_avail"] = "sum"

    # Compute nbm_max_day_in separately
    max_day = sub.groupby(["station_id", "init_time_utc"], sort=False)["nbm_snow_in"].max().rename("nbm_max_day_in")
    g = sub.groupby(["station_id", "init_time_utc"], sort=False).agg(agg_dict)
    # Flatten MultiIndex columns
    flat_cols = []
    for c in g.columns:
        if isinstance(c, tuple):
            flat_cols.append(c[0] if c[1] in ("first", "sum", "count", "max") and c[0] not in ("t2m_adj_c", "tw2m_c", "nbm_gust_mph") else f"{c[0]}_{c[1]}")
        else:
            flat_cols.append(str(c))
    g.columns = flat_cols
    g = g.join(max_day).reset_index()

    # Keep ONLY complete W-day windows!
    g = g[g["lead_hours"] == int(window_days)].copy()
    if g.empty:
        return g

    rename = {
        "nbm_snow_in": "nbm_total_in",
        "nbm_qpf_in": "nbm_qpf_total_in",
        "_wet_nbm": "nbm_n_wet_days",
        "gfs_snow_in": "gfs_total_in",
        "gfs_qpf_in": "gfs_qpf_total_in",
        "ifs_snow_in": "ifs_total_in",
        "ifs_qpf_in": "ifs_qpf_total_in",
        "hrrr_snow_in": "hrrr_total_in",
        "_hrrr_avail": "hrrr_days_avail",
        "phys_snow_in": "phys_total_in",
        "wind_compaction_snow_in": "wind_compaction_total_in",
        "t2m_adj_c_mean": "t2m_adj_mean",
        "t2m_adj_c_min": "t2m_adj_min",
        "t2m_adj_c_max": "t2m_adj_max",
        "tw2m_c_mean": "tw2m_mean",
        "tw2m_c_min": "tw2m_min",
        "nbm_slr": "nbm_slr_mean",
        "nbm_snow_level_ft": "nbm_snow_level_mean",
        "nbm_gust_mph_mean": "nbm_gust_mean",
        "nbm_gust_mph_max": "nbm_gust_max",
        "t700_c": "t700_mean",
        "rh700": "rh700_mean",
        "spd700": "spd700_mean",
        "w700": "w700_mean",
        "dgz_flag": "dgz_frac",
        "_nbm_sp": "nbm_f24_48_spread",
        "upslope_700": "upslope_700_mean",
        "obs_snow_in": "obs_total_in",
    }
    g = g.rename(columns={k: v for k, v in rename.items() if k in g.columns})
    if has_split:
        g["split"] = np.where(g["_is_test"] > 0, "test", "dev")
        g = g.drop(columns=["_is_test"])

    # If IFS/GFS/HRRR sums are 0 only because all days were NaN, restore NaN cleanly for std
    tcols = [c for c in ("nbm_total_in", "gfs_total_in", "ifs_total_in") if c in g.columns]
    if tcols:
        mat = g[tcols].to_numpy(dtype=np.float64)
        with np.errstate(all="ignore"):
            g["mm_total_mean"] = np.nanmean(mat, axis=1)
            g["mm_total_std"] = np.nan_to_num(np.nanstd(mat, axis=1), nan=0.0)

    g["window_days"] = int(window_days)
    if require_obs and has_obs:
        g = g[np.isfinite(g["obs_total_in"])].copy()
    return g.reset_index(drop=True)


def fit_window_hurdle_model(
    train_df: pd.DataFrame,
    *,
    window_days: int,
    bigstorm_alpha: float = 0.0,
    tail_scale: float = 1.0,
) -> dict[str, Any]:
    """Fit direct W-day residual+raw hurdle model with optional 6in+ sample weighting."""
    feat_cols = _window_feature_columns(train_df)
    X_tr = train_df[feat_cols].to_numpy(dtype=np.float64)
    y_tr = train_df["obs_total_in"].to_numpy(dtype=np.float64)
    anc_tr = np.nan_to_num(train_df["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0)

    wet_thr = 0.1 if window_days == 1 else 0.25
    clf = HistGradientBoostingClassifier(
        max_iter=220, max_depth=4, min_samples_leaf=30, learning_rate=0.04,
        l2_regularization=6.0, random_state=42,
    )
    clf.fit(X_tr, (y_tr >= wet_thr).astype(int))

    wet_tr = y_tr >= wet_thr
    Xw = X_tr[wet_tr]
    yw = y_tr[wet_tr]
    rw = yw - anc_tr[wet_tr]
    # Magnitude-aware weights boost heavy snow days (6"+) cleanly without touching dry days.
    sw = 1.0 + float(bigstorm_alpha) * np.clip(yw / 6.0, 0.0, 3.0)

    q_grid = (0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95)
    raw_q_models: dict[float, HistGradientBoostingRegressor] = {}
    res_q_models: dict[float, HistGradientBoostingRegressor] = {}
    for q in q_grid:
        mr = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=220, max_depth=4,
            min_samples_leaf=20, learning_rate=0.04, l2_regularization=6.0, random_state=42,
        )
        mr.fit(Xw, yw, sample_weight=sw)
        raw_q_models[q] = mr

        ms = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=220, max_depth=4,
            min_samples_leaf=20, learning_rate=0.04, l2_regularization=6.0, random_state=42,
        )
        ms.fit(Xw, rw, sample_weight=sw)
        res_q_models[q] = ms

    raw_mean = HistGradientBoostingRegressor(
        loss="squared_error", max_iter=220, max_depth=4,
        min_samples_leaf=20, learning_rate=0.04, l2_regularization=6.0, random_state=42,
    )
    raw_mean.fit(Xw, yw, sample_weight=sw)

    res_mean = HistGradientBoostingRegressor(
        loss="squared_error", max_iter=220, max_depth=4,
        min_samples_leaf=20, learning_rate=0.04, l2_regularization=6.0, random_state=42,
    )
    res_mean.fit(Xw, rw, sample_weight=sw)

    return {
        "window_days": int(window_days),
        "feat_cols": feat_cols,
        "wet_thr": wet_thr,
        "bigstorm_alpha": float(bigstorm_alpha),
        "tail_scale": float(tail_scale),
        "clf": clf,
        "raw_q_models": raw_q_models,
        "res_q_models": res_q_models,
        "raw_mean": raw_mean,
        "res_mean": res_mean,
        "nbm_err_table": fit_nbm_err_range_table(
            train_df, target_col="obs_total_in", nbm_col="nbm_total_in",
            group_col=None, window_days=window_days,
        ),
    }


def predict_window_hurdle_model(
    bundle: dict[str, Any],
    eval_df: pd.DataFrame,
    *,
    w_res: float = 0.55,
    anchor_nbm_storms: bool = False,
    storm_thr: float = 3.0,
    storm_weight: float = 0.50,
) -> pd.DataFrame:
    feat_cols: list[str] = bundle["feat_cols"]
    ev = eval_df.copy()
    for c in feat_cols:
        if c not in ev.columns:
            ev[c] = np.nan
    X_ev = ev[feat_cols].to_numpy(dtype=np.float64)
    anc_ev = np.nan_to_num(ev["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0)
    wet_thr = float(bundle["wet_thr"])

    prob_wet = bundle["clf"].predict_proba(X_ev)[:, 1]
    raw_q = {q: np.maximum(wet_thr, m.predict(X_ev)) for q, m in bundle["raw_q_models"].items()}
    res_q = {q: np.maximum(wet_thr, anc_ev + m.predict(X_ev)) for q, m in bundle["res_q_models"].items()}

    raw_cm = np.maximum(0.0, bundle["raw_mean"].predict(X_ev))
    res_cm = np.maximum(0.0, anc_ev + bundle["res_mean"].predict(X_ev))

    def _unpack(qd: dict[float, np.ndarray], cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p10 = np.where(prob_wet < 0.90, 0.0, _hurdle_inv_cdf(prob_wet, qd, 0.10))
        p50 = _hurdle_inv_cdf(prob_wet, qd, 0.50)
        p90 = _hurdle_inv_cdf(prob_wet, qd, 0.90)
        return p10, p50, p90, prob_wet * cm

    r10, r50, r90, rpt = _unpack(raw_q, raw_cm)
    s10, s50, s90, spt = _unpack(res_q, res_cm)

    w_raw = 1.0 - w_res
    p10 = np.where(prob_wet < 0.90, 0.0, w_res * s10 + w_raw * r10)
    p50 = np.maximum(p10, w_res * s50 + w_raw * r50)
    p90 = np.maximum(p50, w_res * s90 + w_raw * r90)
    pt = np.maximum(0.0, w_res * spt + w_raw * rpt)

    # Distributional big-storm floor (v2): when NBM signals a real storm (>= storm_thr),
    # shift mean, P50, P90, and wet P10 upward together so visitors see the storm fix.
    # Dry days (nbm < storm_thr) stay untouched and zero-inflation (p10=0 when prob_wet<0.90) holds.
    if anchor_nbm_storms:
        sw = float(storm_weight)
        st = float(storm_thr)
        mask = anc_ev >= st
        new_p50 = np.where(mask, np.maximum(p50, (1.0 - sw) * p50 + sw * anc_ev), p50)
        delta_p50 = new_p50 - p50
        p50 = new_p50
        p90 = np.maximum(p50, p90 + delta_p50)
        p10 = np.where(p10 > 0.0, np.minimum(p50, p10 + 0.5 * delta_p50), 0.0)
        pt = np.where(mask, np.maximum(pt, (1.0 - sw) * pt + sw * anc_ev), pt)

    # Optional smooth upper-tail bias fix (keeps dry days at 0 and CRPS quantiles proper)
    ts = float(bundle.get("tail_scale", 1.0))
    if ts != 1.0:
        pt = np.where(pt >= 2.0, 2.0 + (pt - 2.0) * ts, pt)

    return pd.DataFrame(
        {
            "station_id": eval_df["station_id"].to_numpy(),
            "init_time_utc": eval_df["init_time_utc"].to_numpy(),
            "valid_end_utc": eval_df["valid_end_utc"].to_numpy(),
            "region": eval_df["region"].to_numpy(),
            "window_days": int(bundle["window_days"]),
            "snow_in": pt,
            "snow_p10_in": p10,
            "snow_p50_in": p50,
            "snow_p90_in": p90,
            "prob_wet": prob_wet,
        }
    )


def _score_window_table(
    eval_df: pd.DataFrame,
    preds_map: dict[str, pd.DataFrame],
    *,
    experiment_id: str,
    window_days: int,
    split_label: str,
    regions: tuple[str, ...],
) -> pd.DataFrame:
    """Score all models head-to-head against nbm AND nbm_err_range on identical pairs."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rev = git_short_commit()

    y = eval_df["obs_total_in"].to_numpy(dtype=np.float64)
    reg = eval_df["region"].to_numpy(dtype=str)

    # Reference CRPS arrays
    nbm_df = preds_map["nbm"]
    err_df = preds_map["nbm_err_range"]
    nbm_c = _compute_crps_array(nbm_df.assign(obs_snow_in=y))
    err_c = _compute_crps_array(err_df.assign(obs_snow_in=y))
    site_c = _compute_crps_array(preds_map["site_current"].assign(obs_snow_in=y)) if "site_current" in preds_map else None

    rows: list[dict[str, object]] = []
    for mname, mdf in preds_map.items():
        mf = mdf.assign(obs_snow_in=y)
        mc = _compute_crps_array(mf)
        mp = mdf["snow_in"].to_numpy(dtype=np.float64)
        has_q = (
            {"snow_p10_in", "snow_p50_in", "snow_p90_in"}.issubset(mdf.columns)
            and mdf["snow_p50_in"].notna().all()
        )
        p10 = mdf["snow_p10_in"].to_numpy(dtype=np.float64) if has_q else None
        p50 = mdf["snow_p50_in"].to_numpy(dtype=np.float64) if has_q else None
        p90 = mdf["snow_p90_in"].to_numpy(dtype=np.float64) if has_q else None
        p6 = _prob_exceed(mf, 6.0)
        p12 = _prob_exceed(mf, 12.0)

        reg_recs: list[dict[str, object]] = []
        for rg in (*regions, "ALL_EQ"):
            if rg == "ALL_EQ":
                if not reg_recs:
                    continue
                def _mc(k: str) -> float | None:
                    vs = [float(r[k]) for r in reg_recs if r.get(k) is not None and math.isfinite(float(r[k]))]
                    return round(float(np.mean(vs)), 4) if vs else None
                rows.append({
                    "experiment_id": experiment_id, "timestamp_utc": now_utc, "commit": rev,
                    "split": split_label, "region": "model_regions_eq", "window_days": window_days,
                    "model": mname, "n_pairs": sum(int(r["n_pairs"]) for r in reg_recs),
                    "n_6in_plus": sum(int(r["n_6in_plus"]) for r in reg_recs),
                    "crps_in": _mc("crps_in"), "skill_vs_nbm": _mc("skill_vs_nbm"),
                    "skill_vs_nbm_err": _mc("skill_vs_nbm_err"),
                    "skill_vs_site_current": _mc("skill_vs_site_current"),
                    "mae_in": _mc("mae_in"), "bias_in": _mc("bias_in"),
                    "bias_snow_day": _mc("bias_snow_day"), "bias_6in_plus": _mc("bias_6in_plus"),
                    "p50_bias_6in_plus": _mc("p50_bias_6in_plus"),
                    "bss_6in": _mc("bss_6in"), "bss_12in": _mc("bss_12in"),
                    "coverage_80": _mc("coverage_80"),
                })
                continue

            mr = reg == rg
            if not np.any(mr):
                continue
            crps_m = float(np.mean(mc[mr]))
            nbm_sum = float(np.sum(nbm_c[mr]))
            err_sum = float(np.sum(err_c[mr]))
            site_sum = float(np.sum(site_c[mr])) if site_c is not None else 0.0
            diff = mp[mr] - y[mr]
            sd_m = y[mr] >= 1.0
            b6_m = y[mr] >= 6.0
            rec = {
                "experiment_id": experiment_id, "timestamp_utc": now_utc, "commit": rev,
                "split": split_label, "region": rg, "window_days": window_days,
                "model": mname,
                "n_pairs": int(np.sum(mr)),
                "n_6in_plus": int(np.sum(b6_m)),
                "crps_in": round(crps_m, 4),
                "skill_vs_nbm": round(1.0 - float(np.sum(mc[mr])) / nbm_sum, 4) if nbm_sum > 0 else None,
                "skill_vs_nbm_err": round(1.0 - float(np.sum(mc[mr])) / err_sum, 4) if err_sum > 0 else None,
                "skill_vs_site_current": round(1.0 - float(np.sum(mc[mr])) / site_sum, 4) if site_sum > 0 else None,
                "mae_in": round(float(np.mean(np.abs(diff))), 4),
                "bias_in": round(float(np.mean(diff)), 4),
                "bias_snow_day": round(float(np.mean(diff[sd_m])), 4) if np.any(sd_m) else None,
                "bias_6in_plus": round(float(np.mean(diff[b6_m])), 4) if np.any(b6_m) else None,
                "p50_bias_6in_plus": round(float(np.mean((p50[mr] - y[mr])[b6_m])), 4) if (p50 is not None and np.any(b6_m)) else None,
                "bss_6in": round(_brier_skill(p6[mr], y[mr], 6.0), 4) if math.isfinite(_brier_skill(p6[mr], y[mr], 6.0)) else None,
                "bss_12in": round(_brier_skill(p12[mr], y[mr], 12.0), 4) if math.isfinite(_brier_skill(p12[mr], y[mr], 12.0)) else None,
                "coverage_80": round(float(np.mean((y[mr] >= p10[mr]) & (y[mr] <= p90[mr]))), 4) if (p10 is not None and p90 is not None) else None,
            }
            rows.append(rec)
            if rg in MODEL_REGIONS:
                reg_recs.append(rec)
    return pd.DataFrame(rows)


def _load_all_daily() -> pd.DataFrame:
    p_df = build_pilot_dataset()
    b1_df = build_batch_dataset(
        BATCH1_STATIONS_PARQUET, BATCH1_TRUTH_PARQUET, BATCH1_SPLITS_JSON, BATCH1_FORECASTS_DIR
    )
    return pd.concat([p_df, b1_df], ignore_index=True)


def _attach_site_current(wdf: pd.DataFrame, daily_df: pd.DataFrame, window_days: int) -> pd.DataFrame:
    sc = build_site_current_windows(daily_df, window_days)
    key = ["station_id", "init_time_utc"]
    merged = wdf[key].merge(sc, on=key, how="left")
    if merged["snow_p50_in"].isna().any():
        raise RuntimeError(f"site_current missing values for W={window_days}: {int(merged['snow_p50_in'].isna().sum())}")
    return merged


def run_dev_eval_and_bias_fix() -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate v2 1d/3d/7d/11d totals + monotonicity + P50 storm fix + site_current strictly on dev OOF."""
    daily_df = _load_all_daily()
    dev_daily = daily_df[daily_df["split"] == "dev"].reset_index(drop=True)
    hist_test_daily = daily_df[daily_df["split"] == "test"].reset_index(drop=True)

    # First compute daily OOF predictions (for sum_daily_medians comparison)
    print("\n=== Computing daily OOF stacked P50 (for sum_daily_medians baseline) ===", flush=True)
    feat_d = _feature_columns(dev_daily, include_terrain=True)
    daily_p50_oof = np.zeros(len(dev_daily))
    wys_d = dev_daily["water_year"].to_numpy(dtype=int)
    for val_wy in sorted(np.unique(wys_d)):
        mt, mv = wys_d != val_wy, wys_d == val_wy
        c = _fit_predict_pair_hurdles(dev_daily.loc[mt], dev_daily.loc[mv], feat_d)
        daily_p50_oof[mv] = 0.55 * c["res_p50"] + 0.45 * c["raw_p50"]
    dev_daily["_daily_p50"] = daily_p50_oof

    # Build complete window datasets + baseline predictions across all 4 windows first.
    key = ["station_id", "init_time_utc"]
    wdfs_dev: dict[int, pd.DataFrame] = {}
    err_dev_frames: list[pd.DataFrame] = []
    site_dev: dict[int, pd.DataFrame] = {}
    sum_med_dev: dict[int, pd.DataFrame] = {}
    for w in WINDOWS_DAYS:
        wdf = build_window_dataset(dev_daily, w)
        dm = dev_daily[dev_daily["lead_hours"] <= 24 * w].groupby(key, as_index=False)["_daily_p50"].sum()
        wdf = wdf.merge(dm, on=key, how="left")
        wdfs_dev[w] = wdf
        er = build_nbm_err_range_oof(
            wdf.assign(obs_snow_in=wdf["obs_total_in"], nbm_snow_in=wdf["nbm_total_in"]),
            group_col=None, window_days=w,
        )
        er = pd.concat([wdf[key + ["region", "window_days"]].reset_index(drop=True), er.reset_index(drop=True)], axis=1)
        err_dev_frames.append(er)
        site_dev[w] = _attach_site_current(wdf, dev_daily, w)
        sum_med_dev[w] = pd.DataFrame({
            "snow_in": wdf["_daily_p50"].to_numpy(dtype=np.float64),
            "snow_p10_in": np.nan, "snow_p50_in": np.nan, "snow_p90_in": np.nan,
        })

    err_dev_all = enforce_window_monotonicity(pd.concat(err_dev_frames, ignore_index=True))

    # Strict dev-OOF ablation for Wasatch + Green Mountains:
    # training scope (all_5_regions vs model_regions_only) x storm_weight (0.35, 0.50).
    print("\n=== Dev OOF config selection (Wasatch + Green Mountains, monotonic across 1/3/7/11d) ===", flush=True)
    # Cache fitted OOF bundles per (train_scope, w, val_wy)
    bundle_cache: dict[tuple[str, int, int], dict[str, Any]] = {}
    for scope in ("all_5", "model_regions_only"):
        for w in WINDOWS_DAYS:
            wdf = wdfs_dev[w]
            for val_wy in sorted(wdf["water_year"].unique()):
                tr = wdf[wdf["water_year"] != val_wy]
                if scope == "model_regions_only":
                    tr = tr[tr["region"].isin(MODEL_REGIONS)]
                bundle_cache[(scope, w, int(val_wy))] = fit_window_hurdle_model(tr, window_days=w, bigstorm_alpha=0.0)

    def _predict_oof_all_windows(scope: str, *, anchor: bool, storm_weight: float) -> pd.DataFrame:
        parts = []
        for w in WINDOWS_DAYS:
            wdf = wdfs_dev[w]
            wp = []
            for val_wy in sorted(wdf["water_year"].unique()):
                va = wdf[wdf["water_year"] == val_wy]
                b = bundle_cache[(scope, w, int(val_wy))]
                wp.append(predict_window_hurdle_model(b, va, anchor_nbm_storms=anchor, storm_weight=storm_weight))
            merged = wdf[key].merge(pd.concat(wp, ignore_index=True), on=key, how="left")
            parts.append(merged)
        return enforce_window_monotonicity(pd.concat(parts, ignore_index=True))

    # Evaluate candidate configs strictly on dev_oof for MODEL_REGIONS (wasatch + green_mountains)
    cand_results: list[tuple[str, float, float, float, pd.DataFrame]] = []
    for scope in ("all_5", "model_regions_only"):
        for sw in (0.35, 0.50):
            preds_all = _predict_oof_all_windows(scope, anchor=True, storm_weight=sw)
            skills_err: list[float] = []
            min_reg_skill = float("inf")
            p50_b6_list: list[float] = []
            for w in WINDOWS_DAYS:
                wdf = wdfs_dev[w]
                pw = preds_all[preds_all["window_days"] == w].reset_index(drop=True)
                ew = err_dev_all[err_dev_all["window_days"] == w].reset_index(drop=True)
                y = wdf["obs_total_in"].to_numpy(dtype=np.float64)
                reg = wdf["region"].to_numpy(dtype=str)
                cm = _compute_crps_array(pw.assign(obs_snow_in=y))
                ce = _compute_crps_array(ew.assign(obs_snow_in=y))
                p50 = pw["snow_p50_in"].to_numpy(dtype=np.float64)
                w_sk = []
                w_b6 = []
                for rg in MODEL_REGIONS:
                    mr = reg == rg
                    sk = 1.0 - float(np.sum(cm[mr])) / float(np.sum(ce[mr]))
                    w_sk.append(sk)
                    min_reg_skill = min(min_reg_skill, sk)
                    b6 = mr & (y >= 6.0)
                    if np.any(b6):
                        w_b6.append(float(np.mean(p50[b6] - y[b6])))
                skills_err.append(float(np.mean(w_sk)))
                if w_b6:
                    p50_b6_list.append(float(np.mean(w_b6)))
            mean_sk = float(np.mean(skills_err))
            mean_b6 = float(np.mean(p50_b6_list))
            print(
                f"  scope={scope:18s} storm_w={sw:.2f} | skills vs nbm_err={[round(x*100,1) for x in skills_err]}% "
                f"| mean={mean_sk*100:+.2f}% | min_reg_w={min_reg_skill*100:+.2f}% | mean_p50_b6+={mean_b6:+.2f}\"",
                flush=True,
            )
            cand_results.append((scope, sw, mean_sk, min_reg_skill, preds_all))

    # Pick strictly on dev_oof: best mean CRPS skill vs nbm_err_range across the 4 windows
    # (preferring configs where min region-window skill >= 0 if available).
    pos = [c for c in cand_results if c[3] >= 0.0]
    pool = pos if pos else cand_results
    best_scope, best_sw, best_mean_sk, best_min_sk, p_v2_dev_all = max(pool, key=lambda x: x[2])
    print(
        f"--> Selected on dev_oof: train_scope={best_scope}, storm_weight={best_sw:.2f} "
        f"(mean_skill_vs_nbm_err={best_mean_sk*100:+.2f}%, min_reg_w={best_min_sk*100:+.2f}%)",
        flush=True,
    )

    p_base_dev_all = _predict_oof_all_windows(best_scope, anchor=False, storm_weight=best_sw)
    assert count_window_monotonicity_violations(p_v2_dev_all) == 0, "dev_oof v2 monotonicity violation!"
    assert count_window_monotonicity_violations(err_dev_all) == 0, "dev_oof nbm_err monotonicity violation!"

    all_window_scores: list[pd.DataFrame] = []
    for w in WINDOWS_DAYS:
        wdf = wdfs_dev[w]
        pw_base = p_base_dev_all[p_base_dev_all["window_days"] == w].reset_index(drop=True)
        pw_v2 = p_v2_dev_all[p_v2_dev_all["window_days"] == w].reset_index(drop=True)
        ew = err_dev_all[err_dev_all["window_days"] == w].reset_index(drop=True)
        sw_df = site_dev[w]

        nbm_p = pd.DataFrame({
            "snow_in": wdf["nbm_total_in"].to_numpy(dtype=np.float64),
            "snow_p10_in": np.nan, "snow_p50_in": np.nan, "snow_p90_in": np.nan,
        })

        sc = _score_window_table(
            wdf,
            {
                "nbm": nbm_p,
                "site_current": sw_df,
                "nbm_err_range": ew,
                "sum_daily_medians": sum_med_dev[w],
                "direct_total_base": pw_base,
                "direct_total_v2": pw_v2,
            },
            experiment_id=f"exp019_v2_w{w}d_dev_oof",
            window_days=w,
            split_label="dev_oof",
            regions=ALL_REGIONS,
        )
        all_window_scores.append(sc)
        print(f"\n=== WINDOW {w}d HEAD-TO-HEAD (DEV OOF, model_regions_eq = Wasatch + Green Mtns) ===", flush=True)
        cols_show = ["model", "n_pairs", "n_6in_plus", "crps_in", "skill_vs_nbm", "skill_vs_site_current", "skill_vs_nbm_err", "mae_in", "bias_6in_plus", "p50_bias_6in_plus", "bss_6in", "coverage_80"]
        print(sc[sc["region"] == "model_regions_eq"][cols_show].to_string(index=False), flush=True)

    # Also score the USED historical test ONCE for transparent reference (explicitly labeled!)
    print("\n=== USED HISTORICAL TEST REFERENCE (NOT PROSPECTIVE! PNW, CO & Sierra routed to NBM) ===", flush=True)
    te_wdfs: dict[int, pd.DataFrame] = {}
    te_err_parts: list[pd.DataFrame] = []
    te_v2_parts: list[pd.DataFrame] = []
    te_base_parts: list[pd.DataFrame] = []
    te_site: dict[int, pd.DataFrame] = {}
    for w in WINDOWS_DAYS:
        tr_w = wdfs_dev[w]
        if best_scope == "model_regions_only":
            tr_fit = tr_w[tr_w["region"].isin(MODEL_REGIONS)]
        else:
            tr_fit = tr_w
        te_w = build_window_dataset(hist_test_daily, w)
        te_wdfs[w] = te_w
        tbl = fit_nbm_err_range_table(tr_w, target_col="obs_total_in", nbm_col="nbm_total_in", group_col=None, window_days=w)
        pt_e, e10, e50, e90 = apply_nbm_err_range_table(tbl, te_w, nbm_col="nbm_total_in")
        te_err_parts.append(pd.DataFrame({
            "station_id": te_w["station_id"].to_numpy(),
            "init_time_utc": te_w["init_time_utc"].to_numpy(),
            "region": te_w["region"].to_numpy(),
            "window_days": w,
            "snow_in": pt_e, "snow_p10_in": e10, "snow_p50_in": e50, "snow_p90_in": e90,
        }))
        b_v2 = fit_window_hurdle_model(tr_fit, window_days=w, bigstorm_alpha=0.0)
        te_base_parts.append(predict_window_hurdle_model(b_v2, te_w, anchor_nbm_storms=False, storm_weight=best_sw))
        te_v2_parts.append(predict_window_hurdle_model(b_v2, te_w, anchor_nbm_storms=True, storm_weight=best_sw))
        te_site[w] = _attach_site_current(te_w, hist_test_daily, w)

    te_err_all = enforce_window_monotonicity(pd.concat(te_err_parts, ignore_index=True))
    te_base_all = enforce_window_monotonicity(pd.concat(te_base_parts, ignore_index=True))
    te_v2_all = enforce_window_monotonicity(pd.concat(te_v2_parts, ignore_index=True))
    assert count_window_monotonicity_violations(te_v2_all) == 0, "used_hist_test v2 monotonicity violation!"

    for w in WINDOWS_DAYS:
        te_w = te_wdfs[w]
        ew = te_err_all[te_err_all["window_days"] == w].reset_index(drop=True)
        bw = te_base_all[te_base_all["window_days"] == w].reset_index(drop=True)
        vw = te_v2_all[te_v2_all["window_days"] == w].reset_index(drop=True)
        sw_df = te_site[w]
        nbm_te = pd.DataFrame({
            "snow_in": te_w["nbm_total_in"].to_numpy(dtype=np.float64),
            "snow_p10_in": np.nan, "snow_p50_in": np.nan, "snow_p90_in": np.nan,
        })

        # Routed forecast: keep NBM (+ err range) in PNW, CO and Sierra!
        is_nbm_reg = te_w["region"].isin(NBM_ONLY_REGIONS).to_numpy()
        p_routed = vw.copy()
        for col in ("snow_in", "snow_p10_in", "snow_p50_in", "snow_p90_in"):
            p_routed.loc[is_nbm_reg, col] = ew.loc[is_nbm_reg, col].to_numpy()

        sc_te = _score_window_table(
            te_w,
            {
                "nbm": nbm_te,
                "site_current": sw_df,
                "nbm_err_range": ew,
                "direct_total_base": bw,
                "direct_total_v2": p_routed,
            },
            experiment_id=f"exp019_v2_w{w}d_used_hist_test",
            window_days=w,
            split_label="used_hist_test",
            regions=ALL_REGIONS,
        )
        all_window_scores.append(sc_te)
        print(f"--- {w}d (used_hist_test, model_regions_eq) ---")
        cols_show = ["model", "n_pairs", "n_6in_plus", "crps_in", "skill_vs_nbm", "skill_vs_site_current", "skill_vs_nbm_err", "bias_6in_plus", "p50_bias_6in_plus", "coverage_80"]
        print(sc_te[sc_te["region"] == "model_regions_eq"][cols_show].to_string(index=False), flush=True)

    out = pd.concat(all_window_scores, ignore_index=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(WINDOW_SCORES_CSV, index=False)
    selected_cfg = {
        "train_scope": best_scope,
        "storm_weight": best_sw,
        "storm_thr": 3.0,
        "mean_dev_skill_vs_nbm_err": round(best_mean_sk, 4),
        "min_dev_reg_window_skill_vs_nbm_err": round(best_min_sk, 4),
    }
    return selected_cfg, out


if __name__ == "__main__":
    run_dev_eval_and_bias_fix()
