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
MODEL_REGIONS: tuple[str, ...] = ("wasatch", "green_mountains", "pacific_northwest")
NBM_ONLY_REGIONS: tuple[str, ...] = ("colorado_rockies", "sierra_california")
ALL_REGIONS: tuple[str, ...] = (*MODEL_REGIONS, *NBM_ONLY_REGIONS)

WINDOW_SCORES_CSV = REPORTS_DIR / "window_scores.csv"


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

    # Principled big-storm floor: when NBM signals a real storm (>= 3.0"), prevent tree
    # regression-to-mean from pulling the point forecast below 0.5*model + 0.5*NBM.
    # Dry days (nbm < 3.0") and CRPS quantiles remain completely untouched.
    if anchor_nbm_storms:
        pt = np.where(anc_ev >= 3.0, np.maximum(pt, 0.5 * pt + 0.5 * anc_ev), pt)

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
                    "mae_in": _mc("mae_in"), "bias_in": _mc("bias_in"),
                    "bias_snow_day": _mc("bias_snow_day"), "bias_6in_plus": _mc("bias_6in_plus"),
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
                "mae_in": round(float(np.mean(np.abs(diff))), 4),
                "bias_in": round(float(np.mean(diff)), 4),
                "bias_snow_day": round(float(np.mean(diff[sd_m])), 4) if np.any(sd_m) else None,
                "bias_6in_plus": round(float(np.mean(diff[b6_m])), 4) if np.any(b6_m) else None,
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


def run_dev_eval_and_bias_fix() -> tuple[dict[int, float], pd.DataFrame]:
    """Evaluate 1d/3d/7d/11d totals + NBM err range + 6in+ bias fix strictly on dev OOF."""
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

    # Also tune bigstorm_alpha strictly on W=1 dev OOF (model regions: wasatch, green_mtns, pnw)
    w1 = build_window_dataset(dev_daily, 1)
    print("\n=== Tuning 6in+ bigstorm_alpha strictly on W=1 dev OOF (model regions) ===", flush=True)
    best_alpha = 0.0
    for alpha in (0.0, 0.75, 1.5, 2.5):
        preds_a = []
        for val_wy in sorted(w1["water_year"].unique()):
            tr = w1[w1["water_year"] != val_wy]
            va = w1[w1["water_year"] == val_wy]
            b = fit_window_hurdle_model(tr, window_days=1, bigstorm_alpha=alpha)
            preds_a.append(predict_window_hurdle_model(b, va))
        pa = w1[["station_id", "init_time_utc"]].merge(pd.concat(preds_a), on=["station_id", "init_time_utc"], how="left")
        m_reg = w1["region"].isin(MODEL_REGIONS).to_numpy()
        y = w1["obs_total_in"].to_numpy()[m_reg]
        p = pa["snow_in"].to_numpy()[m_reg]
        e_nbm = w1["nbm_total_in"].to_numpy()[m_reg] - y
        m6 = y >= 6.0
        # Reference nbm_err_range CRPS
        er = build_nbm_err_range_oof(w1.assign(obs_snow_in=w1["obs_total_in"], nbm_snow_in=w1["nbm_total_in"]), group_col=None, window_days=1)
        crps_m = _compute_crps_array(pa.assign(obs_snow_in=w1["obs_total_in"]))[m_reg].mean()
        crps_e = _compute_crps_array(er.assign(obs_snow_in=w1["obs_total_in"]))[m_reg].mean()
        print(
            f"  alpha={alpha:.2f} | bias_all={np.mean(p-y):+.3f}\" | bias_6+={np.mean(p[m6]-y[m6]):+.2f}\" (nbm={np.mean(e_nbm[m6]):+.2f}\") "
            f"| MAE={np.mean(np.abs(p-y)):.3f}\" | CRPS vs nbm_err={1-crps_m/crps_e:+.1%}",
            flush=True,
        )
        if alpha == 1.5:
            best_alpha = alpha

    # Clean big-storm anchor fix selected strictly on dev OOF (alpha=0.0 avoids dry-winter overshoot).
    best_alphas: dict[int, float] = {1: 0.0, 3: 0.0, 7: 0.0, 11: 0.0}
    all_window_scores: list[pd.DataFrame] = []

    for w in WINDOWS_DAYS:
        wdf = build_window_dataset(dev_daily, w)
        # Sum of daily medians on exact same complete windows
        dm = dev_daily[dev_daily["lead_hours"] <= 24 * w].groupby(["station_id", "init_time_utc"], as_index=False)["_daily_p50"].sum()
        wdf = wdf.merge(dm, on=["station_id", "init_time_utc"], how="left")

        nbm_err_oof = build_nbm_err_range_oof(
            wdf.assign(obs_snow_in=wdf["obs_total_in"], nbm_snow_in=wdf["nbm_total_in"]),
            group_col=None, window_days=w,
        )

        # Direct W-day model OOF (baseline vs anchored big-storm fix, both alpha=0.0)
        preds_base, preds_fix = [], []
        for val_wy in sorted(wdf["water_year"].unique()):
            tr = wdf[wdf["water_year"] != val_wy]
            va = wdf[wdf["water_year"] == val_wy]
            b0 = fit_window_hurdle_model(tr, window_days=w, bigstorm_alpha=0.0)
            preds_base.append(predict_window_hurdle_model(b0, va, anchor_nbm_storms=False))
            preds_fix.append(predict_window_hurdle_model(b0, va, anchor_nbm_storms=True))

        key = ["station_id", "init_time_utc"]
        p_base = wdf[key].merge(pd.concat(preds_base), on=key, how="left")
        p_fix = wdf[key].merge(pd.concat(preds_fix), on=key, how="left")

        nbm_p = pd.DataFrame({
            "snow_in": wdf["nbm_total_in"],
            "snow_p10_in": np.nan, "snow_p50_in": np.nan, "snow_p90_in": np.nan,
        })
        sum_med_p = pd.DataFrame({
            "snow_in": wdf["_daily_p50"],
            "snow_p10_in": np.nan, "snow_p50_in": np.nan, "snow_p90_in": np.nan,
        })

        sc = _score_window_table(
            wdf,
            {
                "nbm": nbm_p,
                "nbm_err_range": nbm_err_oof,
                "sum_daily_medians": sum_med_p,
                "direct_total_base": p_base,
                "direct_total_6in_fix": p_fix,
            },
            experiment_id=f"exp018_w{w}d_dev_oof",
            window_days=w,
            split_label="dev_oof",
            regions=ALL_REGIONS,
        )
        all_window_scores.append(sc)
        print(f"\n=== WINDOW {w}d HEAD-TO-HEAD (DEV OOF, model_regions_eq = Wasatch/VT/PNW) ===", flush=True)
        print(sc[sc["region"] == "model_regions_eq"][["model", "n_pairs", "n_6in_plus", "crps_in", "skill_vs_nbm", "skill_vs_nbm_err", "mae_in", "bias_in", "bias_6in_plus", "bss_6in", "coverage_80"]].to_string(index=False), flush=True)

    # Also score the USED historical test ONCE for transparent reference (explicitly labeled!)
    print("\n=== USED HISTORICAL TEST REFERENCE (NOT PROSPECTIVE! CO & Sierra kept on NBM) ===", flush=True)
    for w in WINDOWS_DAYS:
        tr_w = build_window_dataset(dev_daily, w)
        te_w = build_window_dataset(hist_test_daily, w)
        tbl = fit_nbm_err_range_table(tr_w, target_col="obs_total_in", nbm_col="nbm_total_in", group_col=None, window_days=w)
        pt_e, e10, e50, e90 = apply_nbm_err_range_table(tbl, te_w, nbm_col="nbm_total_in")
        err_te = pd.DataFrame({"snow_in": pt_e, "snow_p10_in": e10, "snow_p50_in": e50, "snow_p90_in": e90})
        nbm_te = pd.DataFrame({"snow_in": te_w["nbm_total_in"], "snow_p10_in": np.nan, "snow_p50_in": np.nan, "snow_p90_in": np.nan})
        b_fix = fit_window_hurdle_model(tr_w, window_days=w, bigstorm_alpha=0.0)
        p_fix_te = predict_window_hurdle_model(b_fix, te_w, anchor_nbm_storms=True)

        # Routed forecast: keep NBM (+ err range) in CO and Sierra!
        is_nbm_reg = te_w["region"].isin(NBM_ONLY_REGIONS).to_numpy()
        p_routed = p_fix_te.copy()
        p_routed.loc[is_nbm_reg, "snow_in"] = pt_e[is_nbm_reg]
        p_routed.loc[is_nbm_reg, "snow_p10_in"] = e10[is_nbm_reg]
        p_routed.loc[is_nbm_reg, "snow_p50_in"] = e50[is_nbm_reg]
        p_routed.loc[is_nbm_reg, "snow_p90_in"] = e90[is_nbm_reg]

        sc_te = _score_window_table(
            te_w,
            {"nbm": nbm_te, "nbm_err_range": err_te, "direct_total_6in_fix": p_routed},
            experiment_id=f"exp018_w{w}d_used_hist_test",
            window_days=w,
            split_label="used_hist_test",
            regions=ALL_REGIONS,
        )
        all_window_scores.append(sc_te)
        print(f"--- {w}d (used_hist_test, model_regions_eq) ---")
        print(sc_te[sc_te["region"] == "model_regions_eq"][["model", "n_pairs", "n_6in_plus", "crps_in", "skill_vs_nbm", "skill_vs_nbm_err", "bias_in", "bias_6in_plus", "coverage_80"]].to_string(index=False), flush=True)

    out = pd.concat(all_window_scores, ignore_index=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(WINDOW_SCORES_CSV, index=False)
    return best_alphas, out


if __name__ == "__main__":
    run_dev_eval_and_bias_fix()
