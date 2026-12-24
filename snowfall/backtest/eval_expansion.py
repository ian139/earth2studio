"""Multi-region expansion evaluator: residual-over-NBM hurdle + zero-shot + pooled."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from snowfall.backtest.expand import (
    BATCH1_FORECASTS_DIR,
    BATCH1_SPLITS_JSON,
    BATCH1_STATIONS_PARQUET,
    BATCH1_TRUTH_PARQUET,
    assign_batch_split,
)
from snowfall.backtest.experiments import (
    _feature_columns,
    _hurdle_inv_cdf,
    _package_preds,
)
from snowfall.backtest.pipeline import _rh_from_t_td, _stull_wet_bulb_c, build_pilot_dataset
from snowfall.backtest.report import generate_html_report
from snowfall.backtest.score import (
    LEAD_BUCKETS,
    SCORE_COLUMNS,
    _assign_lead_bucket,
    _compute_crps_array,
    _score_subset,
    git_short_commit,
    upsert_scores_csv,
)


def build_batch_dataset(
    stations_path: Path,
    truth_path: Path,
    splits_path: Path,
    fc_dir: Path,
    terrain_path: Path | None = None,
) -> pd.DataFrame:
    """Build issue-time-causal feature DataFrame for any expansion batch."""
    stations_df = pd.read_parquet(stations_path)
    truth_df = pd.read_parquet(truth_path)
    splits_spec = json.loads(splits_path.read_text(encoding="utf-8"))
    elev_df = pd.read_parquet(fc_dir / "grid_elevations.parquet")

    nbm = pd.read_parquet(fc_dir / "nbm.parquet")
    nbm["init_time_utc"] = pd.to_datetime(nbm["init_time_utc"], utc=True)
    nbm["valid_end_utc"] = pd.to_datetime(nbm["valid_end_utc"], utc=True)
    nbm["lead_hours"] = nbm["lead_hours"].astype(int)

    df = nbm.rename(
        columns={
            "snow_in": "nbm_snow_in",
            "snow_p10_in": "nbm_p10_in",
            "snow_p50_in": "nbm_p50_in",
            "snow_p90_in": "nbm_p90_in",
            "qpf_in": "nbm_qpf_in",
            "t2m_c": "nbm_t2m_c",
            "slr": "nbm_slr",
            "snow_level_ft": "nbm_snow_level_ft",
            "gust_mph": "nbm_gust_mph",
        }
    ).drop(columns=["source"], errors="ignore")

    keys = ["station_id", "init_time_utc", "valid_end_utc"]

    def _join(name: str, col_map: dict[str, str]) -> None:
        nonlocal df
        p = fc_dir / f"{name}.parquet"
        if not p.exists():
            return
        sub = pd.read_parquet(p)
        sub["init_time_utc"] = pd.to_datetime(sub["init_time_utc"], utc=True)
        sub["valid_end_utc"] = pd.to_datetime(sub["valid_end_utc"], utc=True)
        keep = keys + [c for c in col_map if c in sub.columns]
        df = df.merge(
            sub[keep].rename(columns=col_map).drop_duplicates(subset=keys),
            on=keys,
            how="left",
        )

    _join("hrrr", {
        "snow_in": "hrrr_snow_in", "qpf_in": "hrrr_qpf_in", "weasd_in": "hrrr_weasd_in",
        "t2m_c": "hrrr_t2m_c", "d2m_c": "hrrr_d2m_c", "csnow": "hrrr_csnow",
    })
    _join("gfs", {
        "snow_in": "gfs_snow_in", "qpf_in": "gfs_qpf_in", "dweasd_in": "gfs_dweasd_in",
        "csnow": "gfs_csnow", "t2m_c": "gfs_t2m_c", "d2m_c": "gfs_d2m_c", "rh2m": "gfs_rh2m",
        "t850": "gfs_t850_k", "t700": "gfs_t700_k", "rh700": "gfs_rh700",
        "u700": "gfs_u700", "v700": "gfs_v700", "w700": "gfs_w700",
    })
    _join("ifs", {
        "snow_in": "ifs_snow_in", "qpf_in": "ifs_qpf_in", "t2m_c": "ifs_t2m_c",
        "d2m_c": "ifs_d2m_c", "u10m": "ifs_u10m", "v10m": "ifs_v10m",
        "t850": "ifs_t850_k", "t700": "ifs_t700_k", "r700": "ifs_rh700",
        "u700": "ifs_u700", "v700": "ifs_v700", "w700": "ifs_w700",
    })

    st_meta = stations_df[["station_id", "elevation_ft", "lat", "lon"]].merge(
        elev_df[["station_id", "nbm_elev_ft", "hrrr_elev_ft", "gfs_elev_ft", "ifs_elev_ft"]],
        on="station_id",
        how="left",
    )
    if terrain_path is not None and terrain_path.exists():
        st_meta = st_meta.merge(pd.read_parquet(terrain_path), on="station_id", how="left")
    df = df.merge(st_meta, on="station_id", how="left")

    df["dz_nbm_ft"] = df["elevation_ft"] - df["nbm_elev_ft"]
    df["dz_gfs_ft"] = df["elevation_ft"] - df["gfs_elev_ft"]
    df["dz_ifs_ft"] = df["elevation_ft"] - df["ifs_elev_ft"]
    df["elev_minus_sl_ft"] = df["elevation_ft"] - df["nbm_snow_level_ft"]

    rh_hrrr = (
        _rh_from_t_td(df["hrrr_t2m_c"].to_numpy(), df["hrrr_d2m_c"].to_numpy())
        if {"hrrr_t2m_c", "hrrr_d2m_c"}.issubset(df.columns)
        else np.full(len(df), np.nan)
    )
    rh_ifs = (
        _rh_from_t_td(df["ifs_t2m_c"].to_numpy(), df["ifs_d2m_c"].to_numpy())
        if {"ifs_t2m_c", "ifs_d2m_c"}.issubset(df.columns)
        else np.full(len(df), np.nan)
    )
    rh_gfs = df["gfs_rh2m"].to_numpy() if "gfs_rh2m" in df.columns else np.full(len(df), np.nan)
    rh_best = np.where(np.isfinite(rh_hrrr), rh_hrrr, np.where(np.isfinite(rh_ifs), rh_ifs, np.where(np.isfinite(rh_gfs), rh_gfs, 75.0)))
    df["rh2m_best"] = rh_best
    df["t2m_adj_c"] = df["nbm_t2m_c"] - 0.0020 * np.nan_to_num(df["dz_nbm_ft"], nan=0.0)
    df["tw2m_c"] = _stull_wet_bulb_c(df["t2m_adj_c"].to_numpy(), rh_best)
    if "hrrr_t2m_c" in df.columns:
        df["hrrr_tw2m_c"] = _stull_wet_bulb_c(
            df["hrrr_t2m_c"].to_numpy() - 0.0020 * np.nan_to_num(df["dz_nbm_ft"], nan=0.0),
            np.where(np.isfinite(rh_hrrr), rh_hrrr, 75.0),
        )
    if "gfs_t2m_c" in df.columns:
        df["gfs_tw2m_c"] = _stull_wet_bulb_c(
            df["gfs_t2m_c"].to_numpy() - 0.0020 * np.nan_to_num(df["dz_gfs_ft"], nan=0.0),
            np.where(np.isfinite(rh_gfs), rh_gfs, 75.0),
        )

    def _pref(a: str, b: str) -> np.ndarray:
        has_a, has_b = a in df.columns, b in df.columns
        if has_a and has_b:
            return np.where(df[a].notna(), df[a], df[b])
        if has_a:
            return df[a].to_numpy(dtype=np.float64)
        if has_b:
            return df[b].to_numpy(dtype=np.float64)
        return np.full(len(df), np.nan)

    df["t700_c"] = _pref("ifs_t700_k", "gfs_t700_k") - 273.15
    df["t850_c"] = _pref("ifs_t850_k", "gfs_t850_k") - 273.15
    df["rh700"] = _pref("ifs_rh700", "gfs_rh700")
    df["u700"] = _pref("ifs_u700", "gfs_u700")
    df["v700"] = _pref("ifs_v700", "gfs_v700")
    df["w700"] = _pref("ifs_w700", "gfs_w700")
    df["spd700"] = np.hypot(df["u700"], df["v700"])
    df["dgz_flag"] = ((df["t700_c"] >= -18.0) & (df["t700_c"] <= -12.0)).astype(np.float64)
    if {"grad_z_x", "grad_z_y"}.issubset(df.columns):
        df["upslope_700"] = df["u700"] * df["grad_z_x"] + df["v700"] * df["grad_z_y"]
    else:
        df["upslope_700"] = np.nan

    t_eff = np.where(np.isfinite(df["t700_c"]), 0.55 * df["t2m_adj_c"] + 0.45 * (df["t700_c"] + 6.0), df["t2m_adj_c"])
    slr_phys = np.clip(7.0 - 0.85 * t_eff + 2.0 * np.nan_to_num(df["dgz_flag"], nan=0.0), 5.0, 24.0)
    p_snow_tw = 1.0 / (1.0 + np.exp((np.nan_to_num(df["tw2m_c"], nan=0.0) - 0.8) / 0.9))
    oro_dz = np.clip(1.0 + np.nan_to_num(df["dz_nbm_ft"], nan=0.0) / 10000.0, 0.85, 1.25)
    phys_snow = np.maximum(0.0, np.nan_to_num(df["nbm_qpf_in"], nan=0.0) * oro_dz * p_snow_tw * slr_phys)
    gust_arr = np.nan_to_num(df["nbm_gust_mph"].to_numpy(dtype=np.float64), nan=12.0)
    wind_fac = 1.0 - 0.22 * np.clip((gust_arr - 18.0) / 30.0, 0.0, 1.0)
    warm_fac = np.clip((np.nan_to_num(df["t2m_adj_c"].to_numpy(dtype=np.float64), nan=-3.0) + 8.0) / 8.0, 0.25, 1.0)
    depth_fac = np.clip((phys_snow - 4.0) / 14.0, 0.0, 1.0)
    df["phys_snow_in"] = phys_snow
    df["wind_compaction_snow_in"] = phys_snow * wind_fac * (1.0 - 0.16 * warm_fac * depth_fac)
    df["p_snow_tw"] = p_snow_tw
    df["slr_phys"] = slr_phys
    df["dt_850_700"] = df["t850_c"] - df["t700_c"]
    df["nbm_spread_in"] = df["nbm_p90_in"] - df["nbm_p10_in"]
    df["nbm_implied_slr"] = np.where(
        df["nbm_qpf_in"] > 0.02, np.clip(df["nbm_snow_in"] / np.maximum(df["nbm_qpf_in"], 0.02), 0.0, 35.0), np.nan
    )

    snow_cols = [c for c in ("nbm_snow_in", "hrrr_snow_in", "gfs_snow_in", "ifs_snow_in") if c in df.columns]
    qpf_cols = [c for c in ("nbm_qpf_in", "hrrr_qpf_in", "gfs_qpf_in", "ifs_qpf_in") if c in df.columns]
    with np.errstate(all="ignore"):
        df["mm_snow_mean"] = np.nanmean(df[snow_cols].to_numpy(dtype=np.float64), axis=1)
        df["mm_snow_std"] = np.nanstd(df[snow_cols].to_numpy(dtype=np.float64), axis=1)
        df["mm_snow_max"] = np.nanmax(df[snow_cols].to_numpy(dtype=np.float64), axis=1)
        df["mm_qpf_mean"] = np.nanmean(df[qpf_cols].to_numpy(dtype=np.float64), axis=1)
        df["mm_qpf_std"] = np.nanstd(df[qpf_cols].to_numpy(dtype=np.float64), axis=1)
        df["mm_qpf_max"] = np.nanmax(df[qpf_cols].to_numpy(dtype=np.float64), axis=1)
    df["mm_snow_std"] = np.nan_to_num(df["mm_snow_std"], nan=0.0)
    df["mm_qpf_std"] = np.nan_to_num(df["mm_qpf_std"], nan=0.0)

    doy = df["valid_end_utc"].dt.dayofyear.to_numpy(dtype=np.float64)
    df["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)

    truth_df = truth_df.copy()
    truth_df["valid_end_utc"] = pd.to_datetime(truth_df["valid_end_utc"], utc=True)
    truth_df["split"] = assign_batch_split(truth_df, splits_spec)
    df = df.merge(
        truth_df[["station_id", "valid_end_utc", "water_year", "split", "obs_snow_in", "obs_prcp_in", "is_snow_day"]],
        on=["station_id", "valid_end_utc"],
        how="inner",
    )
    df = df[df["split"].isin(["dev", "test"])].reset_index(drop=True)
    return df


def _fit_predict_raw_res_hurdle(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feat_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit hurdle classifier + residual-over-NBM conditional quantiles & mean."""
    ev = eval_df.copy()
    for c in feat_cols:
        if c not in ev.columns:
            ev[c] = np.nan

    X_tr = train_df[feat_cols].to_numpy(dtype=np.float64)
    y_tr = train_df["obs_snow_in"].to_numpy(dtype=np.float64)
    anc_tr = np.nan_to_num(train_df["nbm_snow_in"].to_numpy(dtype=np.float64), nan=0.0)
    X_ev = ev[feat_cols].to_numpy(dtype=np.float64)
    anc_ev = np.nan_to_num(ev["nbm_snow_in"].to_numpy(dtype=np.float64), nan=0.0)

    # Stage A: Hurdle probability P(obs >= 0.1")
    clf = HistGradientBoostingClassifier(
        max_iter=240, max_depth=4, min_samples_leaf=40, learning_rate=0.04,
        l2_regularization=6.0, random_state=42,
    )
    clf.fit(X_tr, (y_tr >= 0.1).astype(int))
    prob_wet = clf.predict_proba(X_ev)[:, 1]

    # Stage B: Conditional residual (obs - nbm_snow_in) on wet days (obs >= 0.1")
    # Extrapolates cleanly for 15-30" Sierra/PNW atmospheric-river storms!
    wet_tr = y_tr >= 0.1
    Xw = X_tr[wet_tr]
    rw = y_tr[wet_tr] - anc_tr[wet_tr]

    q_grid = (0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95)
    cond_q: dict[float, np.ndarray] = {}
    for q in q_grid:
        reg = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=260, max_depth=5,
            min_samples_leaf=25, learning_rate=0.04, l2_regularization=6.0, random_state=42,
        )
        reg.fit(Xw, rw)
        cond_q[q] = np.maximum(0.1, anc_ev + reg.predict(X_ev))

    reg_m = HistGradientBoostingRegressor(
        loss="squared_error", max_iter=260, max_depth=5,
        min_samples_leaf=25, learning_rate=0.04, l2_regularization=6.0, random_state=42,
    )
    reg_m.fit(Xw, rw)
    cond_mean = np.maximum(0.0, anc_ev + reg_m.predict(X_ev))

    p10_h = _hurdle_inv_cdf(prob_wet, cond_q, 0.10)
    p50_h = _hurdle_inv_cdf(prob_wet, cond_q, 0.50)
    p90_h = _hurdle_inv_cdf(prob_wet, cond_q, 0.90)
    # Exact zero-inflation floor: if P(dry) >= 0.10, p10 MUST be 0.0 (eliminates y==0 < p10 bug!).
    p10_h = np.where(prob_wet < 0.90, 0.0, p10_h)
    pt = prob_wet * cond_mean
    return p10_h, p50_h, p90_h, pt


def fit_predict_residual_hurdle(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    *,
    model_name: str,
    target_cov: float = 0.80,
    calibrate_spread: bool = True,
) -> pd.DataFrame:
    """Fit residual-over-NBM hurdle + OOF water-year spread calibration strictly on train_df."""
    feat_cols = _feature_columns(train_df, include_terrain=True)
    p10_r, p50_r, p90_r, pt = _fit_predict_raw_res_hurdle(train_df, eval_df, feat_cols)

    if calibrate_spread and train_df["water_year"].nunique() >= 2:
        # Compute internal OOF predictions on train_df to calibrate per-lead-bucket spread honestly.
        wys = train_df["water_year"].to_numpy(dtype=int)
        y_tr = train_df["obs_snow_in"].to_numpy(dtype=np.float64)
        lh_tr = train_df["lead_hours"].to_numpy(dtype=np.float64)
        oof_p10 = np.zeros(len(train_df))
        oof_p50 = np.zeros(len(train_df))
        oof_p90 = np.zeros(len(train_df))
        for val_wy in sorted(np.unique(wys)):
            m_tr = wys != val_wy
            m_va = wys == val_wy
            a10, a50, a90, _ = _fit_predict_raw_res_hurdle(
                train_df.loc[m_tr], train_df.loc[m_va], feat_cols
            )
            oof_p10[m_va], oof_p50[m_va], oof_p90[m_va] = a10, a50, a90

        lb_tr = np.where(lh_tr <= 72, 0, np.where(lh_tr <= 144, 1, np.where(lh_tr <= 240, 2, 3)))
        lb_ev = np.where(eval_df["lead_hours"].to_numpy() <= 72, 0, np.where(eval_df["lead_hours"].to_numpy() <= 144, 1, np.where(eval_df["lead_hours"].to_numpy() <= 240, 2, 3)))

        p10_cal = p10_r.copy()
        p90_cal = p90_r.copy()
        for lb in (0, 1, 2, 3):
            mt = lb_tr == lb
            mv = lb_ev == lb
            if not np.any(mv):
                continue
            if np.sum(mt) < 80:
                mt = np.ones(len(train_df), dtype=bool)
            best_s, best_err = 1.0, 1e9
            for s in np.linspace(0.40, 1.30, 91):
                lo = np.where(oof_p10[mt] == 0.0, 0.0, np.maximum(0.0, oof_p50[mt] - s * (oof_p50[mt] - oof_p10[mt])))
                hi = np.maximum(oof_p50[mt], oof_p50[mt] + s * (oof_p90[mt] - oof_p50[mt]))
                cov = float(np.mean((y_tr[mt] >= lo) & (y_tr[mt] <= hi)))
                if abs(cov - target_cov) < best_err:
                    best_err = abs(cov - target_cov)
                    best_s = float(s)
            p10_cal[mv] = np.where(p10_r[mv] == 0.0, 0.0, np.maximum(0.0, p50_r[mv] - best_s * (p50_r[mv] - p10_r[mv])))
            p90_cal[mv] = np.maximum(p50_r[mv], p50_r[mv] + best_s * (p90_r[mv] - p50_r[mv]))
        p10_out, p50_out, p90_out = p10_cal, p50_r, p90_cal
    else:
        p10_out, p50_out, p90_out = p10_r, p50_r, p90_r

    return _package_preds(eval_df, model_name, pt, p10_in=p10_out, p50_in=p50_out, p90_in=p90_out)


def score_multi_region(
    eval_df: pd.DataFrame,
    model_preds: dict[str, pd.DataFrame],
    *,
    experiment_id: str,
    regions: list[str],
    splits: tuple[str, ...] = ("dev", "test"),
) -> pd.DataFrame:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rev = git_short_commit()

    nbm_df = eval_df.rename(
        columns={
            "nbm_snow_in": "snow_in", "nbm_p10_in": "snow_p10_in",
            "nbm_p50_in": "snow_p50_in", "nbm_p90_in": "snow_p90_in",
        }
    ).copy()
    nbm_df["source"] = "nbm"
    nbm_df["lead_bucket"] = _assign_lead_bucket(nbm_df["lead_hours"])
    nbm_df["_nbm_crps"] = _compute_crps_array(nbm_df)

    all_models: dict[str, pd.DataFrame] = {"nbm": nbm_df}
    for base_name in ("hrrr", "gfs", "ifs"):
        scol = f"{base_name}_snow_in"
        if scol in eval_df.columns:
            bdf = eval_df[["init_time_utc", "valid_end_utc", "lead_hours", "station_id", "region", "split", "obs_snow_in"]].copy()
            bdf["source"] = base_name
            bdf["snow_in"] = eval_df[scol].to_numpy(dtype=np.float64)
            bdf = bdf[bdf["snow_in"].notna()].copy()
            bdf["lead_bucket"] = _assign_lead_bucket(bdf["lead_hours"])
            all_models[base_name] = bdf

    for mname, mpred in model_preds.items():
        md = mpred.merge(
            eval_df[["station_id", "init_time_utc", "valid_end_utc", "split", "obs_snow_in"]].drop_duplicates(),
            on=["station_id", "init_time_utc", "valid_end_utc"],
            how="inner",
        )
        md["lead_bucket"] = _assign_lead_bucket(md["lead_hours"])
        all_models[mname] = md

    rows: list[dict[str, object]] = []
    for mname, mdf in all_models.items():
        for sp in splits:
            msp = mdf[mdf["split"] == sp]
            nsp = nbm_df[nbm_df["split"] == sp]
            for lb, _, _ in LEAD_BUCKETS:
                mb = msp if lb == "all" else msp[msp["lead_bucket"] == lb]
                nb = nsp if lb == "all" else nsp[nsp["lead_bucket"] == lb]
                if mb.empty or nb.empty:
                    continue
                reg_rows = []
                for rg in regions:
                    sub = mb[mb["region"] == rg]
                    if "_nbm_crps" in sub.columns:
                        sub = sub.drop(columns=["_nbm_crps"])
                    ref = nb[nb["region"] == rg]
                    if sub.empty or ref.empty:
                        continue
                    st = _score_subset(sub, ref, model_name=mname)
                    if not st:
                        continue
                    rec = {
                        "experiment_id": experiment_id, "timestamp_utc": now_utc, "commit": rev,
                        "split": sp, "region": rg, "lead_bucket": lb, "model": mname, **st,
                    }
                    rows.append(rec)
                    reg_rows.append(rec)
                if len(reg_rows) == len(regions):
                    def _mean_c(k: str) -> float | None:
                        vs = [float(r[k]) for r in reg_rows if r.get(k) is not None and np.isfinite(float(r[k]))]
                        return round(float(np.mean(vs)), 4) if vs else None
                    rows.append({
                        "experiment_id": experiment_id, "timestamp_utc": now_utc, "commit": rev,
                        "split": sp, "region": "all_eq", "lead_bucket": lb, "model": mname,
                        "n_pairs": int(sum(int(r["n_pairs"]) for r in reg_rows)),
                        "n_snow_days": int(sum(int(r["n_snow_days"]) for r in reg_rows)),
                        "crps_in": _mean_c("crps_in"), "crps_skill_vs_nbm": _mean_c("crps_skill_vs_nbm"),
                        "crps_skill_ci_lo": _mean_c("crps_skill_ci_lo"), "crps_skill_ci_hi": _mean_c("crps_skill_ci_hi"),
                        "mae_in": _mean_c("mae_in"), "rmse_in": _mean_c("rmse_in"), "bias_in": _mean_c("bias_in"),
                        "snow_day_mae_in": _mean_c("snow_day_mae_in"), "snow_day_bias_in": _mean_c("snow_day_bias_in"),
                        "bss_6in": _mean_c("bss_6in"), "bss_12in": _mean_c("bss_12in"),
                        "coverage_80": _mean_c("coverage_80"), "pit_mean": _mean_c("pit_mean"), "pit_std": _mean_c("pit_std"),
                    })
    out = pd.DataFrame(rows)
    return out[list(SCORE_COLUMNS)] if not out.empty else out


def _print_f24_48(label: str, df_sub: pd.DataFrame, pred_sub: pd.DataFrame, regions: list[str]) -> None:
    print(f"\n{label}:", flush=True)
    tm = df_sub["lead_hours"] <= 48
    sub = df_sub.loc[tm]
    nbm_c = _compute_crps_array(sub.rename(columns={"nbm_snow_in": "snow_in", "nbm_p10_in": "snow_p10_in", "nbm_p50_in": "snow_p50_in", "nbm_p90_in": "snow_p90_in"}))
    p_c = _compute_crps_array(pred_sub.loc[tm].assign(obs_snow_in=sub["obs_snow_in"].to_numpy()))
    p10 = pred_sub.loc[tm, "snow_p10_in"].to_numpy()
    p90 = pred_sub.loc[tm, "snow_p90_in"].to_numpy()
    y = sub["obs_snow_in"].to_numpy()
    for rg in regions:
        m = (sub["region"] == rg).to_numpy()
        cov = float(np.mean((y[m] >= p10[m]) & (y[m] <= p90[m])))
        print(f"  {rg:20s} n={m.sum():4d} | nbm={nbm_c[m].mean():.3f} | model={p_c[m].mean():.3f} ({1 - p_c[m].mean()/nbm_c[m].mean():+.1%}, cov={cov:.1%})", flush=True)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dev_check", "seal_test"], default="dev_check")
    args = parser.parse_args()

    pilot_df = build_pilot_dataset()
    batch1_df = build_batch_dataset(
        BATCH1_STATIONS_PARQUET, BATCH1_TRUTH_PARQUET, BATCH1_SPLITS_JSON, BATCH1_FORECASTS_DIR
    )
    b1_regions = ["colorado_rockies", "sierra_california", "pacific_northwest"]
    all_regions = ["wasatch", "green_mountains", *b1_regions]
    pooled_df = pd.concat([pilot_df, batch1_df], ignore_index=True)
    cols = ["region", "lead_bucket", "n_pairs", "n_snow_days", "crps_in", "crps_skill_vs_nbm", "mae_in", "bias_in", "snow_day_bias_in", "bss_6in", "coverage_80"]

    if args.mode == "dev_check":
        print("\n=== DEV OOF CV CHECK (5 REGIONS, RESIDUAL-OVER-NBM HURDLE, NO TEST!) ===", flush=True)
        dev_df = pooled_df[pooled_df["split"] == "dev"].reset_index(drop=True)
        oof_preds = []
        for val_wy in sorted(dev_df["water_year"].unique()):
            tr = dev_df[dev_df["water_year"] != val_wy]
            va = dev_df[dev_df["water_year"] == val_wy]
            oof_preds.append(fit_predict_residual_hurdle(tr, va, model_name="model_res_hurdle", calibrate_spread=False))
        oof_df = pd.concat(oof_preds, ignore_index=True).merge(
            dev_df[["station_id", "init_time_utc", "valid_end_utc"]], on=["station_id", "init_time_utc", "valid_end_utc"], how="right"
        )
        # Align exact row order
        key = ["station_id", "init_time_utc", "valid_end_utc"]
        oof_df = dev_df[key].merge(oof_df, on=key, how="left")
        sc = score_multi_region(dev_df, {"model_res_hurdle": oof_df}, experiment_id="exp014_dev_res_check", regions=all_regions, splits=("dev",))
        print(sc[(sc["model"] == "model_res_hurdle") & (sc["lead_bucket"].isin(["d1-3", "d4-6", "d7-10", "d11-15", "all"]))][cols].to_string(index=False))
        _print_f24_48("DEV OOF f024-48 PROBABILISTIC NBM ONLY", dev_df, oof_df, all_regions)
        return

    # Seal test evaluation: exp014 zeroshot + exp015 pooled (both residual-over-NBM hurdle)
    print("\n=== exp014_b1_zeroshot_res (pilot dev -> Batch 1 sealed test) ===", flush=True)
    pilot_dev = pilot_df[pilot_df["split"] == "dev"].reset_index(drop=True)
    b1_test = batch1_df[batch1_df["split"] == "test"].reset_index(drop=True)
    zs_pred = fit_predict_residual_hurdle(pilot_dev, b1_test, model_name="model_zs_res", calibrate_spread=True)
    sc_zs = score_multi_region(b1_test, {"model_zs_res": zs_pred}, experiment_id="exp014_b1_zeroshot_res", regions=b1_regions, splits=("test",))
    upsert_scores_csv(sc_zs)
    print(sc_zs[(sc_zs["model"] == "model_zs_res") & (sc_zs["lead_bucket"].isin(["d1-3", "d4-6", "d7-10", "d11-15", "all"]))][cols].to_string(index=False))
    _print_f24_48("ZERO-SHOT f024-48 PROBABILISTIC NBM ONLY (SEALED TEST)", b1_test, zs_pred, b1_regions)

    print("\n=== exp015_b1_pooled_res (5-region dev -> all 5 regions sealed test) ===", flush=True)
    pooled_dev = pooled_df[pooled_df["split"] == "dev"].reset_index(drop=True)
    pooled_test = pooled_df[pooled_df["split"] == "test"].reset_index(drop=True)
    p_pred = fit_predict_residual_hurdle(pooled_dev, pooled_test, model_name="model_pooled_res", calibrate_spread=True)
    sc_p = score_multi_region(pooled_test, {"model_pooled_res": p_pred}, experiment_id="exp015_b1_pooled_res", regions=all_regions, splits=("test",))
    upsert_scores_csv(sc_p)
    generate_html_report(
        stage="Stage 3: Batch 1 Residual-Over-NBM Evaluated",
        next_action="Expand Batch 2 or finalize DONE audit",
        candidate_model="model_pooled_res",
    )
    print(sc_p[(sc_p["model"] == "model_pooled_res") & (sc_p["lead_bucket"].isin(["d1-3", "d4-6", "d7-10", "d11-15", "all"]))][cols].to_string(index=False))
    _print_f24_48("POOLED f024-48 PROBABILISTIC NBM ONLY (SEALED TEST)", pooled_test, p_pred, all_regions)

    print("\nPOOLED HEAD-TO-HEAD CRPS (SEALED TEST, d1-3 & all):")
    for lb in ("d1-3", "all"):
        pv = sc_p[sc_p["lead_bucket"] == lb].pivot_table(index="region", columns="model", values="crps_in").round(4)
        print(f"--- {lb} ---")
        print(pv.to_string())


if __name__ == "__main__":
    main()
