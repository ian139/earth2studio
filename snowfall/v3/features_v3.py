"""Stage 4: Unified 15-region daily & cumulative window feature builder (zero leakage).

Merges:
  - 12Z NBM (WY2023-WY2026, always available at 13:10Z)
  - 12Z HRRR 0-48h (13:50Z)
  - 12Z GFS 1-11d + upper-air T700/RH700/U700/V700/W700/T850 (17:10Z)
  - 12Z GEFS 0.25-deg mean & spread (17:10Z)
  - Static DEM-verified station & model grid elevations (dz_nbm, dz_hrrr, dz_gfs)
  - Derived physics: wet-bulb proxy, DGZ flag, 700hPa AR moisture flux proxy,
    wind-shattering/compaction snow, warm-nose indicator, cross-model spread.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd

from snowfall.backtest.pipeline import _rh_from_t_td, _stull_wet_bulb_c
from snowfall.v3.honest_range import CLIMATE_GROUPS
from snowfall.v3.metrics_v3 import WINDOWS_DAYS
from snowfall.v3.nbm_version_check import build_aligned_daily_nbm
from snowfall.v3.paths import V3_DATA_DIR
from snowfall.v3.splits_v3 import SPLITS_V3_JSON, assign_split_column

# Feature subsets mapped directly to publication readiness times
FEATS_NBM_TERRAIN = [
    "nbm_total_in", "nbm_qpf_total_in", "nbm_max_day_in", "nbm_n_wet_days",
    "nbm_slr_mean", "nbm_snow_level_mean", "nbm_gust_mean", "nbm_gust_max",
    "t2m_adj_mean", "t2m_adj_min", "t2m_adj_max", "elev_minus_sl_mean",
    "phys_nbm_total_in", "wind_comp_total_in",
    "elevation_ft", "dz_nbm_ft", "sin_doy", "cos_doy",
]

FEATS_HRRR = [
    "hrrr_total_in", "hrrr_qpf_total_in", "hrrr_weasd_total_in",
    "hrrr_days_avail", "tw2m_hrrr_mean", "tw2m_hrrr_min",
    "hrrr_csnow_mean", "dz_hrrr_ft",
]

FEATS_GFS = [
    "gfs_total_in", "gfs_qpf_total_in", "gfs_dweasd_total_in", "gfs_csnow_mean",
    "t700_mean", "rh700_mean", "spd700_mean", "w700_mean", "dgz_frac",
    "t850_mean", "warm_nose_frac", "ar_flux_mean", "ar_flux_max",
    "dz_gfs_ft", "mm_nbm_gfs_diff",
]

FEATS_GEFS = [
    "gefs_avg_snow10_total_in", "gefs_spr_snow10_total_in",
    "gefs_avg_qpf_total_in", "gefs_spr_qpf_total_in",
    "gefs_spr_t2m_mean", "gefs_rel_spr",
    "mm_total_std", "mm_nbm_gefs_diff",
]


def build_stage4_daily() -> pd.DataFrame:
    """Build merged daily dataframe for WY2023-WY2026 across all 240 stations."""
    df = build_aligned_daily_nbm()
    # Keep only NBM v4.1+ winters (WY2023-WY2026) consistent with splits_v3
    df = df[df["water_year"].isin([2023, 2024, 2025, 2026])].copy()
    keys = ["station_id", "init_time_utc", "valid_end_utc"]

    # Upgrade grid elevations from grid_elev_15r.parquet (240/240 finite!)
    ge_path = V3_DATA_DIR / "grid_elev_15r.parquet"
    if ge_path.exists():
        ge = pd.read_parquet(ge_path)
        df = df.drop(columns=["nbm_elev_ft", "dz_nbm_ft"], errors="ignore")
        df = df.merge(
            ge[["station_id", "nbm_elev_ft", "hrrr_elev_ft", "gfs_elev_ft"]],
            on="station_id",
            how="left",
        )
        df["dz_nbm_ft"] = df["elevation_ft"] - df["nbm_elev_ft"]
        df["dz_hrrr_ft"] = df["elevation_ft"] - df["hrrr_elev_ft"]
        df["dz_gfs_ft"] = df["elevation_ft"] - df["gfs_elev_ft"]

    # Join HRRR
    hp = V3_DATA_DIR / "hrrr_daily_15r.parquet"
    if hp.exists():
        h = pd.read_parquet(hp)
        h["init_time_utc"] = pd.to_datetime(h["init_time_utc"], utc=True)
        h["valid_end_utc"] = pd.to_datetime(h["valid_end_utc"], utc=True)
        cmap = {
            "snow_in": "hrrr_snow_in", "qpf_in": "hrrr_qpf_in", "weasd_in": "hrrr_weasd_in",
            "t2m_c": "hrrr_t2m_c", "d2m_c": "hrrr_d2m_c", "csnow": "hrrr_csnow",
        }
        keep = keys + [c for c in cmap if c in h.columns]
        df = df.merge(h[keep].rename(columns=cmap).drop_duplicates(subset=keys), on=keys, how="left")

    # Join GFS
    gp = V3_DATA_DIR / "gfs_daily_15r.parquet"
    if gp.exists():
        g = pd.read_parquet(gp)
        g["init_time_utc"] = pd.to_datetime(g["init_time_utc"], utc=True)
        g["valid_end_utc"] = pd.to_datetime(g["valid_end_utc"], utc=True)
        cmap = {
            "snow_in": "gfs_snow_in", "qpf_in": "gfs_qpf_in", "dweasd_in": "gfs_dweasd_in",
            "csnow": "gfs_csnow", "t2m_c": "gfs_t2m_c", "d2m_c": "gfs_d2m_c", "rh2m": "gfs_rh2m",
            "t850": "gfs_t850_k", "t700": "gfs_t700_k", "rh700": "gfs_rh700",
            "u700": "gfs_u700", "v700": "gfs_v700", "w700": "gfs_w700",
        }
        keep = keys + [c for c in cmap if c in g.columns]
        df = df.merge(g[keep].rename(columns=cmap).drop_duplicates(subset=keys), on=keys, how="left")

    # Join GEFS
    ep = V3_DATA_DIR / "gefs_daily_15r.parquet"
    if ep.exists():
        e = pd.read_parquet(ep)
        e["init_time_utc"] = pd.to_datetime(e["init_time_utc"], utc=True)
        e["valid_end_utc"] = pd.to_datetime(e["valid_end_utc"], utc=True)
        keep = keys + [
            c for c in (
                "gefs_avg_qpf_in", "gefs_spr_qpf_in", "gefs_avg_snow10_in",
                "gefs_spr_snow10_in", "gefs_avg_t2m_c", "gefs_spr_t2m_c",
            ) if c in e.columns
        ]
        df = df.merge(e[keep].drop_duplicates(subset=keys), on=keys, how="left")

    # Physics features (strictly issue-time!)
    dz = np.nan_to_num(df["dz_nbm_ft"].to_numpy(dtype=np.float64), nan=0.0)
    df["t2m_adj_c"] = df["nbm_t2m_c"] - 0.0020 * dz
    df["elev_minus_sl_ft"] = df["elevation_ft"] - df["nbm_snow_level_ft"]

    if {"hrrr_t2m_c", "hrrr_d2m_c"}.issubset(df.columns):
        rh_h = _rh_from_t_td(df["hrrr_t2m_c"].to_numpy(dtype=np.float64), df["hrrr_d2m_c"].to_numpy(dtype=np.float64))
        df["tw2m_hrrr_c"] = _stull_wet_bulb_c(df["hrrr_t2m_c"].to_numpy(dtype=np.float64) - 0.0020 * np.nan_to_num(df["dz_hrrr_ft"], nan=0.0), rh_h)
    else:
        df["tw2m_hrrr_c"] = np.nan

    if "gfs_t700_k" in df.columns:
        df["t700_c"] = df["gfs_t700_k"] - 273.15
        df["t850_c"] = df["gfs_t850_k"] - 273.15 if "gfs_t850_k" in df else np.nan
        df["spd700"] = np.hypot(df["gfs_u700"], df["gfs_v700"]) if {"gfs_u700", "gfs_v700"}.issubset(df) else np.nan
        df["dgz_flag"] = ((df["t700_c"] >= -18.0) & (df["t700_c"] <= -12.0)).astype(np.float64)
        # Warm-nose proxy: 850hPa above 0C while surface below 1C (classic Northeast ice/sleet/rain-snow risk)
        df["warm_nose"] = ((df["t850_c"] > 0.0) & (df["t2m_adj_c"] < 1.0)).astype(np.float64)
        # Atmospheric river moisture flux proxy at 700hPa
        df["ar_flux"] = np.nan_to_num(df["gfs_rh700"], nan=0.0) * np.nan_to_num(df["spd700"], nan=0.0) / 100.0
    else:
        for c in ("t700_c", "t850_c", "spd700", "dgz_flag", "warm_nose", "ar_flux"):
            df[c] = np.nan

    # NBM physics snowfall (orographic dz + phase + SLR + wind compaction)
    t_eff = np.where(np.isfinite(df["t700_c"]), 0.55 * df["t2m_adj_c"] + 0.45 * (df["t700_c"] + 6.0), df["t2m_adj_c"])
    slr_phys = np.clip(7.0 - 0.85 * t_eff + 2.0 * np.nan_to_num(df["dgz_flag"], nan=0.0), 5.0, 24.0)
    p_snow = 1.0 / (1.0 + np.exp((np.nan_to_num(df["t2m_adj_c"], nan=-2.0) - 1.0) / 1.0))
    oro = np.clip(1.0 + dz / 10000.0, 0.85, 1.25)
    phys = np.maximum(0.0, np.nan_to_num(df["nbm_qpf_in"], nan=0.0) * oro * p_snow * slr_phys)
    gust = np.nan_to_num(df["nbm_gust_mph"].to_numpy(dtype=np.float64), nan=12.0)
    wind_fac = 1.0 - 0.22 * np.clip((gust - 18.0) / 30.0, 0.0, 1.0)
    warm_fac = np.clip((np.nan_to_num(df["t2m_adj_c"], nan=-3.0) + 8.0) / 8.0, 0.25, 1.0)
    depth_fac = np.clip((phys - 4.0) / 14.0, 0.0, 1.0)
    df["phys_nbm_snow_in"] = phys
    df["wind_comp_snow_in"] = phys * wind_fac * (1.0 - 0.16 * warm_fac * depth_fac)

    doy = df["valid_end_utc"].dt.dayofyear.to_numpy(dtype=np.float64)
    df["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)
    return df


def build_stage4_windows(daily_df: pd.DataFrame, window_days: int) -> pd.DataFrame:
    """Aggregate complete W-day cumulative feature rows + exact site_current baseline."""
    from snowfall.backtest.site_current import build_site_current_windows

    max_lead = 24 * int(window_days)
    sub = daily_df[daily_df["lead_hours"] <= max_lead].copy()
    sub["_wet_nbm"] = (np.nan_to_num(sub["nbm_snow_in"], nan=0.0) >= 0.25).astype(float)
    sub["_hrrr_avail"] = sub["hrrr_snow_in"].notna().astype(float) if "hrrr_snow_in" in sub else 0.0

    # Aggregation map
    agg: dict[str, Any] = {
        "lead_hours": "count",
        "region": "first",
        "water_year": "first",
        "valid_end_utc": "max",
        "nbm_snow_in": "sum",
        "nbm_qpf_in": "sum",
        "obs_snow_in": "sum",
        "_wet_nbm": "sum",
        "nbm_slr": "mean",
        "nbm_snow_level_ft": "mean",
        "elev_minus_sl_ft": "mean",
        "phys_nbm_snow_in": "sum",
        "wind_comp_snow_in": "sum",
        "elevation_ft": "first",
        "dz_nbm_ft": "first",
        "sin_doy": "first",
        "cos_doy": "first",
    }
    for c, fn in (
        ("hrrr_snow_in", "sum"), ("hrrr_qpf_in", "sum"), ("hrrr_weasd_in", "sum"),
        ("_hrrr_avail", "sum"), ("hrrr_csnow", "mean"), ("dz_hrrr_ft", "first"),
        ("gfs_snow_in", "sum"), ("gfs_qpf_in", "sum"), ("gfs_dweasd_in", "sum"),
        ("gfs_csnow", "mean"), ("t700_c", "mean"), ("gfs_rh700", "mean"),
        ("spd700", "mean"), ("gfs_w700", "mean"), ("dgz_flag", "mean"),
        ("t850_c", "mean"), ("warm_nose", "mean"), ("dz_gfs_ft", "first"),
        ("gefs_avg_qpf_in", "sum"), ("gefs_avg_snow10_in", "sum"),
        ("gefs_spr_t2m_c", "mean"),
    ):
        if c in sub.columns:
            agg[c] = fn

    # Sum variances for GEFS spread (conservative quadrature combination)
    for c in ("gefs_spr_qpf_in", "gefs_spr_snow10_in"):
        if c in sub.columns:
            sub[f"_{c}_sq"] = np.nan_to_num(sub[c], nan=0.0) ** 2
            agg[f"_{c}_sq"] = "sum"

    # Multi-stat columns computed separately
    g = sub.groupby(["station_id", "init_time_utc"], sort=False).agg(agg)
    g["nbm_max_day_in"] = sub.groupby(["station_id", "init_time_utc"], sort=False)["nbm_snow_in"].max()
    g["t2m_adj_mean"] = sub.groupby(["station_id", "init_time_utc"], sort=False)["t2m_adj_c"].mean()
    g["t2m_adj_min"] = sub.groupby(["station_id", "init_time_utc"], sort=False)["t2m_adj_c"].min()
    g["t2m_adj_max"] = sub.groupby(["station_id", "init_time_utc"], sort=False)["t2m_adj_c"].max()
    g["nbm_gust_mean"] = sub.groupby(["station_id", "init_time_utc"], sort=False)["nbm_gust_mph"].mean()
    g["nbm_gust_max"] = sub.groupby(["station_id", "init_time_utc"], sort=False)["nbm_gust_mph"].max()
    if "tw2m_hrrr_c" in sub.columns:
        g["tw2m_hrrr_mean"] = sub.groupby(["station_id", "init_time_utc"], sort=False)["tw2m_hrrr_c"].mean()
        g["tw2m_hrrr_min"] = sub.groupby(["station_id", "init_time_utc"], sort=False)["tw2m_hrrr_c"].min()
    if "ar_flux" in sub.columns:
        g["ar_flux_mean"] = sub.groupby(["station_id", "init_time_utc"], sort=False)["ar_flux"].mean()
        g["ar_flux_max"] = sub.groupby(["station_id", "init_time_utc"], sort=False)["ar_flux"].max()
    g = g.reset_index()
    g = g[g["lead_hours"] == int(window_days)].copy()

    rename = {
        "nbm_snow_in": "nbm_total_in",
        "nbm_qpf_in": "nbm_qpf_total_in",
        "obs_snow_in": "obs_total_in",
        "_wet_nbm": "nbm_n_wet_days",
        "nbm_slr": "nbm_slr_mean",
        "nbm_snow_level_ft": "nbm_snow_level_mean",
        "elev_minus_sl_ft": "elev_minus_sl_mean",
        "phys_nbm_snow_in": "phys_nbm_total_in",
        "wind_comp_snow_in": "wind_comp_total_in",
        "hrrr_snow_in": "hrrr_total_in",
        "hrrr_qpf_in": "hrrr_qpf_total_in",
        "hrrr_weasd_in": "hrrr_weasd_total_in",
        "_hrrr_avail": "hrrr_days_avail",
        "hrrr_csnow": "hrrr_csnow_mean",
        "gfs_snow_in": "gfs_total_in",
        "gfs_qpf_in": "gfs_qpf_total_in",
        "gfs_dweasd_in": "gfs_dweasd_total_in",
        "gfs_csnow": "gfs_csnow_mean",
        "t700_c": "t700_mean",
        "gfs_rh700": "rh700_mean",
        "spd700": "spd700_mean",
        "gfs_w700": "w700_mean",
        "dgz_flag": "dgz_frac",
        "t850_c": "t850_mean",
        "warm_nose": "warm_nose_frac",
        "gefs_avg_qpf_in": "gefs_avg_qpf_total_in",
        "gefs_avg_snow10_in": "gefs_avg_snow10_total_in",
        "gefs_spr_t2m_c": "gefs_spr_t2m_mean",
    }
    g = g.rename(columns={k: v for k, v in rename.items() if k in g.columns})
    for c in ("gefs_spr_qpf_in", "gefs_spr_snow10_in"):
        sqc = f"_{c}_sq"
        if sqc in g.columns:
            out_name = c.replace("_in", "_total_in")
            g[out_name] = np.sqrt(np.maximum(0.0, g[sqc].to_numpy(dtype=np.float64)))
            g = g.drop(columns=[sqc])

    if {"nbm_total_in", "gfs_total_in"}.issubset(g.columns):
        g["mm_nbm_gfs_diff"] = g["nbm_total_in"] - g["gfs_total_in"]
    if {"nbm_total_in", "gefs_avg_snow10_total_in"}.issubset(g.columns):
        g["mm_nbm_gefs_diff"] = g["nbm_total_in"] - g["gefs_avg_snow10_total_in"]
    if {"gefs_spr_snow10_total_in", "gefs_avg_snow10_total_in"}.issubset(g.columns):
        g["gefs_rel_spr"] = g["gefs_spr_snow10_total_in"] / np.maximum(0.5 * math.sqrt(window_days), g["gefs_avg_snow10_total_in"])
    tcols = [c for c in ("nbm_total_in", "gfs_total_in", "gefs_avg_snow10_total_in") if c in g.columns]
    if tcols:
        mat = g[tcols].to_numpy(dtype=np.float64)
        with np.errstate(all="ignore"):
            g["mm_total_std"] = np.nan_to_num(np.nanstd(mat, axis=1), nan=0.0)

    g["window_days"] = int(window_days)
    g["climate_group"] = g["region"].map(CLIMATE_GROUPS)

    # Exact site_current baseline
    sc = build_site_current_windows(daily_df, window_days).rename(
        columns={
            "snow_in": "site_snow_in",
            "snow_p10_in": "site_p10_in",
            "snow_p50_in": "site_p50_in",
            "snow_p90_in": "site_p90_in",
        }
    )
    g = g.merge(sc, on=["station_id", "init_time_utc"], how="left")
    splits = json.loads(SPLITS_V3_JSON.read_text(encoding="utf-8"))
    g["split"] = assign_split_column(g, splits)
    return g.reset_index(drop=True)
