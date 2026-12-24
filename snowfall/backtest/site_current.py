"""Current live-site forecast and uncertainty range baseline (site_current).

Replicates the production formula from:
  - snowfall/conus/nbm_ingest.py:664-722 (native f024-f048 quantiles, synthetic
    sigma_rel_base * sqrt(lead_hours / 54.0) beyond f048, rho=0.75 accumulation)
  - snowfall/conus/resorts.py:139-160 (_elevation_scale with mid_ft = station elev)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_Z90 = 1.28155
_SPREAD_TO_SIGMA = 2.5631  # 2 * 1.28155
_RHO = 0.75
_SIGMA_REL_FALLBACK = 0.35


def _sigma_rel_by_init(sub: pd.DataFrame) -> pd.Series:
    """Compute per-init_time_utc relative spread from wet native f024-f048 rows."""
    p50_raw = sub["nbm_p50_in"].to_numpy(dtype=np.float64) if "nbm_p50_in" in sub.columns else np.full(len(sub), np.nan)
    snow_raw = sub["nbm_snow_in"].to_numpy(dtype=np.float64)
    p10_raw = sub["nbm_p10_in"].to_numpy(dtype=np.float64) if "nbm_p10_in" in sub.columns else np.full(len(sub), np.nan)
    p90_raw = sub["nbm_p90_in"].to_numpy(dtype=np.float64) if "nbm_p90_in" in sub.columns else np.full(len(sub), np.nan)
    leads = sub["lead_hours"].to_numpy(dtype=np.float64)

    p50_base = np.where(np.isfinite(p50_raw), p50_raw, snow_raw)
    valid = (
        (leads <= 48.0)
        & np.isfinite(p50_base)
        & (p50_base > 0.25)
        & np.isfinite(p10_raw)
        & np.isfinite(p90_raw)
        & (p90_raw > p10_raw)
    )
    inits = sub["init_time_utc"].to_numpy()
    unique_inits = pd.unique(sub["init_time_utc"])
    out: dict[object, float] = {}
    if np.any(valid):
        rel_vals = ((p90_raw[valid] - p10_raw[valid]) / _SPREAD_TO_SIGMA) / p50_base[valid]
        tmp = pd.DataFrame({"init_time_utc": inits[valid], "rel": rel_vals})
        med = tmp.groupby("init_time_utc", sort=False)["rel"].median()
        for k, v in med.items():
            out[k] = float(np.clip(v, 0.15, 0.85)) if np.isfinite(v) else _SIGMA_REL_FALLBACK
    for k in unique_inits:
        if k not in out:
            out[k] = _SIGMA_REL_FALLBACK
    return pd.Series(out, name="sigma_rel_base")


def build_site_current_windows(
    daily_df: pd.DataFrame,
    window_days: int,
) -> pd.DataFrame:
    """Return site_current (station_id, init_time_utc, snow_in, snow_p10_in, snow_p50_in, snow_p90_in)."""
    cols = ["station_id", "init_time_utc", "snow_in", "snow_p10_in", "snow_p50_in", "snow_p90_in"]
    if daily_df.empty:
        return pd.DataFrame(columns=cols)

    max_lead = 24 * int(window_days)
    sub = daily_df[daily_df["lead_hours"] <= max_lead].copy()
    if sub.empty:
        return pd.DataFrame(columns=cols)

    # Map sigma_rel_base per init_time_utc strictly from native f024-f048 rows of the cycle.
    sig_map = _sigma_rel_by_init(sub)
    sigma_rel_base = sub["init_time_utc"].map(sig_map).fillna(_SIGMA_REL_FALLBACK).to_numpy(dtype=np.float64)

    leads = sub["lead_hours"].to_numpy(dtype=np.float64)
    snow_raw = np.maximum(0.0, np.nan_to_num(sub["nbm_snow_in"].to_numpy(dtype=np.float64), nan=0.0))
    p10_raw = sub["nbm_p10_in"].to_numpy(dtype=np.float64) if "nbm_p10_in" in sub.columns else np.full(len(sub), np.nan)
    p50_raw = sub["nbm_p50_in"].to_numpy(dtype=np.float64) if "nbm_p50_in" in sub.columns else np.full(len(sub), np.nan)
    p90_raw = sub["nbm_p90_in"].to_numpy(dtype=np.float64) if "nbm_p90_in" in sub.columns else np.full(len(sub), np.nan)

    has_native = (
        (leads <= 48.0)
        & np.isfinite(p10_raw)
        & np.isfinite(p50_raw)
        & np.isfinite(p90_raw)
    )

    rel = np.minimum(0.85, sigma_rel_base * np.sqrt(np.maximum(0.0, leads) / 54.0))
    syn_p50 = snow_raw
    syn_p10 = np.maximum(0.0, syn_p50 * np.maximum(0.0, 1.0 - _Z90 * rel))
    syn_p90 = syn_p50 * (1.0 + _Z90 * rel)

    p50 = np.where(has_native, np.maximum(0.0, np.nan_to_num(p50_raw, nan=0.0)), syn_p50)
    p90 = np.where(has_native, np.maximum(p50, np.nan_to_num(p90_raw, nan=0.0)), syn_p90)
    p10 = np.where(has_native, np.clip(np.nan_to_num(p10_raw, nan=0.0), 0.0, p50), syn_p10)

    # Apply resorts.py::_elevation_scale at station elevation (mid_ft = elevation_ft -> orographic = 1.0).
    elev = sub["elevation_ft"].to_numpy(dtype=np.float64) if "elevation_ft" in sub.columns else np.full(len(sub), np.nan)
    sl = sub["nbm_snow_level_ft"].to_numpy(dtype=np.float64) if "nbm_snow_level_ft" in sub.columns else np.full(len(sub), np.nan)
    below_sl = np.where(
        np.isfinite(sl) & np.isfinite(elev) & (elev < sl),
        np.clip(0.5 + (elev - sl) / 2000.0, 0.1, 1.0),
        1.0,
    )
    p10 = p10 * below_sl
    p50 = p50 * below_sl
    p90 = p90 * below_sl
    p10 = np.clip(p10, 0.0, p50)
    p90 = np.maximum(p90, p50)

    step_sigma = np.maximum(0.0, (p90 - p10) / _SPREAD_TO_SIGMA)
    sub["_p50"] = p50
    sub["_s1"] = step_sigma
    sub["_s2"] = step_sigma * step_sigma

    agg = sub.groupby(["station_id", "init_time_utc"], sort=False).agg(
        _n=("lead_hours", "count"),
        _w50=("_p50", "sum"),
        _sum_s=("_s1", "sum"),
        _sum_s2=("_s2", "sum"),
    ).reset_index()

    agg = agg[agg["_n"] == int(window_days)].copy()
    if agg.empty:
        return pd.DataFrame(columns=cols)

    w50 = np.maximum(0.0, agg["_w50"].to_numpy(dtype=np.float64))
    s1 = agg["_sum_s"].to_numpy(dtype=np.float64)
    s2 = agg["_sum_s2"].to_numpy(dtype=np.float64)
    cum_sigma = np.sqrt(_RHO * s1 * s1 + (1.0 - _RHO) * s2)

    w10 = np.where(w50 > 0.0, np.maximum(0.0, w50 - _Z90 * cum_sigma), 0.0)
    w90 = np.where(w50 > 0.0, w50 + _Z90 * cum_sigma, 0.0)
    w10 = np.clip(w10, 0.0, w50)
    w90 = np.maximum(w90, w50)

    return pd.DataFrame(
        {
            "station_id": agg["station_id"].to_numpy(),
            "init_time_utc": agg["init_time_utc"].to_numpy(),
            "snow_in": w50,
            "snow_p10_in": w10,
            "snow_p50_in": w50,
            "snow_p90_in": w90,
        }
    )
