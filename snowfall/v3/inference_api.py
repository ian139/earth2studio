"""Single-function portable inference API for frozen snowfall model v3.

NOT integrated into production (`snowfall/conus/`, `snowfall/serve/`, or `../ski-tracker`).
Call `predict_resorts_v3(nbm_daily_df, resorts_df, model_path=..., extra_models=...)`
to get calibrated, strictly monotonic 1, 3, 7, and 11-day snowfall totals
(`snow_in`, `snow_p10_in`, `snow_p50_in`, `snow_p90_in`) for all 391 resorts.

Failure behaviour:
  - Missing/corrupt `model_path` -> falls back cleanly to `site_current`.
  - Missing/empty `extra_models` for a Stage 4 ML region -> falls back cleanly
    to Stage 3 `eb_rel_k60` (NBM-only, ready at 13:10 UTC).
  - Always enforces `1d <= 3d <= 7d <= 11d` and `0 <= P10 <= P50 <= P90`.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd

from snowfall.backtest.site_current import build_site_current_windows
from snowfall.backtest.windows import (
    count_window_monotonicity_violations,
    enforce_window_monotonicity,
)
from snowfall.v3.honest_range import CLIMATE_GROUPS, apply_honest_range_table
from snowfall.v3.metrics_v3 import WINDOWS_DAYS

logger = logging.getLogger(__name__)


def _normalize_inputs(
    nbm_daily_df: pd.DataFrame,
    resorts_df: pd.DataFrame,
) -> pd.DataFrame:
    """Normalize column names so both station_id and resort_slug callers work seamlessly."""
    nb = nbm_daily_df.copy()
    if "station_id" not in nb.columns and "resort_slug" in nb.columns:
        nb = nb.rename(columns={"resort_slug": "station_id"})
    rename_nb = {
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
    for src, dst in rename_nb.items():
        if src in nb.columns and dst not in nb.columns:
            nb = nb.rename(columns={src: dst})
    nb["init_time_utc"] = pd.to_datetime(nb["init_time_utc"], utc=True)
    nb["lead_hours"] = nb["lead_hours"].astype(int)
    if "valid_end_utc" in nb.columns:
        nb["valid_end_utc"] = pd.to_datetime(nb["valid_end_utc"], utc=True)
    else:
        nb["valid_end_utc"] = nb["init_time_utc"] + pd.to_timedelta(nb["lead_hours"], unit="h")

    rs = resorts_df.copy()
    if "station_id" not in rs.columns and "resort_slug" in rs.columns:
        rs = rs.rename(columns={"resort_slug": "station_id"})
    elif "station_id" not in rs.columns and "slug" in rs.columns:
        rs = rs.rename(columns={"slug": "station_id"})
    if "elevation_ft" not in rs.columns and "mid_ft" in rs.columns:
        rs = rs.rename(columns={"mid_ft": "elevation_ft"})

    meta_cols = [c for c in ("station_id", "region", "elevation_ft", "nbm_elev_ft") if c in rs.columns]
    for mc in meta_cols:
        if mc != "station_id" and mc in nb.columns:
            nb = nb.drop(columns=[mc])
    df = nb.merge(rs[meta_cols].drop_duplicates(subset=["station_id"]), on="station_id", how="inner")
    if "nbm_elev_ft" not in df.columns:
        df["nbm_elev_ft"] = df["elevation_ft"]
    df["dz_nbm_ft"] = df["elevation_ft"].astype(float) - df["nbm_elev_ft"].astype(float)
    for col, default in (
        ("nbm_qpf_in", 0.0),
        ("nbm_t2m_c", -2.0),
        ("nbm_slr", 10.0),
        ("nbm_snow_level_ft", np.nan),
        ("nbm_gust_mph", 10.0),
        ("nbm_p10_in", np.nan),
        ("nbm_p50_in", np.nan),
        ("nbm_p90_in", np.nan),
    ):
        if col not in df.columns:
            df[col] = default
    return df


def _fallback_site_current(df: pd.DataFrame, reason: str) -> pd.DataFrame:
    logger.warning("predict_resorts_v3 falling back to site_current: %s", reason)
    parts = []
    for w in WINDOWS_DAYS:
        sc = build_site_current_windows(df, w)
        if sc.empty:
            continue
        reg_map = df[["station_id", "region"]].drop_duplicates("station_id")
        sc = sc.merge(reg_map, on="station_id", how="left")
        sc["window_days"] = int(w)
        sc["routed_model"] = "site_current_fallback"
        sc["fallback_reason"] = reason
        parts.append(sc)
    if not parts:
        return pd.DataFrame()
    out = enforce_window_monotonicity(pd.concat(parts, ignore_index=True))
    return out


def _build_nbm_window_features(df: pd.DataFrame, w: int) -> pd.DataFrame:
    sub = df[df["lead_hours"] <= 24 * int(w)].copy()
    sub["_wet_nbm"] = (np.nan_to_num(sub["nbm_snow_in"], nan=0.0) >= 0.25).astype(float)
    dz = np.nan_to_num(sub["dz_nbm_ft"].to_numpy(dtype=np.float64), nan=0.0)
    sub["t2m_adj_c"] = sub["nbm_t2m_c"] - 0.0020 * dz
    sub["elev_minus_sl_ft"] = sub["elevation_ft"] - sub["nbm_snow_level_ft"]
    slr_phys = np.clip(7.0 - 0.85 * sub["t2m_adj_c"].to_numpy(dtype=np.float64), 5.0, 24.0)
    p_snow = 1.0 / (1.0 + np.exp((np.nan_to_num(sub["t2m_adj_c"], nan=-2.0) - 1.0) / 1.0))
    oro = np.clip(1.0 + dz / 10000.0, 0.85, 1.25)
    phys = np.maximum(0.0, np.nan_to_num(sub["nbm_qpf_in"], nan=0.0) * oro * p_snow * slr_phys)
    gust = np.nan_to_num(sub["nbm_gust_mph"].to_numpy(dtype=np.float64), nan=12.0)
    wind_fac = 1.0 - 0.22 * np.clip((gust - 18.0) / 30.0, 0.0, 1.0)
    warm_fac = np.clip((np.nan_to_num(sub["t2m_adj_c"], nan=-3.0) + 8.0) / 8.0, 0.25, 1.0)
    depth_fac = np.clip((phys - 4.0) / 14.0, 0.0, 1.0)
    sub["phys_nbm_snow_in"] = phys
    sub["wind_comp_snow_in"] = phys * wind_fac * (1.0 - 0.16 * warm_fac * depth_fac)
    doy = sub["valid_end_utc"].dt.dayofyear.to_numpy(dtype=np.float64)
    sub["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    sub["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)

    g = sub.groupby(["station_id", "init_time_utc"], sort=False).agg(
        _n=("lead_hours", "count"),
        region=("region", "first"),
        valid_end_utc=("valid_end_utc", "max"),
        nbm_total_in=("nbm_snow_in", "sum"),
        nbm_qpf_total_in=("nbm_qpf_in", "sum"),
        nbm_n_wet_days=("_wet_nbm", "sum"),
        nbm_slr_mean=("nbm_slr", "mean"),
        nbm_snow_level_mean=("nbm_snow_level_ft", "mean"),
        elev_minus_sl_mean=("elev_minus_sl_ft", "mean"),
        phys_nbm_total_in=("phys_nbm_snow_in", "sum"),
        wind_comp_total_in=("wind_comp_snow_in", "sum"),
        elevation_ft=("elevation_ft", "first"),
        dz_nbm_ft=("dz_nbm_ft", "first"),
        sin_doy=("sin_doy", "first"),
        cos_doy=("cos_doy", "first"),
    )
    g["nbm_max_day_in"] = sub.groupby(["station_id", "init_time_utc"], sort=False)["nbm_snow_in"].max()
    g["t2m_adj_mean"] = sub.groupby(["station_id", "init_time_utc"], sort=False)["t2m_adj_c"].mean()
    g["t2m_adj_min"] = sub.groupby(["station_id", "init_time_utc"], sort=False)["t2m_adj_c"].min()
    g["t2m_adj_max"] = sub.groupby(["station_id", "init_time_utc"], sort=False)["t2m_adj_c"].max()
    g["nbm_gust_mean"] = sub.groupby(["station_id", "init_time_utc"], sort=False)["nbm_gust_mph"].mean()
    g["nbm_gust_max"] = sub.groupby(["station_id", "init_time_utc"], sort=False)["nbm_gust_mph"].max()
    g = g.reset_index()
    g = g[g["_n"] == int(w)].drop(columns=["_n"]).copy()
    g["window_days"] = int(w)
    g["climate_group"] = g["region"].map(CLIMATE_GROUPS).fillna("eastern_low")
    return g.reset_index(drop=True)


def _needs_extra_models(model_name: str) -> bool:
    return any(k in model_name for k in ("hrrr", "gfs", "gefs", "emos", "blend"))


def predict_resorts_v3(
    nbm_daily_df: pd.DataFrame,
    resorts_df: pd.DataFrame,
    *,
    model_path: str | Path,
    extra_models: Mapping[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Predict calibrated, strictly monotonic 1, 3, 7, and 11-day totals for all resorts.

    Parameters
    ----------
    nbm_daily_df : pd.DataFrame
        Daily 24h NBM rows (lead_hours = 24..264) for one or more 12Z cycles.
    resorts_df : pd.DataFrame
        Resort catalog (`slug`/`station_id`, `region`, `mid_ft`/`elevation_ft`,
        optional `nbm_elev_ft`).
    model_path : str | Path
        Path to `frozen_model_v3.joblib`.
    extra_models : Mapping[str, pd.DataFrame] | None
        Optional pre-aggregated window feature columns keyed by window_days or model name
        (`hrrr`, `gfs`, `gefs`) for Stage 4 ML regions. If omitted, ML regions cleanly
        fall back to Stage 3 `eb_rel_k60` (NBM-only).

    Returns
    -------
    pd.DataFrame
        One row per `(station_id, init_time_utc, window_days)` with columns
        `snow_in`, `snow_p10_in`, `snow_p50_in`, `snow_p90_in`, `routed_model`,
        and `fallback_reason`. Guaranteed `1d <= 3d <= 7d <= 11d` and
        `0 <= snow_p10_in <= snow_p50_in <= snow_p90_in`.
    """
    df = _normalize_inputs(nbm_daily_df, resorts_df)
    if df.empty:
        return pd.DataFrame()

    mpath = Path(model_path)
    if not mpath.exists():
        return _fallback_site_current(df, f"model_missing:{mpath.name}")
    try:
        payload = joblib.load(mpath)
        routing: dict[str, str] = payload["routing"]
        s3_tables: dict[int, dict[str, Any]] = payload["s3_tables"]
        ml_bundles: dict[str, dict[int, Any]] = payload.get("ml_bundles", {})
    except Exception as exc:
        return _fallback_site_current(df, f"model_load_error:{type(exc).__name__}")

    grp_names = sorted(set(CLIMATE_GROUPS.values()))
    grp_id = {g: float(i) for i, g in enumerate(grp_names)}
    reg_names = sorted(CLIMATE_GROUPS.keys())
    reg_id = {r: float(i) for i, r in enumerate(reg_names)}

    has_extra = bool(extra_models)
    window_parts = []
    for w in WINDOWS_DAYS:
        wdf = _build_nbm_window_features(df, w)
        if wdf.empty:
            continue
        wdf["climate_group_id"] = wdf["climate_group"].map(grp_id).fillna(0.0)
        wdf["region_id"] = wdf["region"].map(reg_id).fillna(0.0)

        # Merge optional pre-computed extra predictor frame for window w
        if has_extra and extra_models is not None and f"w{w}" in extra_models:
            ex = extra_models[f"w{w}"]
            add_cols = [c for c in ex.columns if c not in wdf.columns or c in ("station_id", "init_time_utc")]
            if len(add_cols) > 2:
                wdf = wdf.merge(ex[add_cols].drop_duplicates(subset=["station_id", "init_time_utc"]), on=["station_id", "init_time_utc"], how="left")

        # Always compute Stage 3 NBM-only baseline (fast vector lookup, ~1ms for 391 resorts)
        s3_p = apply_honest_range_table(s3_tables[w], wdf)
        s3_p["routed_model"] = "s3_eb_rel_k60"
        s3_p["fallback_reason"] = ""

        # Apply any Stage 4 ML model routed for a region (if extra_models supplied when needed)
        from snowfall.v3.model_v3 import _blend_preds, _predict_emos_group, _predict_hurdle_gbdt, _tail_ratio_shift

        for rg in sorted(wdf["region"].unique()):
            target_m = routing.get(str(rg), "s3_eb_rel_k60")
            if target_m == "s3_eb_rel_k60":
                continue
            mask = (wdf["region"] == rg).to_numpy()
            if not np.any(mask):
                continue
            if _needs_extra_models(target_m) and not has_extra:
                s3_p.loc[mask, "routed_model"] = "s3_eb_rel_k60_fallback"
                s3_p.loc[mask, "fallback_reason"] = "missing_extra_models"
                continue
            try:
                sub = wdf.loc[mask].reset_index(drop=True)
                if target_m in ml_bundles and w in ml_bundles[target_m]:
                    b = ml_bundles[target_m][w]
                    mp = _predict_emos_group(b, sub) if b.get("kind") == "emos_gefs" else _predict_hurdle_gbdt(b, sub)
                elif target_m in ("h6_blend_tree_emos_s3", "h7_blend_tail_fix"):
                    p_h4 = _predict_hurdle_gbdt(ml_bundles["h4_nbm_hrrr_gfs_gefs"][w], sub)
                    p_em = _predict_emos_group(ml_bundles["h5_emos_gefs"][w], sub)
                    p_s3 = s3_p.loc[mask].reset_index(drop=True)
                    mp = _blend_preds([p_h4, p_em, p_s3], [0.55, 0.20, 0.25])
                    if target_m == "h7_blend_tail_fix":
                        mp = _tail_ratio_shift(mp, sub, thr=3.0 * math.sqrt(w), w_nbm=0.35)
                else:
                    raise KeyError(f"Unknown model {target_m}")
                for col in ("snow_in", "snow_p10_in", "snow_p50_in", "snow_p90_in"):
                    s3_p.loc[mask, col] = mp[col].to_numpy(dtype=np.float64)
                s3_p.loc[mask, "routed_model"] = target_m
            except Exception as exc:
                s3_p.loc[mask, "routed_model"] = "s3_eb_rel_k60_fallback"
                s3_p.loc[mask, "fallback_reason"] = f"ml_error:{type(exc).__name__}"

        window_parts.append(s3_p)

    if not window_parts:
        return _fallback_site_current(df, "no_complete_windows")

    out = enforce_window_monotonicity(pd.concat(window_parts, ignore_index=True))
    viols = count_window_monotonicity_violations(out)
    if viols != 0:
        raise RuntimeError(f"predict_resorts_v3 monotonicity violation count={viols}")
    return out
