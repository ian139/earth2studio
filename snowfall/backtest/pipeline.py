"""Issue-time-causal feature dataset builder for pilot hillclimb experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd

from snowfall.backtest.backfill import FORECASTS_DIR, STATIC_ELEV_PARQUET
from snowfall.backtest.splits import assign_split
from snowfall.backtest.truth import load_truth


def _stull_wet_bulb_c(t_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Stull (2011) wet-bulb temperature approximation in deg C (valid -20..50C, 5..99% RH)."""
    t = np.asarray(t_c, dtype=np.float64)
    rh = np.clip(np.asarray(rh_pct, dtype=np.float64), 5.0, 100.0)
    tw = (
        t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(t + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * np.power(rh, 1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )
    return tw


def _rh_from_t_td(t_c: np.ndarray, td_c: np.ndarray) -> np.ndarray:
    """Magnus formula relative humidity (%) from temperature and dewpoint (C)."""
    a, b = 17.625, 243.04
    num = np.exp(a * td_c / (b + td_c))
    den = np.exp(a * t_c / (b + t_c))
    return np.clip(100.0 * num / np.maximum(den, 1e-12), 1.0, 100.0)


def build_pilot_dataset() -> pd.DataFrame:
    """Join NBM grid with HRRR, GFS, IFS, grid elevations, derived physics, and truth/split.

    All predictor columns are strictly issue-time-causal. Truth and split columns
    are attached for evaluation/OOF splitting; never leak test rows into fitting.
    """
    stations_df, truth_df = load_truth()
    elev_df = pd.read_parquet(STATIC_ELEV_PARQUET)

    nbm = pd.read_parquet(FORECASTS_DIR / "nbm.parquet")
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

    # Join HRRR (d1-2)
    hrrr_path = FORECASTS_DIR / "hrrr.parquet"
    if hrrr_path.exists():
        hrrr = pd.read_parquet(hrrr_path)
        hrrr["init_time_utc"] = pd.to_datetime(hrrr["init_time_utc"], utc=True)
        hrrr["valid_end_utc"] = pd.to_datetime(hrrr["valid_end_utc"], utc=True)
        hrrr_cols = {
            "snow_in": "hrrr_snow_in",
            "qpf_in": "hrrr_qpf_in",
            "weasd_in": "hrrr_weasd_in",
            "t2m_c": "hrrr_t2m_c",
            "d2m_c": "hrrr_d2m_c",
            "csnow": "hrrr_csnow",
        }
        keep = keys + [c for c in hrrr_cols if c in hrrr.columns]
        df = df.merge(
            hrrr[keep].rename(columns=hrrr_cols).drop_duplicates(subset=keys),
            on=keys,
            how="left",
        )

    # Join GFS (d1-15)
    gfs_path = FORECASTS_DIR / "gfs.parquet"
    if gfs_path.exists():
        gfs = pd.read_parquet(gfs_path)
        gfs["init_time_utc"] = pd.to_datetime(gfs["init_time_utc"], utc=True)
        gfs["valid_end_utc"] = pd.to_datetime(gfs["valid_end_utc"], utc=True)
        gfs_map = {
            "snow_in": "gfs_snow_in",
            "qpf_in": "gfs_qpf_in",
            "dweasd_in": "gfs_dweasd_in",
            "csnow": "gfs_csnow",
            "t2m_c": "gfs_t2m_c",
            "d2m_c": "gfs_d2m_c",
            "rh2m": "gfs_rh2m",
            "t850": "gfs_t850_k",
            "t700": "gfs_t700_k",
            "rh700": "gfs_rh700",
            "u700": "gfs_u700",
            "v700": "gfs_v700",
            "w700": "gfs_w700",
        }
        keep = keys + [c for c in gfs_map if c in gfs.columns]
        df = df.merge(
            gfs[keep].rename(columns=gfs_map).drop_duplicates(subset=keys),
            on=keys,
            how="left",
        )

    # Join IFS (d1-11, starts 2024-02-29)
    ifs_path = FORECASTS_DIR / "ifs.parquet"
    if ifs_path.exists():
        ifs = pd.read_parquet(ifs_path)
        ifs["init_time_utc"] = pd.to_datetime(ifs["init_time_utc"], utc=True)
        ifs["valid_end_utc"] = pd.to_datetime(ifs["valid_end_utc"], utc=True)
        ifs_map = {
            "snow_in": "ifs_snow_in",
            "qpf_in": "ifs_qpf_in",
            "t2m_c": "ifs_t2m_c",
            "d2m_c": "ifs_d2m_c",
            "u10m": "ifs_u10m",
            "v10m": "ifs_v10m",
            "t850": "ifs_t850_k",
            "t700": "ifs_t700_k",
            "r700": "ifs_rh700",
            "u700": "ifs_u700",
            "v700": "ifs_v700",
            "w700": "ifs_w700",
        }
        keep = keys + [c for c in ifs_map if c in ifs.columns]
        df = df.merge(
            ifs[keep].rename(columns=ifs_map).drop_duplicates(subset=keys),
            on=keys,
            how="left",
        )

    # Static station & grid elevation metadata (NO station_id/lat/lon used in ML features!)
    st_meta = stations_df[["station_id", "elevation_ft", "lat", "lon"]].merge(
        elev_df[["station_id", "nbm_elev_ft", "hrrr_elev_ft", "gfs_elev_ft", "ifs_elev_ft"]],
        on="station_id",
        how="left",
    )
    terrain_path = FORECASTS_DIR.parent / "pilot_terrain.parquet"
    if terrain_path.exists():
        terr = pd.read_parquet(terrain_path)
        st_meta = st_meta.merge(terr, on="station_id", how="left")
    df = df.merge(st_meta, on="station_id", how="left")

    # Elevation gaps relative to each source's actual grid cell
    df["dz_nbm_ft"] = df["elevation_ft"] - df["nbm_elev_ft"]
    df["dz_gfs_ft"] = df["elevation_ft"] - df["gfs_elev_ft"]
    df["dz_ifs_ft"] = df["elevation_ft"] - df["ifs_elev_ft"]
    df["elev_minus_sl_ft"] = df["elevation_ft"] - df["nbm_snow_level_ft"]

    # Best-available surface RH and wet-bulb temperature (prefer HRRR -> IFS -> GFS -> NBM fallback)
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

    # NBM temperature adjusted to station elevation via moist lapse (~2.0 C / 1000 ft)
    df["t2m_adj_c"] = df["nbm_t2m_c"] - 0.0020 * np.nan_to_num(df["dz_nbm_ft"], nan=0.0)
    df["tw2m_c"] = _stull_wet_bulb_c(df["t2m_adj_c"].to_numpy(), rh_best)
    # Also GFS/HRRR wet-bulb temperatures adjusted to station elev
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

    # Upper-air DGZ and 700 hPa wind features (prefer IFS -> GFS)
    t700_k = np.where(
        df["ifs_t700_k"].notna() if "ifs_t700_k" in df else False,
        df.get("ifs_t700_k", np.nan),
        df.get("gfs_t700_k", np.nan),
    )
    t850_k = np.where(
        df["ifs_t850_k"].notna() if "ifs_t850_k" in df else False,
        df.get("ifs_t850_k", np.nan),
        df.get("gfs_t850_k", np.nan),
    )
    rh700 = np.where(
        df["ifs_rh700"].notna() if "ifs_rh700" in df else False,
        df.get("ifs_rh700", np.nan),
        df.get("gfs_rh700", np.nan),
    )
    u700 = np.where(
        df["ifs_u700"].notna() if "ifs_u700" in df else False,
        df.get("ifs_u700", np.nan),
        df.get("gfs_u700", np.nan),
    )
    v700 = np.where(
        df["ifs_v700"].notna() if "ifs_v700" in df else False,
        df.get("ifs_v700", np.nan),
        df.get("gfs_v700", np.nan),
    )
    w700 = np.where(
        df["ifs_w700"].notna() if "ifs_w700" in df else False,
        df.get("ifs_w700", np.nan),
        df.get("gfs_w700", np.nan),
    )
    df["t700_c"] = t700_k - 273.15
    df["t850_c"] = t850_k - 273.15
    df["rh700"] = rh700
    df["u700"] = u700
    df["v700"] = v700
    df["w700"] = w700
    df["spd700"] = np.hypot(u700, v700)
    df["dgz_flag"] = ((df["t700_c"] >= -18.0) & (df["t700_c"] <= -12.0)).astype(np.float64)
    # Directional 700 hPa upslope lift (m/s) from 30m DEM gradient
    if {"grad_z_x", "grad_z_y"}.issubset(df.columns):
        df["upslope_700"] = df["u700"] * df["grad_z_x"] + df["v700"] * df["grad_z_y"]
    else:
        df["upslope_700"] = np.nan
    # Physics snowfall & wind/compaction signals as issue-time features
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
    # Approximate lapse rate between 850 and 700 hPa
    df["dt_850_700"] = df["t850_c"] - df["t700_c"]
    # NBM raw spread where available (f024-f048)
    df["nbm_spread_in"] = df["nbm_p90_in"] - df["nbm_p10_in"]
    # NBM implied SLR
    df["nbm_implied_slr"] = np.where(
        df["nbm_qpf_in"] > 0.02, np.clip(df["nbm_snow_in"] / np.maximum(df["nbm_qpf_in"], 0.02), 0.0, 35.0), np.nan
    )

    # Multi-model summary stats across available snow and QPF forecasts
    snow_cols = [c for c in ("nbm_snow_in", "hrrr_snow_in", "gfs_snow_in", "ifs_snow_in") if c in df.columns]
    qpf_cols = [c for c in ("nbm_qpf_in", "hrrr_qpf_in", "gfs_qpf_in", "ifs_qpf_in") if c in df.columns]
    smat = df[snow_cols].to_numpy(dtype=np.float64)
    qmat = df[qpf_cols].to_numpy(dtype=np.float64)
    with np.errstate(all="ignore"):
        df["mm_snow_mean"] = np.nanmean(smat, axis=1)
        df["mm_snow_std"] = np.nanstd(smat, axis=1)
        df["mm_snow_max"] = np.nanmax(smat, axis=1)
        df["mm_qpf_mean"] = np.nanmean(qmat, axis=1)
        df["mm_qpf_std"] = np.nanstd(qmat, axis=1)
        df["mm_qpf_max"] = np.nanmax(qmat, axis=1)
    df["mm_snow_std"] = np.nan_to_num(df["mm_snow_std"], nan=0.0)
    df["mm_qpf_std"] = np.nan_to_num(df["mm_qpf_std"], nan=0.0)

    # Seasonality
    doy = df["valid_end_utc"].dt.dayofyear.to_numpy(dtype=np.float64)
    df["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)

    # Attach truth and split (dev/test/excluded)
    truth_df = truth_df.copy()
    truth_df["valid_end_utc"] = pd.to_datetime(truth_df["valid_end_utc"], utc=True)
    truth_df["split"] = assign_split(truth_df)
    df = df.merge(
        truth_df[["station_id", "valid_end_utc", "water_year", "split", "obs_snow_in", "obs_prcp_in", "is_snow_day"]],
        on=["station_id", "valid_end_utc"],
        how="inner",
    )
    df = df[df["split"].isin(["dev", "test"])].reset_index(drop=True)
    return df
