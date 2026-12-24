"""Leakage-free feature engineering joining soundings, terrain, upslope, and physics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from snowfall.physics.slr import (
    dgz_overlap_index,
    slr_cobb,
    slr_kuchera,
    slr_physics_composite,
)
from snowfall.physics.thermodynamics import (
    KELVIN_OFFSET,
    precip_phase_probability,
    wet_bulb_snow_level,
    wet_bulb_temperature,
)
from snowfall.terrain import (
    brunt_vaisala_frequency,
    froude_number,
    interpolate_sector_exposure,
    upslope_forcing,
    wind_from_azimuth_deg,
)

PRESSURE_LEVELS_HPA: tuple[int, ...] = (1000, 925, 850, 700, 600, 500)

FEATURE_COLUMNS: tuple[str, ...] = (
    "tp_mm",
    "tw2m_c",
    "snow_level_m",
    "elev_minus_snow_level_m",
    "max_warm_nose_tw_c",
    "warm_nose_depth_m",
    "p_snow_phys",
    "dgz_omega_overlap",
    "dgz_depth_hpa",
    "dgz_mean_rh_ice",
    "slr_kuchera",
    "slr_cobb",
    "slr_physics",
    "wind_10m_mps",
    "wind_700_mps",
    "upslope_700_mps",
    "brunt_vaisala_n",
    "froude_num",
    "sin_doy",
    "cos_doy",
    "dem_elevation_m",
    "slope_deg",
    "shelter_m",
    "orographic_prior",
    "wind_sector_exposure",
    "directional_upslope_mps",
    "inversion_strength_c",
    "profile_valid",
)


def compute_sounding_features(
    soundings_df: pd.DataFrame,
    terrain_df: pd.DataFrame,
    *,
    levels_hpa: Sequence[int] = PRESSURE_LEVELS_HPA,
    entity_col: str = "station_id",
) -> pd.DataFrame:
    """Compute Phase 1 + Phase 2 physics/terrain features from soundings and static terrain."""
    if soundings_df.empty:
        return pd.DataFrame()

    snd = soundings_df.copy()
    time_col = "obs_time_utc" if "obs_time_utc" in snd else "valid_end_utc"
    snd["obs_time_utc"] = pd.to_datetime(snd[time_col], utc=True)

    terr = terrain_df.copy()
    if "entity_id" not in terr.columns and entity_col in terr.columns:
        terr["entity_id"] = terr[entity_col]
    sectors = [
        next((c for c in (f"exposure_sector_{k:02d}", f"exposure_sector_{k}", f"upslope_s{k:02d}")
              if c in terr), f"upslope_s{k:02d}")
        for k in range(16)
    ]
    terr_keep = [
        c
        for c in (
            "entity_id",
            "dem_elevation_m",
            "slope_deg",
            "aspect_deg",
            "grad_z_x",
            "grad_z_y",
            "shelter_m",
            "orographic_prior",
            *sectors,
        )
        if c in terr.columns
    ]
    terr_dedup = terr[terr_keep].drop_duplicates(subset=["entity_id"], keep="last")
    df = snd.merge(terr_dedup, left_on=entity_col, right_on="entity_id", how="left")
    if "entity_id" in df.columns and entity_col != "entity_id":
        df = df.drop(columns=["entity_id"])

    # Fill static defaults safely if a station is missing from terrain_df
    for col, default in (
        ("dem_elevation_m", 1500.0),
        ("slope_deg", 10.0),
        ("grad_z_x", 0.0),
        ("grad_z_y", 0.0),
        ("shelter_m", 0.0),
        ("orographic_prior", 1.0),
    ):
        if col not in df.columns:
            df[col] = default
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(default)

    n = len(df)
    p_pa = np.broadcast_to(
        np.array(levels_hpa, dtype=np.float64) * 100.0, (n, len(levels_hpa))
    )
    t_prof = np.stack([df[f"t{lvl}"].to_numpy(dtype=np.float64) for lvl in levels_hpa], axis=-1)
    r_prof = np.stack([df[f"r{lvl}"].to_numpy(dtype=np.float64) for lvl in levels_hpa], axis=-1)
    z_prof = np.stack([df[f"z{lvl}"].to_numpy(dtype=np.float64) for lvl in levels_hpa], axis=-1) / 9.80665
    w_prof = np.stack([df[f"w{lvl}"].to_numpy(dtype=np.float64) for lvl in levels_hpa], axis=-1)

    t2m_k = df["t2m_k"].to_numpy(dtype=np.float64)
    r2m = df["r2m"].to_numpy(dtype=np.float64)
    sp_pa = df["sp_pa"].to_numpy(dtype=np.float64)
    u10 = df["u10m"].to_numpy(dtype=np.float64)
    v10 = df["v10m"].to_numpy(dtype=np.float64)
    u700 = df.get("u700", df["u10m"]).to_numpy(dtype=np.float64)
    v700 = df.get("v700", df["v10m"]).to_numpy(dtype=np.float64)
    usable_wind = (sp_pa >= 70_000) & np.isfinite(u700) & np.isfinite(v700)
    u700 = np.where(usable_wind, u700, u10)
    v700 = np.where(usable_wind, v700, v10)
    tp_mm = np.maximum(df["tp_mm"].to_numpy(dtype=np.float64), 0.0)

    tw2m_c = wet_bulb_temperature(t2m_k, sp_pa, r2m) - KELVIN_OFFSET
    sl_out = wet_bulb_snow_level(t_prof, p_pa, r_prof, z_prof, surface_p_pa=sp_pa)
    snow_level_m = np.where(np.isfinite(sl_out["snow_level_m"]), sl_out["snow_level_m"], 4500.0)
    phase = precip_phase_probability(
        tw2m_c, sl_out["max_warm_nose_tw_c"], sl_out["warm_nose_depth_m"]
    )
    dgz = dgz_overlap_index(t_prof, r_prof, w_prof, p_pa, surface_p_pa=sp_pa)
    kuchera = slr_kuchera(t_prof, p_pa, sfc_p_pa=sp_pa, axis=-1)
    cobb = slr_cobb(t_prof, r_prof, w_prof, p_pa, sfc_p_pa=sp_pa, axis=-1)
    wind_10m = np.hypot(u10, v10)
    wind_700 = np.hypot(u700, v700)
    shelter_m = df["shelter_m"].to_numpy(dtype=np.float64)
    phys_slr = slr_physics_composite(
        t_prof,
        r_prof,
        w_prof,
        p_pa,
        tw_sfc_c=tw2m_c,
        wind_10m_mps=wind_10m,
        rh_low_level=r2m,
        shelter_m=shelter_m,
        settling_hours=12.0,
        sfc_p_pa=sp_pa,
        axis=-1,
    )

    grad_x = df["grad_z_x"].to_numpy(dtype=np.float64)
    grad_y = df["grad_z_y"].to_numpy(dtype=np.float64)
    upslope_700 = upslope_forcing(u700, v700, grad_x, grad_y)

    exposure = interpolate_sector_exposure(
        df.reindex(columns=sectors).to_numpy(dtype=float), wind_from_azimuth_deg(u700, v700)
    )
    local_grade = np.divide(upslope_700, wind_700, out=np.zeros(n), where=wind_700 > 0)
    exposure = np.where(np.isfinite(exposure), exposure, local_grade)
    df["wind_sector_exposure"] = exposure
    df["directional_upslope_mps"] = exposure * wind_700

    # Use the lowest two resolved levels for stability, all adjacent layers for inversions.
    valid = (p_pa <= sp_pa[:, None]) & np.isfinite(t_prof) & np.isfinite(z_prof)
    order = np.argsort(np.where(valid, z_prof, np.inf), axis=1)
    t = np.take_along_axis(t_prof, order, axis=1)
    z = np.take_along_axis(z_prof, order, axis=1)
    p = np.take_along_axis(p_pa, order, axis=1)
    pairs = np.take_along_axis(valid, order, axis=1)[:, 1:] & (np.diff(z) > 0)
    df["inversion_strength_c"] = np.max(np.where(pairs, np.diff(t), 0), axis=1, initial=0)
    resolved = pairs.any(axis=1)
    df["profile_valid"] = resolved
    rows = np.flatnonzero(resolved)
    bv_n = np.zeros(n)
    if rows.size:
        lo = pairs[rows].argmax(axis=1)
        hi = lo + 1
        bv_n[rows] = brunt_vaisala_frequency(
            t[rows, lo], t[rows, hi], p[rows, lo], p[rows, hi], z[rows, hi] - z[rows, lo]
        )
    barrier_h = np.where(df["region"].astype(str) == "wasatch", 1500.0, 900.0)
    fr = np.where(resolved, froude_number(wind_700, bv_n, barrier_h), 0.0)

    doy = df["obs_time_utc"].dt.dayofyear.to_numpy(dtype=np.float64)
    angle = 2.0 * np.pi * doy / 365.25

    df["tp_mm"] = tp_mm
    df["tw2m_c"] = tw2m_c
    df["snow_level_m"] = snow_level_m
    df["elev_minus_snow_level_m"] = df["dem_elevation_m"].to_numpy(dtype=np.float64) - snow_level_m
    df["max_warm_nose_tw_c"] = sl_out["max_warm_nose_tw_c"]
    df["warm_nose_depth_m"] = sl_out["warm_nose_depth_m"]
    df["p_snow_phys"] = phase["p_snow"]
    df["dgz_omega_overlap"] = dgz["dgz_omega_overlap"]
    df["dgz_depth_hpa"] = dgz["dgz_depth_hpa"]
    df["dgz_mean_rh_ice"] = np.where(
        np.isfinite(dgz["dgz_mean_rh_ice"]), dgz["dgz_mean_rh_ice"], 0.7
    )
    df["slr_kuchera"] = kuchera
    df["slr_cobb"] = cobb
    df["slr_physics"] = phys_slr
    df["qsf_kuchera_mm"] = tp_mm * phase["p_snow"] * kuchera
    df["qsf_cobb_mm"] = tp_mm * phase["p_snow"] * cobb
    df["qsf_physics_mm"] = tp_mm * phase["p_snow"] * phys_slr
    df["wind_10m_mps"] = wind_10m
    df["wind_700_mps"] = wind_700
    df["upslope_700_mps"] = upslope_700
    df["brunt_vaisala_n"] = bv_n
    df["froude_num"] = np.clip(fr, 0.0, 10.0)
    df["sin_doy"] = np.sin(angle)
    df["cos_doy"] = np.cos(angle)
    return df


def build_training_frame(
    soundings_df: pd.DataFrame,
    events_df: pd.DataFrame,
    terrain_df: pd.DataFrame,
    *,
    levels_hpa: Sequence[int] = PRESSURE_LEVELS_HPA,
) -> pd.DataFrame:
    """Join engineered sounding+terrain features with QC-passed daily snow events."""
    feat = compute_sounding_features(soundings_df, terrain_df, levels_hpa=levels_hpa)
    if feat.empty or events_df.empty:
        return pd.DataFrame()

    ev = events_df.copy()
    ev["obs_time_utc"] = pd.to_datetime(ev["obs_time_utc"], utc=True)
    ev_cols = [
        c
        for c in (
            "station_id",
            "obs_time_utc",
            "water_year",
            "qpf_mm",
            "precip_measured_mm",
            "qsf_mm",
            "delta_swe_mm",
            "delta_depth_mm",
            "slr",
            "slr_qc_passed",
            "temp_obs_c",
            "rh_pct",
        )
        if c in ev.columns
    ]
    merged = feat.merge(
        ev[ev_cols].drop_duplicates(subset=["station_id", "obs_time_utc"], keep="last"),
        on=["station_id", "obs_time_utc"],
        how="inner",
    )
    return merged.reset_index(drop=True)
