"""Milestone 3 ablation harness for downstream Earth2Studio NWP/AI snowfall models.

Evaluates optional Earth2Studio models (``AtlasCRPS`` and ``CorrDiffEra5Hrrr``) over
held-out WY2025 Wasatch (UT) and Green Mountains (VT) storm days against the frozen
Phase 2/3 scorecard (``phase2_ml`` / ``phase3_emos``).

Important architectural note:
``CorrDiffEra5Hrrr`` outputs high-resolution thermodynamic, wind, and composite
reflectivity (``refc``) fields on HRRR hybrid levels — it has NO direct QPF or
snowfall output. Its ablation therefore converts CorrDiff's hybrid-level sounding +
``refc`` lift proxy + upstream QPF into canonical sounding rows and drives
``SnowfallPhysicsDiagnostic`` / ``SnowfallMLBundle``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from snowfall.catalog import (
    PILOT_REGIONS,
    PilotCatalog,
    PilotStation,
    load_pilot_catalog,
)
from snowfall.ingest.soundings import specific_humidity_to_rh
from snowfall.ml.features import PRESSURE_LEVELS_HPA, compute_sounding_features
from snowfall.ml.models import SnowfallMLBundle
from snowfall.physics.diagnostic import (
    DEFAULT_PRESSURE_LEVELS_HPA,
    SnowfallPhysicsDiagnostic,
)
from snowfall.store import BASELINE_COLUMNS, compute_water_year
from snowfall.verify.harness import VerificationHarness

_GRAVITY = 9.80665
_R_DRY = 287.05
_STD_LAPSE_EXPONENT = (_R_DRY * 0.0065) / _GRAVITY  # ~0.19026
_FEET_TO_METERS = 0.3048

# Hybrid levels emitted by CorrDiffEra5Hrrr that carry pressure p<k>hl.
CORRDIFF_PRESSURE_HYBRID_LEVELS: tuple[int, ...] = (
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    13,
    15,
    20,
)

# Decision thresholds for earning a blend weight over the frozen Phase 2/3 baseline.
CRPS_IMPROVEMENT_FACTOR = 0.99  # candidate CRPS must be < baseline_crps * 0.99 (>1% gain)
BSS_6IN_MAX_REGRESSION = 0.02  # candidate BSS_6in must be >= baseline_bss_6in - 0.02


def select_heldout_wy2025_storms(
    events_df: pd.DataFrame,
    *,
    n_per_region: int = 8,
) -> pd.DataFrame:
    """Select top held-out WY2025 storm days by regional max ``qsf_mm``.

    Parameters
    ----------
    events_df : pd.DataFrame
        Daily snow events frame containing at least ``region``, ``obs_time_utc``,
        and ``qsf_mm`` (and optionally ``water_year``, ``qpf_mm``, ``station_id``).
    n_per_region : int, default 8
        Maximum number of top storm days to select per pilot region
        (``wasatch`` and ``green_mountains``).

    Returns
    -------
    pd.DataFrame
        Balanced storm-day catalog with columns ``region``, ``storm_date_utc``,
        ``obs_time_utc``, ``water_year``, ``max_qsf_mm``, ``mean_qsf_mm``,
        ``max_qpf_mm``, ``n_stations``, and ``storm_rank``.
    """
    if n_per_region < 1:
        raise ValueError(f"n_per_region must be >= 1, got {n_per_region}")

    empty_cols = [
        "region",
        "storm_date_utc",
        "obs_time_utc",
        "water_year",
        "max_qsf_mm",
        "mean_qsf_mm",
        "max_qpf_mm",
        "n_stations",
        "storm_rank",
    ]
    if events_df.empty:
        return pd.DataFrame(columns=empty_cols)

    df = events_df.copy()
    df["obs_time_utc"] = pd.to_datetime(df["obs_time_utc"], utc=True)
    if "water_year" in df.columns:
        df["water_year"] = pd.to_numeric(df["water_year"], errors="coerce")
        missing_wy = df["water_year"].isna()
        if missing_wy.any():
            df.loc[missing_wy, "water_year"] = compute_water_year(
                df.loc[missing_wy, "obs_time_utc"]
            )
        df["water_year"] = df["water_year"].astype(np.int32)
    else:
        df["water_year"] = compute_water_year(df["obs_time_utc"])

    df["qsf_mm"] = pd.to_numeric(df["qsf_mm"], errors="coerce")
    if "qpf_mm" in df.columns:
        df["qpf_mm"] = pd.to_numeric(df["qpf_mm"], errors="coerce")
    else:
        df["qpf_mm"] = np.nan

    wy2025 = df[
        (df["water_year"] == 2025)
        & (df["region"].isin(PILOT_REGIONS))
        & np.isfinite(df["qsf_mm"])
        & (df["qsf_mm"] > 0.0)
    ].copy()
    if wy2025.empty:
        return pd.DataFrame(columns=empty_cols)

    wy2025["storm_date_utc"] = wy2025["obs_time_utc"].dt.normalize()
    if "station_id" in wy2025.columns:
        station_agg: tuple[str, str] = ("station_id", "nunique")
    else:
        station_agg = ("qsf_mm", "size")

    daily = (
        wy2025.groupby(["region", "storm_date_utc"], as_index=False)
        .agg(
            obs_time_utc=("obs_time_utc", "max"),
            max_qsf_mm=("qsf_mm", "max"),
            mean_qsf_mm=("qsf_mm", "mean"),
            max_qpf_mm=("qpf_mm", "max"),
            n_stations=station_agg,
        )
    )
    daily["water_year"] = np.int32(2025)

    selected: list[pd.DataFrame] = []
    for region in PILOT_REGIONS:
        reg_df = daily[daily["region"] == region].sort_values(
            by=["max_qsf_mm", "mean_qsf_mm", "storm_date_utc"],
            ascending=[False, False, True],
        )
        if reg_df.empty:
            continue
        top = reg_df.head(n_per_region).copy()
        top["storm_rank"] = np.arange(1, len(top) + 1, dtype=np.int32)
        selected.append(top[empty_cols])

    if not selected:
        return pd.DataFrame(columns=empty_cols)
    return pd.concat(selected, ignore_index=True)


def _refc_to_omega_profile(
    refc_dbz: float,
    levels_hpa: Sequence[int] = PRESSURE_LEVELS_HPA,
) -> dict[int, float]:
    """Map composite reflectivity (dBZ) to a mid-tropospheric omega (Pa/s) lift proxy.

    Negative omega denotes upward motion (ascent). Reflectivity <= 0 dBZ maps to
    near-zero lift; precipitating echoes peak around 650 hPa (dendritic growth zone)
    with a smooth vertical taper toward the surface and upper troposphere.
    """
    if not np.isfinite(refc_dbz) or refc_dbz <= 0.0:
        return {int(lvl): 0.0 for lvl in levels_hpa}

    # 15 dBZ -> -0.40 Pa/s, 30 dBZ -> -0.80 Pa/s, capped at -2.0 Pa/s (~75 dBZ).
    w_peak = -0.8 * float(np.clip(refc_dbz / 30.0, 0.0, 2.5))
    profile: dict[int, float] = {}
    for lvl in levels_hpa:
        shape = max(0.15, 1.0 - ((float(lvl) - 650.0) / 375.0) ** 2)
        profile[int(lvl)] = float(w_peak * shape)
    return profile


def _interp_temperature_logp(
    log_p_target: float,
    log_p_hl: np.ndarray,
    t_hl: np.ndarray,
) -> float:
    """Interpolate temperature in ln(p) with standard-atmosphere lapse extrapolation."""
    if log_p_target <= log_p_hl[0]:
        # Above highest hybrid level (lower pressure): cool with decreasing pressure.
        p_ratio = float(np.exp(log_p_target - log_p_hl[0]))
        return float(np.clip(t_hl[0] * (p_ratio**_STD_LAPSE_EXPONENT), 180.0, 330.0))
    if log_p_target >= log_p_hl[-1]:
        # Below lowest hybrid level (underground pressure surface): warm smoothly.
        p_ratio = float(np.exp(log_p_target - log_p_hl[-1]))
        return float(np.clip(t_hl[-1] * (p_ratio**_STD_LAPSE_EXPONENT), 180.0, 330.0))
    return float(np.interp(log_p_target, log_p_hl, t_hl))


def _interp_geopotential_logp(
    log_p_target: float,
    log_p_hl: np.ndarray,
    z_hl: np.ndarray,
    t_hl: np.ndarray,
) -> float:
    """Interpolate geopotential (m^2/s^2) in ln(p) with hypsometric extrapolation.

    Preserves strictly decreasing geopotential with increasing pressure so
    ``z1000 < z925 < ... < z500`` even for high-elevation stations where
    surface pressure is below 850 or 700 hPa.
    """
    if log_p_target < log_p_hl[0]:
        return float(z_hl[0] - _R_DRY * t_hl[0] * (log_p_target - log_p_hl[0]))
    if log_p_target > log_p_hl[-1]:
        return float(z_hl[-1] - _R_DRY * t_hl[-1] * (log_p_target - log_p_hl[-1]))
    return float(np.interp(log_p_target, log_p_hl, z_hl))


def corrdiff_hybrid_to_sounding_row(
    corrdiff_point: Mapping[str, float],
    base_qpf_mm: float,
    station: PilotStation,
    obs_time_utc: Any,
    *,
    levels_hpa: Sequence[int] = PRESSURE_LEVELS_HPA,
    source: str = "corrdiff_era5_hrrr",
) -> dict[str, Any]:
    """Convert a CorrDiff-ERA5-HRRR hybrid-level point sample into a canonical sounding row.

    Interpolates CorrDiff's hybrid-level thermodynamic and wind fields
    (``u/v/t/q/Z/p`` at hybrid levels ``<k>hl``) in ``ln(p)`` onto canonical pressure
    levels (``1000, 925, 850, 700, 600, 500`` hPa), derives relative humidity from
    specific humidity ``q``, and constructs a ``refc``-informed vertical velocity
    (omega, Pa/s) profile ``w1000..w500`` so CorrDiff can be ablated through both
    ``SnowfallPhysicsDiagnostic`` and ``SnowfallMLBundle``.

    Parameters
    ----------
    corrdiff_point : Mapping[str, float]
        Single-point mapping of CorrDiff-ERA5-HRRR output variable names to values
        (``t2m``, ``u10m``, ``v10m``, ``mslp``, ``refc``, and ``u/v/t/q/Z/p<k>hl``).
    base_qpf_mm : float
        Upstream 24h liquid-equivalent precipitation (mm), since CorrDiff-ERA5-HRRR
        does not output QPF directly.
    station : PilotStation
        Target pilot station metadata.
    obs_time_utc : Any
        Observation/valid timestamp parseable by ``pd.Timestamp(..., tz="UTC")``.
    levels_hpa : Sequence[int], default (1000, 925, 850, 700, 600, 500)
        Target pressure levels in hPa.
    source : str, default "corrdiff_era5_hrrr"
        Source identifier stored in the sounding row.

    Returns
    -------
    dict[str, Any]
        Canonical sounding row compatible with ``compute_sounding_features``,
        ``SnowfallMLBundle``, and ``sounding_rows_to_physics_dataarray`` /
        ``SnowfallPhysicsDiagnostic``.
    """
    p_vals: list[float] = []
    t_vals: list[float] = []
    q_vals: list[float] = []
    z_vals: list[float] = []
    u_vals: list[float] = []
    v_vals: list[float] = []

    for lvl in CORRDIFF_PRESSURE_HYBRID_LEVELS:
        p_key = f"p{lvl}hl"
        t_key = f"t{lvl}hl"
        if p_key not in corrdiff_point or t_key not in corrdiff_point:
            continue
        p_raw = float(corrdiff_point[p_key])
        t_raw = float(corrdiff_point[t_key])
        if not (np.isfinite(p_raw) and p_raw > 0.0 and np.isfinite(t_raw)):
            continue

        # Accept Pa (normal) or hPa (< 2000) defensively.
        p_pa = p_raw * 100.0 if p_raw < 2000.0 else p_raw
        q_raw = float(corrdiff_point.get(f"q{lvl}hl", 0.0))
        z_raw = corrdiff_point.get(f"Z{lvl}hl", corrdiff_point.get(f"z{lvl}hl", np.nan))
        u_raw = float(corrdiff_point.get(f"u{lvl}hl", corrdiff_point.get("u10m", 0.0)))
        v_raw = float(corrdiff_point.get(f"v{lvl}hl", corrdiff_point.get("v10m", 0.0)))

        p_vals.append(p_pa)
        t_vals.append(t_raw)
        q_vals.append(max(q_raw, 0.0) if np.isfinite(q_raw) else 0.0)
        z_vals.append(float(z_raw) if np.isfinite(z_raw) else np.nan)
        u_vals.append(u_raw if np.isfinite(u_raw) else 0.0)
        v_vals.append(v_raw if np.isfinite(v_raw) else 0.0)

    if len(p_vals) < 2:
        raise ValueError(
            "corrdiff_point must contain at least 2 valid hybrid levels with "
            "p<k>hl and t<k>hl values for vertical pressure interpolation"
        )

    # Sort by ascending pressure (upper atmosphere -> surface) so ln(p) is strictly increasing.
    order = np.argsort(np.asarray(p_vals, dtype=np.float64))
    p_arr = np.asarray(p_vals, dtype=np.float64)[order]
    t_arr = np.asarray(t_vals, dtype=np.float64)[order]
    q_arr = np.asarray(q_vals, dtype=np.float64)[order]
    z_arr = np.asarray(z_vals, dtype=np.float64)[order]
    u_arr = np.asarray(u_vals, dtype=np.float64)[order]
    v_arr = np.asarray(v_vals, dtype=np.float64)[order]

    # Deduplicate identical pressures if any exist.
    _, unique_idx = np.unique(p_arr, return_index=True)
    p_arr = p_arr[unique_idx]
    t_arr = t_arr[unique_idx]
    q_arr = q_arr[unique_idx]
    z_arr = z_arr[unique_idx]
    u_arr = u_arr[unique_idx]
    v_arr = v_arr[unique_idx]
    log_p_hl = np.log(p_arr)

    elev_m = float(station.elevation_ft) * _FEET_TO_METERS
    t2m_k = float(corrdiff_point.get("t2m", t_arr[-1]))
    u10m = float(corrdiff_point.get("u10m", u_arr[-1]))
    v10m = float(corrdiff_point.get("v10m", v_arr[-1]))

    # Surface pressure: prefer lowest hybrid pressure p1hl, else reduce mslp to station elevation.
    if "p1hl" in corrdiff_point and np.isfinite(corrdiff_point["p1hl"]):
        p1_raw = float(corrdiff_point["p1hl"])
        sp_pa = p1_raw * 100.0 if p1_raw < 2000.0 else p1_raw
    elif "mslp" in corrdiff_point and np.isfinite(corrdiff_point["mslp"]):
        mslp_raw = float(corrdiff_point["mslp"])
        mslp_pa = mslp_raw * 100.0 if mslp_raw < 2000.0 else mslp_raw
        sp_pa = float(mslp_pa * np.exp(-_GRAVITY * elev_m / (_R_DRY * max(t2m_k, 200.0))))
    else:
        sp_pa = float(p_arr[-1])

    # Normalize geopotential Z: convert meters -> geopotential (m^2/s^2) if needed,
    # or integrate hypsometrically from station elevation if Z was omitted.
    if np.all(np.isfinite(z_arr)):
        # At 500 hPa height is ~5500 m while geopotential is ~54000 m^2/s^2.
        if float(np.nanmax(z_arr)) < 20000.0:
            z_arr = z_arr * _GRAVITY
    else:
        # Hypsometric fallback anchored at station elevation and surface pressure.
        z_arr = elev_m * _GRAVITY - _R_DRY * t_arr * np.log(p_arr / sp_pa)

    # Surface RH from lowest hybrid specific humidity (or interpolated at sp_pa).
    q_sfc = float(corrdiff_point.get("q1hl", q_arr[-1]))
    r2m = float(np.clip(specific_humidity_to_rh(max(q_sfc, 0.0), t2m_k, sp_pa), 0.0, 1.0))

    refc_dbz = float(corrdiff_point.get("refc", 0.0))
    omega_profile = _refc_to_omega_profile(refc_dbz, levels_hpa=levels_hpa)

    log_p700 = float(np.log(70000.0))
    u700 = float(np.interp(log_p700, log_p_hl, u_arr))
    v700 = float(np.interp(log_p700, log_p_hl, v_arr))

    ts = pd.Timestamp(obs_time_utc)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")

    row: dict[str, Any] = {
        "station_id": station.station_id,
        "region": station.region,
        "obs_time_utc": ts,
        "source": source,
        "tp_mm": max(float(base_qpf_mm), 0.0),
        "t2m_k": t2m_k,
        "r2m": r2m,
        "u10m": u10m,
        "v10m": v10m,
        "sp_pa": sp_pa,
        "u700": u700,
        "v700": v700,
        "refc_dbz": refc_dbz if np.isfinite(refc_dbz) else 0.0,
    }

    for lvl in levels_hpa:
        p_target_pa = float(lvl) * 100.0
        log_p_target = float(np.log(p_target_pa))
        t_lvl = _interp_temperature_logp(log_p_target, log_p_hl, t_arr)
        q_lvl = float(np.clip(np.interp(log_p_target, log_p_hl, q_arr), 0.0, 0.05))
        r_lvl = float(np.clip(specific_humidity_to_rh(q_lvl, t_lvl, p_target_pa), 0.0, 1.0))
        z_lvl = _interp_geopotential_logp(log_p_target, log_p_hl, z_arr, t_arr)

        row[f"t{lvl}"] = t_lvl
        row[f"r{lvl}"] = r_lvl
        row[f"z{lvl}"] = z_lvl
        row[f"w{lvl}"] = omega_profile[int(lvl)]

    return row


def sounding_rows_to_physics_dataarray(
    soundings: pd.DataFrame | Sequence[Mapping[str, Any]],
    *,
    levels_hpa: Sequence[int] = DEFAULT_PRESSURE_LEVELS_HPA,
) -> xr.DataArray:
    """Convert canonical sounding rows into an ``xr.DataArray`` for ``SnowfallPhysicsDiagnostic``."""
    df = soundings if isinstance(soundings, pd.DataFrame) else pd.DataFrame(list(soundings))
    ordered_levels = tuple(sorted((int(p) for p in levels_hpa), reverse=True))

    in_vars: list[str] = ["tp", "t2m", "r2m", "u10m", "v10m", "sp"]
    for prefix in ("t", "r", "z", "w"):
        in_vars.extend(f"{prefix}{lvl}" for lvl in ordered_levels)

    n = len(df)
    data = np.empty((n, len(in_vars)), dtype=np.float32)
    data[:, 0] = np.maximum(df["tp_mm"].to_numpy(dtype=np.float64), 0.0) / 1000.0
    data[:, 1] = df["t2m_k"].to_numpy(dtype=np.float64)
    data[:, 2] = df["r2m"].to_numpy(dtype=np.float64)
    data[:, 3] = df["u10m"].to_numpy(dtype=np.float64)
    data[:, 4] = df["v10m"].to_numpy(dtype=np.float64)
    data[:, 5] = df["sp_pa"].to_numpy(dtype=np.float64)

    col_idx = 6
    for prefix in ("t", "r", "z", "w"):
        for lvl in ordered_levels:
            data[:, col_idx] = df[f"{prefix}{lvl}"].to_numpy(dtype=np.float64)
            col_idx += 1

    return xr.DataArray(
        data,
        dims=("batch", "variable"),
        coords={
            "batch": np.arange(n, dtype=np.int64),
            "variable": np.array(in_vars),
        },
    )


def _select_baseline_row(
    baseline_scorecard_df: pd.DataFrame,
    region: str,
) -> pd.Series | None:
    """Pick the frozen Phase 2/3 baseline row for a region (preferring phase3_emos -> phase2_ml)."""
    if baseline_scorecard_df.empty:
        return None

    df = baseline_scorecard_df.copy()
    if "region" in df.columns:
        reg_match = df[df["region"] == region]
        if reg_match.empty:
            reg_match = df[df["region"] == "ALL"]
        if reg_match.empty:
            reg_match = df
    else:
        reg_match = df

    if "source" in reg_match.columns:
        preferred = reg_match[reg_match["source"].isin(("phase3_emos", "phase2_ml"))]
        if not preferred.empty:
            # Prefer the strongest frozen Phase 2/3 baseline (lowest qsf_crps; ties -> phase3_emos).
            pref = preferred.copy()
            pref["_prio"] = np.where(pref["source"] == "phase3_emos", 0, 1)
            pref = pref.sort_values(by=["qsf_crps", "_prio"], ascending=[True, True])
            return pref.iloc[0]

    ordered = reg_match.sort_values(by="qsf_crps", ascending=True)
    return ordered.iloc[0]


def evaluate_ablation_candidates(
    candidate_forecasts_df: pd.DataFrame,
    obs_df: pd.DataFrame,
    baseline_scorecard_df: pd.DataFrame,
    *,
    harness: VerificationHarness | None = None,
) -> pd.DataFrame:
    """Score ablation candidates via ``VerificationHarness`` against the frozen Phase 2/3 baseline.

    Compares each candidate's ``qsf_crps``, ``qsf_mae``, ``bss_6in``, and ``bss_12in``
    against the frozen ``phase2_ml`` / ``phase3_emos`` baseline in ``baseline_scorecard_df``
    and emits an explicit boolean ``earns_blend_weight`` decision:

    ``cand_crps < baseline_crps * 0.99 and cand_bss_6in >= baseline_bss_6in - 0.02``

    along with ``delta_crps_mm`` and a human-readable ``recommendation``.
    """
    vh = harness if harness is not None else VerificationHarness()
    if candidate_forecasts_df.empty or obs_df.empty:
        return pd.DataFrame(
            columns=[
                "source",
                "region",
                "n",
                "qsf_crps",
                "qsf_mae",
                "bss_6in",
                "bss_12in",
                "baseline_source",
                "baseline_qsf_crps",
                "baseline_qsf_mae",
                "baseline_bss_6in",
                "baseline_bss_12in",
                "delta_crps_mm",
                "delta_mae_mm",
                "delta_bss_6in",
                "delta_bss_12in",
                "earns_blend_weight",
                "recommendation",
            ]
        )

    if baseline_scorecard_df.empty or "qsf_crps" not in baseline_scorecard_df.columns:
        raise ValueError(
            "baseline_scorecard_df must be non-empty and contain a 'qsf_crps' column"
        )

    overall = vh.score(candidate_forecasts_df, obs_df, group_by=("source",))
    if not overall.empty:
        overall.insert(1, "region", "ALL")

    by_region = vh.score(candidate_forecasts_df, obs_df, group_by=("source", "region"))
    frames = [f for f in (overall, by_region) if not f.empty]
    if not frames:
        return pd.DataFrame()
    cand_scores = pd.concat(frames, ignore_index=True)

    decision_rows: list[dict[str, Any]] = []
    for _, row in cand_scores.iterrows():
        region = str(row["region"])
        base = _select_baseline_row(baseline_scorecard_df, region)
        if base is None:
            continue

        base_source = str(base["source"]) if "source" in base.index else "baseline"
        base_crps = float(base["qsf_crps"])
        base_mae = float(base["qsf_mae"]) if "qsf_mae" in base.index else float("nan")
        base_bss_6in = float(base["bss_6in"]) if "bss_6in" in base.index else float("nan")
        base_bss_12in = float(base["bss_12in"]) if "bss_12in" in base.index else float("nan")

        cand_crps = float(row["qsf_crps"])
        cand_mae = float(row["qsf_mae"])
        cand_bss_6in = float(row["bss_6in"]) if "bss_6in" in row.index else float("nan")
        cand_bss_12in = float(row["bss_12in"]) if "bss_12in" in row.index else float("nan")

        delta_crps = cand_crps - base_crps
        delta_mae = cand_mae - base_mae
        delta_bss_6in = cand_bss_6in - base_bss_6in
        delta_bss_12in = cand_bss_12in - base_bss_12in

        crps_pass = bool(
            np.isfinite(cand_crps)
            and np.isfinite(base_crps)
            and cand_crps < base_crps * CRPS_IMPROVEMENT_FACTOR
        )
        if np.isfinite(base_bss_6in):
            bss_pass = bool(
                np.isfinite(cand_bss_6in)
                and cand_bss_6in >= base_bss_6in - BSS_6IN_MAX_REGRESSION
            )
        else:
            bss_pass = True

        earns_weight = bool(crps_pass and bss_pass)
        if earns_weight:
            pct_gain = (
                -100.0 * delta_crps / base_crps if base_crps > 0.0 else float("nan")
            )
            recommendation = (
                f"INCLUDE in blend: beats {base_source} fair CRPS by "
                f"{-delta_crps:.2f} mm ({pct_gain:.1f}%), BSS_6in={cand_bss_6in:.3f}"
            )
        elif not crps_pass:
            recommendation = (
                f"EXCLUDE from blend: fair CRPS {cand_crps:.2f} mm did not beat "
                f"1% gate ({base_crps * CRPS_IMPROVEMENT_FACTOR:.2f} mm vs {base_source})"
            )
        else:
            recommendation = (
                f"EXCLUDE from blend: BSS_6in {cand_bss_6in:.3f} regressed > "
                f"{BSS_6IN_MAX_REGRESSION:.2f} below {base_source} ({base_bss_6in:.3f})"
            )

        rec = row.to_dict()
        rec.update(
            {
                "baseline_source": base_source,
                "baseline_qsf_crps": base_crps,
                "baseline_qsf_mae": base_mae,
                "baseline_bss_6in": base_bss_6in,
                "baseline_bss_12in": base_bss_12in,
                "delta_crps_mm": delta_crps,
                "delta_mae_mm": delta_mae,
                "delta_bss_6in": delta_bss_6in,
                "delta_bss_12in": delta_bss_12in,
                "earns_blend_weight": earns_weight,
                "recommendation": recommendation,
            }
        )
        decision_rows.append(rec)

    result = pd.DataFrame(decision_rows)
    if not result.empty:
        result["earns_blend_weight"] = result["earns_blend_weight"].astype(bool)
    return result


def _empty_canonical_forecast_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=list(BASELINE_COLUMNS))


def _soundings_to_canonical_forecasts(
    soundings_df: pd.DataFrame,
    *,
    catalog: PilotCatalog,
    lead_hours: int,
    source: str,
    member_id: int,
    ml_bundle: SnowfallMLBundle | None = None,
    terrain_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Run canonical sounding rows through SnowfallPhysicsDiagnostic (and optional ML bundle)."""
    if soundings_df.empty:
        return _empty_canonical_forecast_frame()

    if ml_bundle is not None and terrain_df is not None:
        feats = compute_sounding_features(soundings_df, terrain_df)
        pred = ml_bundle.predict_quantiles(feats)
        qsf_mm = pred["qsf_p50_mm"].to_numpy(dtype=np.float64)
        slr_vals = pred["slr_p50"].to_numpy(dtype=np.float64)
    else:
        diag = SnowfallPhysicsDiagnostic()
        da_in = sounding_rows_to_physics_dataarray(soundings_df)
        da_out = diag(da_in)
        out_vars = {str(v): i for i, v in enumerate(da_out.coords["variable"].values)}
        vals = np.asarray(da_out.values, dtype=np.float64)
        qsf_mm = vals[:, out_vars["qsf_physics_mm"]]
        slr_vals = vals[:, out_vars["slr_physics"]]

    station_map = {s.station_id: s for s in catalog.stations}
    rows: list[dict[str, Any]] = []
    for idx, srow in enumerate(soundings_df.itertuples(index=False)):
        st = station_map.get(str(srow.station_id))
        if st is None:
            continue
        valid_end = pd.Timestamp(srow.obs_time_utc)
        if valid_end.tzinfo is None:
            valid_end = valid_end.tz_localize("UTC")
        else:
            valid_end = valid_end.tz_convert("UTC")
        valid_start = valid_end - pd.Timedelta(hours=24)
        init_time = valid_end - pd.Timedelta(hours=int(lead_hours))

        resorts = st.linked_resorts or (st.station_id,)
        rows.extend(
            {
                "init_time_utc": init_time,
                "valid_start_utc": valid_start,
                "valid_end_utc": valid_end,
                "window_hours": 24,
                "lead_hours": int(lead_hours),
                "resort_slug": resort_slug,
                "region": st.region,
                "source": source,
                "snowfall_mm": float(max(qsf_mm[idx], 0.0)),
                "qpf_mm": float(max(srow.tp_mm, 0.0)),
                "slr": float(slr_vals[idx]),
                "member_id": int(member_id),
            }
            for resort_slug in resorts
        )
    if not rows:
        return _empty_canonical_forecast_frame()
    return pd.DataFrame(rows, columns=list(BASELINE_COLUMNS))


def run_atlas_crps_storm_ablation(
    storms_df: pd.DataFrame,
    *,
    catalog: PilotCatalog | None = None,
    n_members: int = 8,
    lead_hours: int = 24,
    device: str | None = None,
    ml_bundle: SnowfallMLBundle | None = None,
    terrain_df: pd.DataFrame | None = None,
    source: str = "atlas_crps",
) -> pd.DataFrame:
    """Run ``AtlasCRPS`` ensemble ablation over held-out WY2025 storm days.

    Attempts to load ``earth2studio.models.px.AtlasCRPS`` with its default package
    (``nvidia/atlas-era5``), generates ``n_members`` autoregressive 6h rollouts out to
    ``lead_hours``, extracts pilot station soundings + accumulated ``tp06``, and converts
    them into canonical forecast rows via ``SnowfallPhysicsDiagnostic`` (or ``ml_bundle``).

    Raises an actionable ``ImportError`` / ``RuntimeError`` when optional extras
    (``atlas`` / ``physicsnemo``) or pretrained weights/GPU are unavailable locally.
    """
    if storms_df.empty:
        return _empty_canonical_forecast_frame()

    try:
        import torch

        from earth2studio.models.px.atlas_crps import AtlasCRPS
    except Exception as exc:
        raise ImportError(
            "AtlasCRPS ablation requires the optional 'atlas' extra (physicsnemo). "
            "Install locally with `uv sync --extra atlas` or run on an A100/80GB GPU "
            "in Colab via: `python -m snowfall.ablation --model atlas_crps`."
        ) from exc

    try:
        package = AtlasCRPS.load_default_package()
        model = AtlasCRPS.load_model(package)
    except ImportError as exc:
        raise ImportError(
            "AtlasCRPS optional dependencies are not installed (`physicsnemo` / `atlas` extra). "
            "Install with `uv sync --extra atlas` or run on Colab (A100 80GB): "
            "`uv run python -m snowfall.ablation --model atlas_crps`."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load AtlasCRPS pretrained weights ({exc}). "
            "AtlasCRPS requires HuggingFace weights (`nvidia/atlas-era5`) and an 80GB GPU. "
            "Run on Colab A100 with: `uv run python -m snowfall.ablation --model atlas_crps`."
        ) from exc

    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(target_device).eval()

    cat = catalog if catalog is not None else load_pilot_catalog()
    data_source = model.default_sources()
    in_vars = list(model.input_coords().coords["variable"].values)
    n_steps = max(1, int(lead_hours) // 6)

    storm_dates = sorted(pd.to_datetime(storms_df["obs_time_utc"], utc=True).dt.normalize().unique())
    forecast_frames: list[pd.DataFrame] = []

    for storm_day in storm_dates:
        valid_end = pd.Timestamp(storm_day, tz="UTC") if storm_day.tzinfo is None else storm_day
        init_time = valid_end - pd.Timedelta(hours=int(lead_hours))
        ic_times = [
            (init_time - timedelta(hours=6)).tz_localize(None).to_pydatetime(),
            init_time.tz_localize(None).to_pydatetime(),
        ]
        ic_da = data_source(ic_times, in_vars)
        # Shape to (batch=1, time=1, lead_time=2, variable, lat, lon)
        x0 = ic_da.expand_dims({"batch": [0], "time": [init_time.tz_localize(None).to_datetime64()]})
        x0 = x0.rename({"time": "lead_time"}) if "lead_time" not in x0.dims else x0

        lat_vals = np.asarray(ic_da.coords["lat"].values, dtype=np.float64)
        lon_vals = np.asarray(ic_da.coords["lon"].values, dtype=np.float64)
        st_idx = [
            (
                st,
                int(np.argmin(np.abs(lat_vals - st.lat))),
                int(np.argmin(np.abs(lon_vals - (st.lon % 360.0)))),
            )
            for st in cat.stations
        ]

        for member_id in range(int(n_members)):
            tp_accum = {st.station_id: 0.0 for st, _, _ in st_idx}
            last_step_da: xr.DataArray | None = None
            iterator = model.create_iterator(x0)
            for step_i, step_da in enumerate(iterator):
                if step_i == 0:
                    continue
                last_step_da = step_da
                step_vars = {str(v): i for i, v in enumerate(step_da.coords["variable"].values)}
                if "tp06" in step_vars:
                    tp_slice = np.asarray(step_da.values, dtype=np.float64)
                    tp_2d = tp_slice.reshape(-1, len(step_vars), len(lat_vals), len(lon_vals))[
                        -1, step_vars["tp06"]
                    ]
                    for st, ilat, ilon in st_idx:
                        tp_accum[st.station_id] += max(float(tp_2d[ilat, ilon]), 0.0) * 1000.0
                if step_i >= n_steps:
                    break

            if last_step_da is None:
                continue
            step_vars = {str(v): i for i, v in enumerate(last_step_da.coords["variable"].values)}
            arr = np.asarray(last_step_da.values, dtype=np.float64).reshape(
                -1, len(step_vars), len(lat_vals), len(lon_vals)
            )[-1]

            sounding_rows: list[dict[str, Any]] = []
            for st, ilat, ilon in st_idx:
                t2m_k = float(arr[step_vars["t2m"], ilat, ilon])
                sp_pa = float(arr[step_vars["sp"], ilat, ilon])
                q1000 = float(arr[step_vars["q1000"], ilat, ilon])
                rec: dict[str, Any] = {
                    "station_id": st.station_id,
                    "region": st.region,
                    "obs_time_utc": valid_end,
                    "source": source,
                    "tp_mm": tp_accum[st.station_id],
                    "t2m_k": t2m_k,
                    "r2m": float(np.clip(specific_humidity_to_rh(max(q1000, 0.0), t2m_k, sp_pa), 0.0, 1.0)),
                    "u10m": float(arr[step_vars["u10m"], ilat, ilon]),
                    "v10m": float(arr[step_vars["v10m"], ilat, ilon]),
                    "sp_pa": sp_pa,
                    "u700": float(arr[step_vars["u700"], ilat, ilon]),
                    "v700": float(arr[step_vars["v700"], ilat, ilon]),
                }
                for lvl in PRESSURE_LEVELS_HPA:
                    t_lvl = float(arr[step_vars[f"t{lvl}"], ilat, ilon])
                    q_lvl = float(arr[step_vars[f"q{lvl}"], ilat, ilon])
                    rec[f"t{lvl}"] = t_lvl
                    rec[f"r{lvl}"] = float(
                        np.clip(specific_humidity_to_rh(max(q_lvl, 0.0), t_lvl, lvl * 100.0), 0.0, 1.0)
                    )
                    rec[f"z{lvl}"] = float(arr[step_vars[f"z{lvl}"], ilat, ilon])
                    # AtlasCRPS does not emit omega (w); use gentle precip-scaled ascent proxy.
                    rec[f"w{lvl}"] = -0.3 if tp_accum[st.station_id] >= 2.54 else 0.0
                sounding_rows.append(rec)

            forecast_frames.append(
                _soundings_to_canonical_forecasts(
                    pd.DataFrame(sounding_rows),
                    catalog=cat,
                    lead_hours=lead_hours,
                    source=source,
                    member_id=member_id,
                    ml_bundle=ml_bundle,
                    terrain_df=terrain_df,
                )
            )

    if not forecast_frames:
        return _empty_canonical_forecast_frame()
    return pd.concat(forecast_frames, ignore_index=True)


def run_corrdiff_storm_ablation(
    storms_df: pd.DataFrame,
    base_qpf_df: pd.DataFrame | None = None,
    *,
    catalog: PilotCatalog | None = None,
    n_members: int = 8,
    lead_hours: int = 24,
    device: str | None = None,
    ml_bundle: SnowfallMLBundle | None = None,
    terrain_df: pd.DataFrame | None = None,
    source: str = "corrdiff_era5_hrrr",
) -> pd.DataFrame:
    """Run ``CorrDiffEra5Hrrr`` downscaling ablation over held-out WY2025 storm days.

    Because ``CorrDiffEra5Hrrr`` has NO direct QPF or snowfall output, each stochastic
    downscaled sample's hybrid-level fields + ``refc`` are extracted at pilot stations,
    paired with upstream QPF (from ``base_qpf_df`` or ARCO ERA5 ``tp06``), converted via
    ``corrdiff_hybrid_to_sounding_row``, and evaluated through
    ``SnowfallPhysicsDiagnostic`` (or ``ml_bundle``).

    Raises an actionable ``ImportError`` / ``RuntimeError`` when optional extras
    (``corrdiff-era5-hrrr`` / ``physicsnemo`` / ``natten``) or weights/GPU are unavailable.
    """
    if storms_df.empty:
        return _empty_canonical_forecast_frame()

    try:
        import torch

        from earth2studio.data import ARCO_ERA5
        from earth2studio.models.dx.corrdiff_era5_hrrr import (
            ERA5_VARIABLES,
            CorrDiffEra5Hrrr,
        )
    except Exception as exc:
        raise ImportError(
            "CorrDiffEra5Hrrr ablation requires the optional 'corrdiff-era5-hrrr' extra "
            "(physicsnemo + natten). Install with `uv sync --extra corrdiff-era5-hrrr` "
            "or run on Colab GPU via: `uv run python -m snowfall.ablation --model corrdiff`."
        ) from exc

    try:
        package = CorrDiffEra5Hrrr.load_default_package()
        model = CorrDiffEra5Hrrr.load_model(package)
    except ImportError as exc:
        raise ImportError(
            "CorrDiffEra5Hrrr optional dependencies are not installed "
            "(`physicsnemo`, `natten`, `corrdiff-era5-hrrr` extra). "
            "Install with `uv sync --extra corrdiff-era5-hrrr` or run on Colab GPU via: "
            "`uv run python -m snowfall.ablation --model corrdiff`."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load CorrDiffEra5Hrrr pretrained weights ({exc}). "
            "Ensure HuggingFace/NGC credentials and CUDA/NATTEN are available, or run on "
            "Colab GPU via: `uv run python -m snowfall.ablation --model corrdiff`."
        ) from exc

    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(target_device).eval()

    cat = catalog if catalog is not None else load_pilot_catalog()
    era5 = ARCO_ERA5()

    # Optional upstream QPF lookup keyed by (station_id, storm_date_utc)
    qpf_lookup: dict[tuple[str, pd.Timestamp], float] = {}
    if base_qpf_df is not None and not base_qpf_df.empty:
        qdf = base_qpf_df.copy()
        qdf["obs_time_utc"] = pd.to_datetime(qdf["obs_time_utc"], utc=True).dt.normalize()
        qpf_col = "qpf_mm" if "qpf_mm" in qdf.columns else "tp_mm"
        for qrow in qdf.itertuples(index=False):
            qpf_lookup[(str(qrow.station_id), pd.Timestamp(qrow.obs_time_utc))] = float(
                getattr(qrow, qpf_col)
            )

    storm_dates = sorted(pd.to_datetime(storms_df["obs_time_utc"], utc=True).dt.normalize().unique())
    forecast_frames: list[pd.DataFrame] = []

    for storm_day in storm_dates:
        valid_end = pd.Timestamp(storm_day, tz="UTC") if storm_day.tzinfo is None else storm_day
        t_naive = valid_end.tz_localize(None).to_pydatetime()
        era5_da = era5([t_naive], list(ERA5_VARIABLES))

        # Fetch fallback 24h ERA5 tp06 if base_qpf_df did not cover every station.
        tp_times = [t_naive - timedelta(hours=h) for h in (18, 12, 6, 0)]
        tp_da = era5(tp_times, ["tp06"])
        era5_lats = np.asarray(tp_da.coords["lat"].values, dtype=np.float64)
        era5_lons = np.asarray(tp_da.coords["lon"].values, dtype=np.float64)
        tp_sum_mm = np.sum(np.maximum(np.asarray(tp_da.values, dtype=np.float64)[:, 0], 0.0), axis=0) * 1000.0

        for member_id in range(int(n_members)):
            out_da = model(era5_da)
            out_vars = [str(v) for v in out_da.coords["variable"].values]
            lat2d = np.asarray(out_da.coords["lat"].values, dtype=np.float64)
            lon2d = np.asarray(out_da.coords["lon"].values, dtype=np.float64)
            lon2d_180 = ((lon2d + 180.0) % 360.0) - 180.0
            vals = np.asarray(out_da.values, dtype=np.float64).reshape(-1, len(out_vars), *lat2d.shape)[-1]

            sounding_rows: list[dict[str, Any]] = []
            for st in cat.stations:
                dist2 = (lat2d - st.lat) ** 2 + (lon2d_180 - st.lon) ** 2
                iy, ix = np.unravel_index(int(np.argmin(dist2)), lat2d.shape)
                pt = {var_name: float(vals[vi, iy, ix]) for vi, var_name in enumerate(out_vars)}

                base_qpf = qpf_lookup.get((st.station_id, valid_end))
                if base_qpf is None:
                    ilat = int(np.argmin(np.abs(era5_lats - st.lat)))
                    ilon = int(np.argmin(np.abs(era5_lons - (st.lon % 360.0))))
                    base_qpf = float(tp_sum_mm[ilat, ilon])

                sounding_rows.append(
                    corrdiff_hybrid_to_sounding_row(
                        pt,
                        base_qpf_mm=base_qpf,
                        station=st,
                        obs_time_utc=valid_end,
                        source=source,
                    )
                )

            forecast_frames.append(
                _soundings_to_canonical_forecasts(
                    pd.DataFrame(sounding_rows),
                    catalog=cat,
                    lead_hours=lead_hours,
                    source=source,
                    member_id=member_id,
                    ml_bundle=ml_bundle,
                    terrain_df=terrain_df,
                )
            )

    if not forecast_frames:
        return _empty_canonical_forecast_frame()
    return pd.concat(forecast_frames, ignore_index=True)
