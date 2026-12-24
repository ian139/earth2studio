"""Frozen model artifact (v1) and prospective live-forward forecast/score CLI.

Policy (frozen as of 2026-12-24):
  - Historical WY2024-WY2026 test set is treated as USED (never tuned on prospectively).
  - Region routing:
      wasatch, green_mountains, pacific_northwest -> frozen_model_v1 (direct 1/3/7/11d)
      colorado_rockies, sierra_california         -> nbm (+ empirical error range)
  - Prospective scoring ONLY evaluates forecasts archived before valid_end_utc.

Commands:
  uv run python -m snowfall.backtest.live_forward freeze
  uv run python -m snowfall.backtest.live_forward issue [--init-ymd YYYYMMDD]
  uv run python -m snowfall.backtest.live_forward score
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from snowfall.backtest.backfill import (
    GFS_LEADS_24H,
    HRRR_LEADS_24H,
    IFS_ENFO_LEADS,
    IFS_OPER_LEADS,
    NBM_LEADS_24H,
    _GridSampler,
    _fetch_gfs_cycle,
    _fetch_hrrr_cycle,
    _fetch_ifs_cycle,
    _fetch_nbm_cycle,
    fetch_static_elevations,
)
from snowfall.backtest.baselines_err import apply_nbm_err_range_table
from snowfall.backtest.eval_expansion import build_batch_dataset
from snowfall.backtest.expand import (
    BATCH1_FORECASTS_DIR,
    BATCH1_SPLITS_JSON,
    BATCH1_STATIONS_PARQUET,
    BATCH1_TRUTH_PARQUET,
)
from snowfall.backtest.pipeline import _rh_from_t_td, _stull_wet_bulb_c, build_pilot_dataset
from snowfall.backtest.score import REPORTS_DIR, _compute_crps_array, git_short_commit
from snowfall.backtest.site_current import build_site_current_windows
from snowfall.backtest.terrain_pilot import TERRAIN_PARQUET
from snowfall.backtest.truth import BACKTEST_DATA_DIR, BacktestStation, fetch_station_ghcn, load_truth
from snowfall.backtest.windows import (
    ALL_REGIONS,
    MODEL_REGIONS,
    NBM_ONLY_REGIONS,
    WINDOWS_DAYS,
    build_window_dataset,
    count_window_monotonicity_violations,
    enforce_window_monotonicity,
    fit_window_hurdle_model,
    predict_window_hurdle_model,
)

# v1 paths (immutable, preserved untouched)
FROZEN_JOBLIB = BACKTEST_DATA_DIR / "frozen_model_v1.joblib"
FROZEN_MANIFEST = BACKTEST_DATA_DIR / "frozen_model_v1_manifest.json"
LIVE_DIR = BACKTEST_DATA_DIR / "live_forward"
LIVE_FC_DIR = LIVE_DIR / "forecasts"
PROSPECTIVE_CSV = REPORTS_DIR / "prospective_scores.csv"

# v2 paths (never mixed with v1)
FROZEN_JOBLIB_V2 = BACKTEST_DATA_DIR / "frozen_model_v2.joblib"
FROZEN_MANIFEST_V2 = BACKTEST_DATA_DIR / "frozen_model_v2_manifest.json"
LIVE_FC_DIR_V2 = LIVE_DIR / "forecasts_v2"
PROSPECTIVE_CSV_V2 = REPORTS_DIR / "prospective_scores_v2.csv"

_V2_MONOTONIC_TRIPLETS: list[tuple[str, str, str, str | None]] = [
    ("snow_p10_in", "snow_p50_in", "snow_p90_in", "snow_in"),
    ("nbm_err_p10_in", "nbm_err_p50_in", "nbm_err_p90_in", "nbm_total_in"),
    ("routed_p10_in", "routed_p50_in", "routed_p90_in", "routed_snow_in"),
]

HISTORICAL_CUTOFF_UTC = "2026-05-31T23:59:59Z"
PROSPECTIVE_START_UTC = "2026-12-25T12:00:00Z"

# ECMWF finishes its 12Z run about 8 h after 12Z; later issues could no longer count as forecasts.
MAX_ISSUE_DELAY_H = 12.0
# Lead hours every station must have from each source before a forecast is archived.
_REQUIRED_LEADS: dict[str, tuple[int, ...]] = {
    "nbm": NBM_LEADS_24H,
    "hrrr": HRRR_LEADS_24H,
    "gfs": GFS_LEADS_24H,
    "ifs": (*IFS_OPER_LEADS, *IFS_ENFO_LEADS),
}


def _paths_for_version(version: str) -> tuple[Path, Path, Path, Path]:
    if version == "v1":
        return FROZEN_JOBLIB, FROZEN_MANIFEST, LIVE_FC_DIR, PROSPECTIVE_CSV
    if version == "v2":
        return FROZEN_JOBLIB_V2, FROZEN_MANIFEST_V2, LIVE_FC_DIR_V2, PROSPECTIVE_CSV_V2
    raise ValueError(f"Unsupported version: {version!r}")


def _check_issue_time(init_ymd: str, now: pd.Timestamp) -> None:
    init = pd.Timestamp(f"{init_ymd}T12:00:00Z")
    delay_h = (now - init).total_seconds() / 3600.0
    if not 0.0 <= delay_h <= MAX_ISSUE_DELAY_H:
        raise RuntimeError(
            f"Cycle {init_ymd}T12Z is {delay_h:.1f} h old; a forecast must be issued within {MAX_ISSUE_DELAY_H:.0f} h."
        )


def _check_complete(source: str, rows: list[dict[str, object]], station_ids: set[str]) -> None:
    """Archived forecasts are never rewritten, so a partial download must not become one."""
    got = {
        (r["station_id"], r["lead_hours"])
        for r in rows
        if all(np.isfinite(float(r[c])) for c in ("snow_in", "qpf_in", "t2m_c"))  # type: ignore[arg-type]
    }
    missing = {(s, lead) for s in station_ids for lead in _REQUIRED_LEADS[source]} - got
    if missing:
        leads = sorted({lead for _, lead in missing})
        raise RuntimeError(f"{source} is incomplete: {len(missing)} station-leads missing at hours {leads}")


def _load_verified_model(joblib_path: Path, manifest_path: Path) -> dict[str, Any]:
    want = json.loads(manifest_path.read_text(encoding="utf-8"))["joblib_sha256"]
    got = hashlib.sha256(joblib_path.read_bytes()).hexdigest()
    if got != want:
        raise RuntimeError(f"{joblib_path.name} does not match its manifest: {got} != {want}")
    return joblib.load(joblib_path)


def _load_all_stations() -> pd.DataFrame:
    p_st, _ = load_truth()
    b1_st = pd.read_parquet(BATCH1_STATIONS_PARQUET)
    return pd.concat([p_st, b1_st], ignore_index=True).drop_duplicates(subset=["station_id"]).reset_index(drop=True)


def _load_all_elevations(stations_df: pd.DataFrame) -> pd.DataFrame:
    p_el = pd.read_parquet(BACKTEST_DATA_DIR / "forecasts" / "grid_elevations.parquet")
    b1_el = pd.read_parquet(BATCH1_FORECASTS_DIR / "grid_elevations.parquet")
    return pd.concat([p_el, b1_el], ignore_index=True).drop_duplicates(subset=["station_id"]).reset_index(drop=True)


def _build_live_daily_features(
    nbm_df: pd.DataFrame,
    hrrr_df: pd.DataFrame,
    gfs_df: pd.DataFrame,
    ifs_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    elev_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build exact issue-time daily feature frame matching training schema (zero obs needed)."""
    df = nbm_df.rename(
        columns={
            "snow_in": "nbm_snow_in", "snow_p10_in": "nbm_p10_in", "snow_p50_in": "nbm_p50_in",
            "snow_p90_in": "nbm_p90_in", "qpf_in": "nbm_qpf_in", "t2m_c": "nbm_t2m_c",
            "slr": "nbm_slr", "snow_level_ft": "nbm_snow_level_ft", "gust_mph": "nbm_gust_mph",
        }
    ).drop(columns=["source"], errors="ignore")
    df["init_time_utc"] = pd.to_datetime(df["init_time_utc"], utc=True)
    df["valid_end_utc"] = pd.to_datetime(df["valid_end_utc"], utc=True)
    df["lead_hours"] = df["lead_hours"].astype(int)
    keys = ["station_id", "init_time_utc", "valid_end_utc"]

    def _join(src_df: pd.DataFrame, col_map: dict[str, str]) -> None:
        nonlocal df
        if src_df.empty:
            return
        sub = src_df.copy()
        sub["init_time_utc"] = pd.to_datetime(sub["init_time_utc"], utc=True)
        sub["valid_end_utc"] = pd.to_datetime(sub["valid_end_utc"], utc=True)
        keep = keys + [c for c in col_map if c in sub.columns]
        df = df.merge(sub[keep].rename(columns=col_map).drop_duplicates(subset=keys), on=keys, how="left")

    _join(hrrr_df, {
        "snow_in": "hrrr_snow_in", "qpf_in": "hrrr_qpf_in", "weasd_in": "hrrr_weasd_in",
        "t2m_c": "hrrr_t2m_c", "d2m_c": "hrrr_d2m_c", "csnow": "hrrr_csnow",
    })
    _join(gfs_df, {
        "snow_in": "gfs_snow_in", "qpf_in": "gfs_qpf_in", "dweasd_in": "gfs_dweasd_in",
        "csnow": "gfs_csnow", "t2m_c": "gfs_t2m_c", "d2m_c": "gfs_d2m_c", "rh2m": "gfs_rh2m",
        "t850": "gfs_t850_k", "t700": "gfs_t700_k", "rh700": "gfs_rh700",
        "u700": "gfs_u700", "v700": "gfs_v700", "w700": "gfs_w700",
    })
    _join(ifs_df, {
        "snow_in": "ifs_snow_in", "qpf_in": "ifs_qpf_in", "t2m_c": "ifs_t2m_c",
        "d2m_c": "ifs_d2m_c", "u10m": "ifs_u10m", "v10m": "ifs_v10m",
        "t850": "ifs_t850_k", "t700": "ifs_t700_k", "r700": "ifs_rh700",
        "u700": "ifs_u700", "v700": "ifs_v700", "w700": "ifs_w700",
    })

    st_meta = stations_df[["station_id", "elevation_ft"]].merge(
        elev_df[["station_id", "nbm_elev_ft", "gfs_elev_ft", "ifs_elev_ft"]], on="station_id", how="left"
    )
    if TERRAIN_PARQUET.exists():
        st_meta = st_meta.merge(pd.read_parquet(TERRAIN_PARQUET), on="station_id", how="left")
    df = df.merge(st_meta, on="station_id", how="left")

    df["dz_nbm_ft"] = df["elevation_ft"] - df["nbm_elev_ft"]
    df["dz_gfs_ft"] = df["elevation_ft"] - df["gfs_elev_ft"]
    df["dz_ifs_ft"] = df["elevation_ft"] - df["ifs_elev_ft"]
    df["elev_minus_sl_ft"] = df["elevation_ft"] - df["nbm_snow_level_ft"]

    rh_hrrr = _rh_from_t_td(df["hrrr_t2m_c"].to_numpy(), df["hrrr_d2m_c"].to_numpy()) if {"hrrr_t2m_c", "hrrr_d2m_c"}.issubset(df.columns) else np.full(len(df), np.nan)
    rh_ifs = _rh_from_t_td(df["ifs_t2m_c"].to_numpy(), df["ifs_d2m_c"].to_numpy()) if {"ifs_t2m_c", "ifs_d2m_c"}.issubset(df.columns) else np.full(len(df), np.nan)
    rh_gfs = df["gfs_rh2m"].to_numpy() if "gfs_rh2m" in df.columns else np.full(len(df), np.nan)
    rh_best = np.where(np.isfinite(rh_hrrr), rh_hrrr, np.where(np.isfinite(rh_ifs), rh_ifs, np.where(np.isfinite(rh_gfs), rh_gfs, 75.0)))
    df["t2m_adj_c"] = df["nbm_t2m_c"] - 0.0020 * np.nan_to_num(df["dz_nbm_ft"], nan=0.0)
    df["tw2m_c"] = _stull_wet_bulb_c(df["t2m_adj_c"].to_numpy(), rh_best)

    def _pref(a: str, b: str) -> np.ndarray:
        ha, hb = a in df.columns, b in df.columns
        if ha and hb:
            return np.where(df[a].notna(), df[a], df[b])
        return df[a].to_numpy(dtype=np.float64) if ha else (df[b].to_numpy(dtype=np.float64) if hb else np.full(len(df), np.nan))

    df["t700_c"] = _pref("ifs_t700_k", "gfs_t700_k") - 273.15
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
    df["nbm_spread_in"] = df["nbm_p90_in"] - df["nbm_p10_in"]

    doy = df["valid_end_utc"].dt.dayofyear.to_numpy(dtype=np.float64)
    df["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)
    return df


def freeze_model_v1(alphas: dict[int, float] | None = None) -> dict[str, Any]:
    """Freeze direct 1/3/7/11d models on ALL historical WY2024-WY2026 data (cutoff 2026-05-31)."""
    if alphas is None:
        alphas = {1: 0.0, 3: 0.0, 7: 0.0, 11: 0.0}

    p_df = build_pilot_dataset()
    b1_df = build_batch_dataset(
        BATCH1_STATIONS_PARQUET, BATCH1_TRUTH_PARQUET, BATCH1_SPLITS_JSON, BATCH1_FORECASTS_DIR
    )
    all_hist = pd.concat([p_df, b1_df], ignore_index=True)
    all_hist = all_hist[pd.to_datetime(all_hist["valid_end_utc"], utc=True) <= pd.Timestamp(HISTORICAL_CUTOFF_UTC)].copy()

    bundles: dict[int, dict[str, Any]] = {}
    for w in WINDOWS_DAYS:
        wdf = build_window_dataset(all_hist, w, require_obs=True)
        print(f"[freeze] Fitting window W={w}d on {len(wdf)} historical rows (alpha={alphas[w]})", flush=True)
        bundles[w] = fit_window_hurdle_model(wdf, window_days=w, bigstorm_alpha=alphas[w])

    payload = {
        "version": "frozen_model_v1",
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "historical_cutoff_utc": HISTORICAL_CUTOFF_UTC,
        "prospective_start_utc": PROSPECTIVE_START_UTC,
        "routing": {
            **{r: "frozen_model_v1" for r in MODEL_REGIONS},
            **{r: "nbm" for r in NBM_ONLY_REGIONS},
        },
        "alphas": alphas,
        "windows": bundles,
    }
    BACKTEST_DATA_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, FROZEN_JOBLIB, compress=3)
    sha256 = hashlib.sha256(FROZEN_JOBLIB.read_bytes()).hexdigest()

    manifest = {
        "version": "frozen_model_v1",
        "frozen_at_utc": payload["frozen_at_utc"],
        "git_commit": git_short_commit(),
        "joblib_path": str(FROZEN_JOBLIB),
        "joblib_sha256": sha256,
        "historical_cutoff_utc": HISTORICAL_CUTOFF_UTC,
        "prospective_start_utc": PROSPECTIVE_START_UTC,
        "routing": payload["routing"],
        "bigstorm_alphas": {str(k): v for k, v in alphas.items()},
        "windows_days": list(WINDOWS_DAYS),
        "features_by_window": {str(w): bundles[w]["feat_cols"] for w in WINDOWS_DAYS},
    }
    FROZEN_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[freeze] Wrote {FROZEN_JOBLIB} (sha256={sha256[:16]}...)", flush=True)
    return manifest


def freeze_model_v2(
    *,
    train_scope: str = "all_5",
    storm_weight: float = 0.50,
    storm_thr: float = 3.0,
    alphas: dict[int, float] | None = None,
) -> dict[str, Any]:
    """Freeze v2 direct 1/3/7/11d models (monotonicity + distributional storm fix + PNW->NBM)."""
    if alphas is None:
        alphas = {1: 0.0, 3: 0.0, 7: 0.0, 11: 0.0}
    if train_scope not in ("all_5", "model_regions_only"):
        raise ValueError(f"Invalid train_scope: {train_scope!r}")

    p_df = build_pilot_dataset()
    b1_df = build_batch_dataset(
        BATCH1_STATIONS_PARQUET, BATCH1_TRUTH_PARQUET, BATCH1_SPLITS_JSON, BATCH1_FORECASTS_DIR
    )
    all_hist = pd.concat([p_df, b1_df], ignore_index=True)
    all_hist = all_hist[pd.to_datetime(all_hist["valid_end_utc"], utc=True) <= pd.Timestamp(HISTORICAL_CUTOFF_UTC)].copy()
    if train_scope == "model_regions_only":
        all_hist = all_hist[all_hist["region"].isin(MODEL_REGIONS)].copy()

    bundles: dict[int, dict[str, Any]] = {}
    for w in WINDOWS_DAYS:
        wdf = build_window_dataset(all_hist, w, require_obs=True)
        print(
            f"[freeze-v2] Fitting window W={w}d on {len(wdf)} rows "
            f"(scope={train_scope}, storm_weight={storm_weight}, storm_thr={storm_thr}, alpha={alphas[w]})",
            flush=True,
        )
        bundles[w] = fit_window_hurdle_model(wdf, window_days=w, bigstorm_alpha=alphas[w])
        # Always fit nbm_err_table on ALL 5 regions so CO/Sierra/PNW have complete empirical ranges.
        if train_scope == "model_regions_only":
            full_hist = pd.concat([p_df, b1_df], ignore_index=True)
            full_hist = full_hist[pd.to_datetime(full_hist["valid_end_utc"], utc=True) <= pd.Timestamp(HISTORICAL_CUTOFF_UTC)].copy()
            full_wdf = build_window_dataset(full_hist, w, require_obs=True)
            from snowfall.backtest.baselines_err import fit_nbm_err_range_table
            bundles[w]["nbm_err_table"] = fit_nbm_err_range_table(
                full_wdf, target_col="obs_total_in", nbm_col="nbm_total_in",
                group_col=None, window_days=w,
            )

    routing = {
        **{r: "frozen_model_v2" for r in MODEL_REGIONS},
        **{r: "nbm" for r in NBM_ONLY_REGIONS},
    }
    payload = {
        "version": "frozen_model_v2",
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "historical_cutoff_utc": HISTORICAL_CUTOFF_UTC,
        "prospective_start_utc": PROSPECTIVE_START_UTC,
        "routing": routing,
        "train_scope": train_scope,
        "storm_weight": float(storm_weight),
        "storm_thr": float(storm_thr),
        "monotonic_across_windows": True,
        "storm_fix_shifts_quantiles": True,
        "alphas": alphas,
        "windows": bundles,
    }
    BACKTEST_DATA_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, FROZEN_JOBLIB_V2, compress=3)
    sha256 = hashlib.sha256(FROZEN_JOBLIB_V2.read_bytes()).hexdigest()

    manifest = {
        "version": "frozen_model_v2",
        "frozen_at_utc": payload["frozen_at_utc"],
        "git_commit": git_short_commit(),
        "joblib_path": str(FROZEN_JOBLIB_V2),
        "joblib_sha256": sha256,
        "joblib_bytes": FROZEN_JOBLIB_V2.stat().st_size,
        "historical_cutoff_utc": HISTORICAL_CUTOFF_UTC,
        "prospective_start_utc": PROSPECTIVE_START_UTC,
        "routing": routing,
        "train_scope": train_scope,
        "storm_weight": float(storm_weight),
        "storm_thr": float(storm_thr),
        "monotonic_across_windows": True,
        "storm_fix_shifts_quantiles": True,
        "bigstorm_alphas": {str(k): v for k, v in alphas.items()},
        "windows_days": list(WINDOWS_DAYS),
        "features_by_window": {str(w): bundles[w]["feat_cols"] for w in WINDOWS_DAYS},
    }
    FROZEN_MANIFEST_V2.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[freeze-v2] Wrote {FROZEN_JOBLIB_V2} ({manifest['joblib_bytes']} bytes, sha256={sha256[:16]}...)", flush=True)
    return manifest


def issue_live_forecast(init_ymd: str | None = None, *, version: str = "v2") -> Path:
    """Fetch today's live 12Z NBM/HRRR/GFS/IFS cycle and write immutable prospective forecast."""
    joblib_path, manifest_path, fc_dir, _ = _paths_for_version(version)
    if not joblib_path.exists():
        raise SystemExit(f"Frozen model missing: {joblib_path}. Run `freeze --version {version}` first.")
    bundle = _load_verified_model(joblib_path, manifest_path)
    routing: dict[str, str] = bundle["routing"]
    storm_weight = float(bundle.get("storm_weight", 0.50))
    storm_thr = float(bundle.get("storm_thr", 3.0))

    if init_ymd is None:
        init_ymd = datetime.now(timezone.utc).strftime("%Y%m%d")
    cycle_id = f"{init_ymd}T12Z"
    fc_dir.mkdir(parents=True, exist_ok=True)
    out_path = fc_dir / f"{cycle_id}.parquet"
    if out_path.exists():
        print(f"[live-{version}] Snapshot already exists (immutable): {out_path}", flush=True)
        return out_path
    _check_issue_time(init_ymd, pd.Timestamp.now(tz="UTC"))

    stations_df = _load_all_stations()
    elev_df = _load_all_elevations(stations_df)
    lats = stations_df["lat"].to_numpy(dtype=np.float64)
    lons = stations_df["lon"].to_numpy(dtype=np.float64)

    print(f"[live-{version}] Fetching live cycle {cycle_id} for {len(stations_df)} stations...", flush=True)
    nbm_rows = _fetch_nbm_cycle(init_ymd, stations_df, _GridSampler(lats, lons))
    hrrr_rows = _fetch_hrrr_cycle(init_ymd, stations_df, _GridSampler(lats, lons))
    gfs_rows = _fetch_gfs_cycle(init_ymd, stations_df, _GridSampler(lats, lons))
    ifs_rows = _fetch_ifs_cycle(init_ymd, stations_df, _GridSampler(lats, lons))
    print(
        f"[live-{version}] Rows fetched: nbm={len(nbm_rows)} hrrr={len(hrrr_rows)} gfs={len(gfs_rows)} ifs={len(ifs_rows)}",
        flush=True,
    )

    station_ids = set(stations_df["station_id"])
    for source, rows in (("nbm", nbm_rows), ("hrrr", hrrr_rows), ("gfs", gfs_rows), ("ifs", ifs_rows)):
        _check_complete(source, rows, station_ids)

    daily = _build_live_daily_features(
        pd.DataFrame(nbm_rows), pd.DataFrame(hrrr_rows),
        pd.DataFrame(gfs_rows), pd.DataFrame(ifs_rows),
        stations_df, elev_df,
    )

    issued_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    window_preds: list[pd.DataFrame] = []
    for w in WINDOWS_DAYS:
        wdf = build_window_dataset(daily, w, require_obs=False)
        if wdf.empty:
            continue
        wb = bundle["windows"][w]
        mp = predict_window_hurdle_model(
            wb, wdf, anchor_nbm_storms=True, storm_thr=storm_thr, storm_weight=storm_weight
        )
        err_pt, err_p10, err_p50, err_p90 = apply_nbm_err_range_table(
            wb["nbm_err_table"], wdf, nbm_col="nbm_total_in"
        )
        mp["nbm_total_in"] = wdf["nbm_total_in"].to_numpy(dtype=np.float64)
        mp["nbm_err_p10_in"] = err_p10
        mp["nbm_err_p50_in"] = err_p50
        mp["nbm_err_p90_in"] = err_p90

        # Attach site_current forecast and range (exact production formula)
        sc = build_site_current_windows(daily, w).rename(
            columns={
                "snow_in": "site_snow_in",
                "snow_p10_in": "site_p10_in",
                "snow_p50_in": "site_p50_in",
                "snow_p90_in": "site_p90_in",
            }
        )
        mp = mp.merge(sc, on=["station_id", "init_time_utc"], how="left")

        mp["routed_model"] = mp["region"].map(lambda r: routing.get(str(r), "nbm"))
        is_nbm = mp["routed_model"] == "nbm"
        mp["routed_snow_in"] = np.where(is_nbm, err_pt, mp["snow_in"])
        mp["routed_p10_in"] = np.where(is_nbm, err_p10, mp["snow_p10_in"])
        mp["routed_p50_in"] = np.where(is_nbm, err_p50, mp["snow_p50_in"])
        mp["routed_p90_in"] = np.where(is_nbm, err_p90, mp["snow_p90_in"])
        mp["model_version"] = version
        mp["cycle_id"] = cycle_id
        mp["issued_at_utc"] = issued_at
        window_preds.append(mp)

    full = pd.concat(window_preds, ignore_index=True)
    if version == "v2":
        full = enforce_window_monotonicity(full, triplets=_V2_MONOTONIC_TRIPLETS)
        viols = count_window_monotonicity_violations(full, triplets=_V2_MONOTONIC_TRIPLETS)
        if viols != 0:
            raise RuntimeError(f"v2 live forecast failed monotonicity check: {viols} violations!")
        if full[["site_p10_in", "site_p50_in", "site_p90_in"]].isna().any().any():
            raise RuntimeError("v2 live forecast has NaN site_current columns!")

    full.to_parquet(out_path, index=False)
    print(f"[live-{version}] Archived prospective forecast: {out_path} ({len(full)} rows, 0 monotonicity violations)", flush=True)
    return out_path


def _forecast_crps(g: pd.DataFrame, prefix: str, point_col: str) -> np.ndarray:
    """CRPS of one forecast in an archived snapshot, which also holds the raw model's ``snow_*`` columns."""
    return _compute_crps_array(
        pd.DataFrame(
            {
                "obs_snow_in": g["obs_snow_in"],
                "snow_in": g[point_col],
                **{f"snow_p{q}_in": g[f"{prefix}_p{q}_in"] for q in (10, 50, 90)},
            }
        )
    )


def score_prospective(*, version: str = "v2") -> pd.DataFrame:
    """Score matured prospective forecasts for a single version (never mixing v1 and v2)."""
    _, _, fc_dir, out_csv = _paths_for_version(version)
    fc_files = sorted(fc_dir.glob("*.parquet"))
    if not fc_files:
        print(f"[prospective-{version}] No archived live forecasts yet in {fc_dir}.")
        return pd.DataFrame()
    fc = pd.concat([pd.read_parquet(p) for p in fc_files], ignore_index=True)
    fc["init_time_utc"] = pd.to_datetime(fc["init_time_utc"], utc=True)
    fc["valid_end_utc"] = pd.to_datetime(fc["valid_end_utc"], utc=True)

    now_utc = pd.Timestamp.now(tz="UTC")
    mature = fc[(fc["valid_end_utc"] >= pd.Timestamp(PROSPECTIVE_START_UTC)) & (fc["valid_end_utc"] <= now_utc)]
    if mature.empty:
        summary = pd.DataFrame(
            [
                {
                    "model_version": version,
                    "status": "awaiting_observations",
                    "archived_cycles": len(fc_files),
                    "total_forecast_rows": int(len(fc)),
                    "earliest_valid_end_utc": str(fc["valid_end_utc"].min()),
                    "has_site_current": bool({"site_p10_in", "site_p50_in", "site_p90_in"}.issubset(fc.columns)),
                    "checked_at_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "n_mature_rows": 0,
                }
            ]
        )
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out_csv, index=False)
        print(
            f"[prospective-{version}] 0 mature windows yet (earliest valid_end: {fc['valid_end_utc'].min()}). "
            f"Archived {len(fc_files)} cycle(s), {len(fc)} rows -> {out_csv}"
        )
        return summary

    # Fetch fresh GHCN daily obs for stations with mature windows
    stations_df = _load_all_stations()
    obs_frames = []
    failed: list[str] = []
    start_s = mature["init_time_utc"].min().strftime("%Y-%m-%d")
    end_s = mature["valid_end_utc"].max().strftime("%Y-%m-%d")
    for st in stations_df.itertuples(index=False):
        try:
            _, df_obs = fetch_station_ghcn(
                BacktestStation(st.station_id, st.name, st.region, float(st.elevation_ft)),
                date_start=start_s, date_end=end_s,
            )
            obs_frames.append(df_obs.loc[df_obs["qc_passed"]])
        except (OSError, KeyError, ValueError) as exc:
            failed.append(f"{st.station_id} ({exc})")
    if failed:
        print(f"[prospective-{version}] No observations from {len(failed)} stations: {', '.join(failed)}", flush=True)
    if not obs_frames:
        print(f"[prospective-{version}] Failed to fetch GHCN observations.")
        return pd.DataFrame()
    obs_all = pd.concat(obs_frames, ignore_index=True)
    obs_all["valid_end_utc"] = pd.to_datetime(obs_all["valid_end_utc"], utc=True)

    has_site = {"site_p10_in", "site_p50_in", "site_p90_in"}.issubset(mature.columns)
    rows = []
    for (rg, w), grp in mature.groupby(["region", "window_days"], sort=True):
        obs_tots = []
        for r in grp.itertuples(index=False):
            t0 = r.init_time_utc
            t1 = r.valid_end_utc
            o = obs_all[(obs_all["station_id"] == r.station_id) & (obs_all["valid_end_utc"] > t0) & (obs_all["valid_end_utc"] <= t1)]
            obs_tots.append(float(o["obs_snow_in"].sum()) if len(o) == int(w) else np.nan)
        g = grp.copy()
        g["obs_snow_in"] = obs_tots
        g = g[np.isfinite(g["obs_snow_in"])]
        if g.empty:
            continue
        c_rt = _forecast_crps(g, "routed", "routed_snow_in")
        c_er = _forecast_crps(g, "nbm_err", "nbm_total_in")
        c_nb = np.abs(g["nbm_total_in"].to_numpy() - g["obs_snow_in"].to_numpy())
        rec: dict[str, object] = {
            "model_version": version,
            "region": rg, "window_days": int(w), "routed_model": g["routed_model"].iloc[0],
            "n_pairs": len(g),
            "crps_routed": round(float(c_rt.mean()), 4),
            "crps_nbm": round(float(c_nb.mean()), 4),
            "crps_nbm_err": round(float(c_er.mean()), 4),
            "skill_vs_nbm": round(1.0 - float(c_rt.sum() / c_nb.sum()), 4) if c_nb.sum() > 0 else None,
            "skill_vs_nbm_err": round(1.0 - float(c_rt.sum() / c_er.sum()), 4) if c_er.sum() > 0 else None,
        }
        if has_site and g["site_p50_in"].notna().all():
            c_sc = _forecast_crps(g, "site", "site_p50_in")
            rec["crps_site_current"] = round(float(c_sc.mean()), 4)
            rec["skill_vs_site_current"] = round(1.0 - float(c_rt.sum() / c_sc.sum()), 4) if c_sc.sum() > 0 else None
            rec["skill_nbm_err_vs_site_current"] = round(1.0 - float(c_er.sum() / c_sc.sum()), 4) if c_sc.sum() > 0 else None
        rows.append(rec)
    out = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    print(out.to_string(index=False))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["freeze", "issue", "score"])
    parser.add_argument("--version", choices=["v1", "v2"], default="v2")
    parser.add_argument("--init-ymd", default=None)
    parser.add_argument("--train-scope", choices=["all_5", "model_regions_only"], default="all_5")
    parser.add_argument("--storm-weight", type=float, default=0.50)
    parser.add_argument("--storm-thr", type=float, default=3.0)
    args = parser.parse_args()
    if args.cmd == "freeze":
        if args.version == "v1":
            freeze_model_v1()
        else:
            freeze_model_v2(
                train_scope=args.train_scope,
                storm_weight=args.storm_weight,
                storm_thr=args.storm_thr,
            )
    elif args.cmd == "issue":
        issue_live_forecast(init_ymd=args.init_ymd, version=args.version)
    else:
        score_prospective(version=args.version)


if __name__ == "__main__":
    main()
