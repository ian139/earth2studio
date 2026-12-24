"""Stage 2: Dense 12Z NBM backfill (every 3 days, WY2022-WY2026) for 15 regions.

Reuses the tested byte-range + pygrib lock helpers from snowfall.backtest.backfill,
handles NBM v4.0/v4.1/v4.2/v4.3 `.idx` differences, logs exact row counts per
cycle and lead time, and saves:
  - data/v3/nbm_daily_15r.parquet
  - data/v3/nbm_elev_15r.parquet
  - reports/nbm_backfill_audit_15r.csv
"""

from __future__ import annotations

import argparse
import concurrent.futures
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from snowfall.backtest.backfill import (
    _GridSampler,
    _decode_ranges,
    _fetch_nbm_cycle,
    _parse_noaa_idx,
    _pick_first,
    fetch_static_elevations,
)
from snowfall.v3.paths import REPORTS_DIR, V3_DATA_DIR, ensure_dirs

WINTER_RANGES: dict[int, tuple[str, str]] = {
    2022: ("2021-11-15", "2022-04-30"),
    2023: ("2022-11-15", "2023-04-30"),
    2024: ("2023-11-15", "2024-04-30"),
    2025: ("2024-11-15", "2025-04-30"),
    2026: ("2025-11-15", "2026-04-30"),
}


def nbm_version_for_ymd(init_ymd: str) -> str:
    if init_ymd < "20230117":
        return "v4.0"
    if init_ymd < "20240515":
        return "v4.1"
    if init_ymd < "20250519":
        return "v4.2"
    return "v4.3"


def cycle_dates(step_days: int = 3, water_years: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026)) -> list[str]:
    out: list[str] = []
    for wy in water_years:
        s, e = WINTER_RANGES[wy]
        d = date.fromisoformat(s)
        end = date.fromisoformat(e)
        while d <= end:
            out.append(d.strftime("%Y%m%d"))
            d += timedelta(days=step_days)
    return out


def _fetch_one_cycle_worker(args: tuple[str, list[dict]]) -> tuple[str, list[dict]]:
    init_ymd, st_records = args
    st_df = pd.DataFrame(st_records)
    lats = st_df["lat"].to_numpy(dtype=np.float64)
    lons = st_df["lon"].to_numpy(dtype=np.float64)
    sampler = _GridSampler(lats, lons)
    rows = _fetch_nbm_cycle(init_ymd, st_df, sampler)
    ver = nbm_version_for_ymd(init_ymd)
    for r in rows:
        r["nbm_version"] = ver
    return init_ymd, rows


def _fetch_nbm_static_elev_only(stations_df: pd.DataFrame) -> pd.DataFrame:
    """Fetch static NBM surface elevation (HGT:surface) for all stations."""
    url = "https://noaa-nbm-grib2-pds.s3.amazonaws.com/blend.20241215/12/core/blend.t12z.core.f024.co.grib2"
    idx = _parse_noaa_idx(url + ".idx")
    hit = _pick_first(idx, lambda r: r[3] == "HGT" and r[4] == "surface")
    if hit is None:
        # Fallback to backfill's static elevation helper (also works if HGT lives in core/f001)
        url0 = "https://noaa-nbm-grib2-pds.s3.amazonaws.com/blend.20241215/12/core/blend.t12z.core.f001.co.grib2"
        idx0 = _parse_noaa_idx(url0 + ".idx")
        hit0 = _pick_first(idx0, lambda r: r[3] == "HGT" and r[4] == "surface")
        if hit0 is None:
            return pd.DataFrame({"station_id": stations_df["station_id"], "nbm_elev_ft": np.nan})
        url, hit = url0, hit0
    sampler = _GridSampler(
        stations_df["lat"].to_numpy(dtype=np.float64),
        stations_df["lon"].to_numpy(dtype=np.float64),
    )
    res = _decode_ranges(url, [("hgt_m", hit[0], hit[1])], sampler)
    elev_m = res.get("hgt_m", np.full(len(stations_df), np.nan))
    return pd.DataFrame(
        {
            "station_id": stations_df["station_id"].to_numpy(),
            "nbm_elev_ft": elev_m * 3.28084,
        }
    )


def run_backfill_nbm(*, step_days: int = 3, workers: int = 6, resume: bool = True) -> pd.DataFrame:
    ensure_dirs()
    st_path = V3_DATA_DIR / "stations_15r.parquet"
    if not st_path.exists():
        raise FileNotFoundError(f"Missing {st_path}; run data_audit first.")
    stations_df = pd.read_parquet(st_path)
    st_records = stations_df[["station_id", "region", "lat", "lon"]].to_dict(orient="records")

    elev_path = V3_DATA_DIR / "nbm_elev_15r.parquet"
    if not elev_path.exists():
        print(f"[nbm-v3] Fetching static NBM elevation for {len(stations_df)} stations...", flush=True)
        elev_df = _fetch_nbm_static_elev_only(stations_df)
        elev_df.to_parquet(elev_path, index=False)

    cache_dir = V3_DATA_DIR / "nbm_cycles"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dates = cycle_dates(step_days=step_days)
    todo = [d for d in dates if not (resume and (cache_dir / f"{d}.parquet").exists())]
    print(
        f"[nbm-v3] Target cycles: {len(dates)} (step={step_days}d, WY2022-WY2026) | todo={len(todo)} | workers={workers}",
        flush=True,
    )

    t0 = time.monotonic()
    done = 0
    empty_cycles = []
    if todo:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_fetch_one_cycle_worker, (d, st_records)): d for d in todo}
            for fut in concurrent.futures.as_completed(futs):
                d = futs[fut]
                try:
                    ymd, rows = fut.result()
                except Exception as exc:
                    print(f"[nbm-v3] WARN {d} failed: {exc}", flush=True)
                    empty_cycles.append(d)
                    continue
                done += 1
                if rows:
                    pd.DataFrame(rows).to_parquet(cache_dir / f"{ymd}.parquet", index=False)
                else:
                    empty_cycles.append(ymd)
                if done % 25 == 0 or done == len(todo):
                    el = time.monotonic() - t0
                    print(f"[nbm-v3] Progress {done}/{len(todo)} ({el:.1f}s, empty={len(empty_cycles)})", flush=True)

    # Concatenate and audit EVERY cycle, lead, and station
    parts = []
    audit_rows = []
    n_st = len(stations_df)
    for d in dates:
        p = cache_dir / f"{d}.parquet"
        if not p.exists():
            audit_rows.append({"init_ymd": d, "nbm_version": nbm_version_for_ymd(d), "n_rows": 0, "n_leads": 0, "n_stations": 0, "has_snow_finite": 0, "has_p50_f24_48": 0, "status": "missing"})
            continue
        df_c = pd.read_parquet(p)
        n_leads = int(df_c["lead_hours"].nunique()) if len(df_c) else 0
        n_s = int(df_c["station_id"].nunique()) if len(df_c) else 0
        fin_snow = int(df_c["snow_in"].notna().sum()) if "snow_in" in df_c else 0
        f24_48 = df_c[df_c["lead_hours"] <= 48] if len(df_c) else df_c
        fin_p50 = int(f24_48["snow_p50_in"].notna().sum()) if "snow_p50_in" in f24_48 else 0
        status = "ok" if (n_leads == 11 and n_s == n_st and fin_snow == 11 * n_st) else "partial"
        audit_rows.append(
            {
                "init_ymd": d,
                "nbm_version": nbm_version_for_ymd(d),
                "n_rows": int(len(df_c)),
                "n_leads": n_leads,
                "n_stations": n_s,
                "has_snow_finite": fin_snow,
                "has_p50_f24_48": fin_p50,
                "status": status,
            }
        )
        parts.append(df_c)

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(REPORTS_DIR / "nbm_backfill_audit_15r.csv", index=False)

    full = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if not full.empty:
        full["init_time_utc"] = pd.to_datetime(full["init_time_utc"], utc=True)
        full["valid_end_utc"] = pd.to_datetime(full["valid_end_utc"], utc=True)
        full["lead_hours"] = full["lead_hours"].astype(int)
        full.to_parquet(V3_DATA_DIR / "nbm_daily_15r.parquet", index=False)

    print("\n=== NBM BACKFILL AUDIT BY VERSION ===", flush=True)
    print(audit_df.groupby(["nbm_version", "status"]).size().unstack(fill_value=0).to_string(), flush=True)
    print(f"Total rows: {len(full)} | Cycles ok: {int((audit_df['status']=='ok').sum())}/{len(dates)}", flush=True)
    return full


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step-days", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run_backfill_nbm(step_days=args.step_days, workers=args.workers)


if __name__ == "__main__":
    main()
