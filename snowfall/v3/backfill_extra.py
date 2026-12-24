"""Stage 4: Backfill HRRR (0-48h), GFS (1-11d), GEFS mean+spread (1-11d), and 18Z NBM timing check.

Uses the exact same station list (240 stations) and 3-day cycle schedule as Stage 2 NBM,
storing per-cycle parquet caches in data/v3/extra_cycles/ and logging row counts per source,
lead time, and station.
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
    _fetch_gfs_cycle,
    _fetch_hrrr_cycle,
    _parse_noaa_idx,
    _pick_first,
)
from snowfall.v3.backfill_nbm import cycle_dates
from snowfall.v3.paths import REPORTS_DIR, V3_DATA_DIR, ensure_dirs


def _fetch_gefs_cycle(init_ymd: str, stations_df: pd.DataFrame, sampler: _GridSampler) -> list[dict]:
    """Fetch 12Z GEFS 0.25-deg mean (geavg) + spread (gespr) 6h precip/snow/temp across f024..f264."""
    init_ts = pd.Timestamp(f"{init_ymd[:4]}-{init_ymd[4:6]}-{init_ymd[6:8]} 12:00:00", tz="UTC")
    n_st = len(stations_df)
    sids = stations_df["station_id"].tolist()
    regs = stations_df["region"].tolist()

    # 6h steps covering days 1..11 (f006..f264) for geavg and gespr; keep concise & fast
    # Note: GEFS pgrb2sp25 has 3h steps through f240 and 6h steps f240-f384; grab 6h APCP/CSNOW/TMP/WEASD
    def _one_fh(fh: int) -> tuple[int, dict[str, np.ndarray]]:
        fstr = f"{fh - 6}-{fh} hour acc fcst"
        cstr = f"{fh - 6}-{fh} hour ave fcst"
        out: dict[str, np.ndarray] = {}
        for kind, prefix in (("geavg", "gefs_avg"), ("gespr", "gefs_spr")):
            url = f"https://noaa-gefs-pds.s3.amazonaws.com/gefs.{init_ymd}/12/atmos/pgrb2sp25/{kind}.t12z.pgrb2s.0p25.f{fh:03d}"
            idx = _parse_noaa_idx(url + ".idx")
            if not idx:
                continue
            ranges = []
            h = _pick_first(idx, lambda r, fs=fstr: r[3] == "APCP" and r[4] == "surface" and fs in r[5])
            if h:
                ranges.append((f"{prefix}_apcp", h[0], h[1]))
            h = _pick_first(idx, lambda r, cs=cstr: r[3] == "CSNOW" and r[4] == "surface" and cs in r[5])
            if h:
                ranges.append((f"{prefix}_csnow", h[0], h[1]))
            if fh % 24 == 0:
                h = _pick_first(idx, lambda r: r[3] == "TMP" and r[4] == "2 m above ground")
                if h:
                    ranges.append((f"{prefix}_t2m_k", h[0], h[1]))
                h = _pick_first(idx, lambda r: r[3] == "WEASD" and r[4] == "surface")
                if h:
                    ranges.append((f"{prefix}_weasd", h[0], h[1]))
            if ranges:
                out.update(_decode_ranges(url, ranges, sampler))
        return fh, out

    fhs = list(range(6, 265, 6))
    fh_data: dict[int, dict[str, np.ndarray]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for fh, d in ex.map(_one_fh, fhs):
            fh_data[fh] = d

    rows: list[dict] = []
    for day in range(1, 12):
        sub_fhs = [day * 24 - 18, day * 24 - 12, day * 24 - 6, day * 24]
        valid_end = init_ts + pd.Timedelta(hours=24 * day)
        avg_apcp = np.zeros(n_st, dtype=np.float64)
        spr_apcp = np.zeros(n_st, dtype=np.float64)
        avg_snow = np.zeros(n_st, dtype=np.float64)
        spr_snow_sq = np.zeros(n_st, dtype=np.float64)
        has_any = np.zeros(n_st, dtype=bool)
        for fh in sub_fhs:
            d = fh_data.get(fh, {})
            if "gefs_avg_apcp" in d:
                ap = np.maximum(0.0, d["gefs_avg_apcp"]) / 25.4  # kg/m2 -> inches
                cs = np.clip(d.get("gefs_avg_csnow", np.zeros(n_st)), 0.0, 1.0)
                avg_apcp += ap
                # Simple 10:1 baseline liquid-snow proxy; downstream model learns SLR
                avg_snow += ap * cs * 10.0
                has_any |= np.isfinite(ap)
            if "gefs_spr_apcp" in d:
                sp = np.maximum(0.0, d["gefs_spr_apcp"]) / 25.4
                cs = np.clip(d.get("gefs_avg_csnow", np.zeros(n_st)), 0.0, 1.0)
                spr_apcp += sp * sp
                spr_snow_sq += (sp * cs * 10.0) ** 2
        d_end = fh_data.get(day * 24, {})
        t2m_c = d_end["gefs_avg_t2m_k"] - 273.15 if "gefs_avg_t2m_k" in d_end else np.full(n_st, np.nan)
        t2m_spr_c = d_end["gefs_spr_t2m_k"] if "gefs_spr_t2m_k" in d_end else np.full(n_st, np.nan)
        for i in range(n_st):
            if not has_any[i]:
                continue
            rows.append(
                {
                    "station_id": sids[i],
                    "region": regs[i],
                    "init_time_utc": init_ts,
                    "valid_end_utc": valid_end,
                    "lead_hours": 24 * day,
                    "gefs_avg_qpf_in": float(avg_apcp[i]),
                    "gefs_spr_qpf_in": float(np.sqrt(spr_apcp[i])),
                    "gefs_avg_snow10_in": float(avg_snow[i]),
                    "gefs_spr_snow10_in": float(np.sqrt(spr_snow_sq[i])),
                    "gefs_avg_t2m_c": float(t2m_c[i]) if np.isfinite(t2m_c[i]) else np.nan,
                    "gefs_spr_t2m_c": float(t2m_spr_c[i]) if np.isfinite(t2m_spr_c[i]) else np.nan,
                }
            )
    return rows


def _fetch_nbm_18z_cycle(init_ymd: str, stations_df: pd.DataFrame, sampler: _GridSampler) -> list[dict]:
    """Fetch 18Z NBM run aligned to the same 12Z-12Z valid windows (f018, f042, ..., f258)."""
    # 18Z day D -> 12Z day D+1 is f018 (6h chunks f006..f018 cover 18Z..12Z; f018..f258 match 12Z+24h..12Z+264h)
    init_18z = pd.Timestamp(f"{init_ymd[:4]}-{init_ymd[4:6]}-{init_ymd[6:8]} 18:00:00", tz="UTC")
    init_12z_ref = pd.Timestamp(f"{init_ymd[:4]}-{init_ymd[4:6]}-{init_ymd[6:8]} 12:00:00", tz="UTC")
    n_st = len(stations_df)
    sids = stations_df["station_id"].tolist()
    regs = stations_df["region"].tolist()

    def _one_fh(fh: int) -> tuple[int, np.ndarray | None]:
        url = f"https://noaa-nbm-grib2-pds.s3.amazonaws.com/blend.{init_ymd}/18/core/blend.t18z.core.f{fh:03d}.co.grib2"
        idx = _parse_noaa_idx(url + ".idx")
        if not idx:
            return fh, None
        f_str = f"{fh - 6}-{fh} hour acc fcst"
        hit = _pick_first(idx, lambda r, fs=f_str: r[3] == "ASNOW" and r[4] == "surface" and r[5] == fs and r[6] == "")
        if not hit:
            return fh, None
        res = _decode_ranges(url, [("asnow", hit[0], hit[1])], sampler)
        return fh, res.get("asnow")

    # Day 1 window ends at 12Z D+1 (f018 = 3x6h from 18Z); Days 2..11 end at f042..f258
    fhs = list(range(6, 259, 6))
    fh_map: dict[int, np.ndarray | None] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for fh, arr in ex.map(_one_fh, fhs):
            fh_map[fh] = arr

    rows = []
    for day in range(1, 12):
        end_fh = 24 * day - 6  # 18, 42, 66, ..., 258
        sub_fhs = [end_fh - 12, end_fh - 6, end_fh] if day == 1 else [end_fh - 18, end_fh - 12, end_fh - 6, end_fh]
        tot = np.zeros(n_st, dtype=np.float64)
        ok = False
        for fh in sub_fhs:
            a = fh_map.get(fh)
            if a is not None:
                tot += np.maximum(0.0, a) * 39.3700787  # m -> in
                ok = True
        if not ok:
            continue
        valid_end = init_12z_ref + pd.Timedelta(hours=24 * day)
        for i in range(n_st):
            rows.append(
                {
                    "station_id": sids[i],
                    "region": regs[i],
                    "init_time_utc": init_12z_ref,
                    "init_18z_utc": init_18z,
                    "valid_end_utc": valid_end,
                    "lead_hours": 24 * day,
                    "nbm18z_snow_in": float(tot[i]),
                }
            )
    return rows


def _worker(args: tuple[str, str, list[dict]]) -> tuple[str, list[dict]]:
    source, init_ymd, st_records = args
    st_df = pd.DataFrame(st_records)
    sampler = _GridSampler(st_df["lat"].to_numpy(dtype=np.float64), st_df["lon"].to_numpy(dtype=np.float64))
    if source == "hrrr":
        return init_ymd, _fetch_hrrr_cycle(init_ymd, st_df, sampler)
    if source == "gfs":
        return init_ymd, _fetch_gfs_cycle(init_ymd, st_df, sampler)
    if source == "gefs":
        return init_ymd, _fetch_gefs_cycle(init_ymd, st_df, sampler)
    if source == "nbm18z":
        return init_ymd, _fetch_nbm_18z_cycle(init_ymd, st_df, sampler)
    raise ValueError(f"Unknown source: {source}")


def run_backfill_extra(
    source: str,
    *,
    step_days: int = 3,
    workers: int = 6,
    water_years: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026),
) -> pd.DataFrame:
    ensure_dirs()
    stations_df = pd.read_parquet(V3_DATA_DIR / "stations_15r.parquet")
    st_records = stations_df[["station_id", "region", "lat", "lon"]].to_dict(orient="records")
    cache_dir = V3_DATA_DIR / "extra_cycles" / source
    cache_dir.mkdir(parents=True, exist_ok=True)
    dates = cycle_dates(step_days=step_days, water_years=water_years)
    todo = [d for d in dates if not (cache_dir / f"{d}.parquet").exists()]
    print(f"[extra:{source}] Target={len(dates)} | todo={len(todo)} | workers={workers}", flush=True)

    t0 = time.monotonic()
    done = 0
    empty = 0
    if todo:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_worker, (source, d, st_records)): d for d in todo}
            for fut in concurrent.futures.as_completed(futs):
                d = futs[fut]
                try:
                    ymd, rows = fut.result()
                except Exception as exc:
                    print(f"[extra:{source}] WARN {d}: {exc}", flush=True)
                    empty += 1
                    continue
                done += 1
                if rows:
                    pd.DataFrame(rows).to_parquet(cache_dir / f"{ymd}.parquet", index=False)
                else:
                    empty += 1
                if done % 25 == 0 or done == len(todo):
                    print(f"[extra:{source}] Progress {done}/{len(todo)} ({time.monotonic()-t0:.1f}s, empty={empty})", flush=True)

    parts = []
    for d in dates:
        p = cache_dir / f"{d}.parquet"
        if p.exists():
            parts.append(pd.read_parquet(p))
    full = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if not full.empty:
        full["init_time_utc"] = pd.to_datetime(full["init_time_utc"], utc=True)
        full["valid_end_utc"] = pd.to_datetime(full["valid_end_utc"], utc=True)
        full.to_parquet(V3_DATA_DIR / f"{source}_daily_15r.parquet", index=False)
    print(f"[extra:{source}] Saved {len(full)} rows from {len(parts)}/{len(dates)} cycles.", flush=True)
    return full


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["hrrr", "gfs", "gefs", "nbm18z"])
    parser.add_argument("--step-days", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--wys", default="2022,2023,2024,2025,2026")
    args = parser.parse_args()
    wys = tuple(int(x) for x in args.wys.split(","))
    run_backfill_extra(args.source, step_days=args.step_days, workers=args.workers, water_years=wys)


if __name__ == "__main__":
    main()
