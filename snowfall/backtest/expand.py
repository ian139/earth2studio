"""Discover, QC, and freeze direct GHCN-Daily SNOW truth for expansion batches."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from snowfall.backtest.truth import BACKTEST_DATA_DIR, BacktestStation, fetch_station_ghcn
from snowfall.regions import NA_REGIONS

GHCN_STATIONS_URL = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt"
GHCN_INVENTORY_URL = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-inventory.txt"

BATCH1_REGIONS: tuple[str, ...] = (
    "colorado_rockies",
    "sierra_california",
    "pacific_northwest",
)

BATCH1_STATIONS_PARQUET = BACKTEST_DATA_DIR / "batch1_stations.parquet"
BATCH1_TRUTH_PARQUET = BACKTEST_DATA_DIR / "batch1_truth_daily.parquet"
BATCH1_SPLITS_JSON = BACKTEST_DATA_DIR / "batch1_splits.json"
BATCH1_FORECASTS_DIR = BACKTEST_DATA_DIR / "forecasts_batch1"


def discover_region_snow_stations(
    region_ids: Sequence[str],
    *,
    per_region_target: int = 9,
    min_snow_days: int = 40,
    min_candidates: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Find highest-elevation active GHCN SNOW stations per region and freeze truth/splits."""
    req_s = urllib.request.Request(GHCN_STATIONS_URL, headers={"User-Agent": "earth2studio/1.0"})
    sta_text = urllib.request.urlopen(req_s, timeout=30).read().decode("utf-8", "ignore")

    # Tighter ski-belt elevation floors so we sample real mountain snow stations, not desert valleys.
    elev_floor_m = {
        "colorado_rockies": 2300.0,
        "sierra_california": 1400.0,
        "pacific_northwest": 700.0,
        "northern_rockies": 1400.0,
        "northern_new_england": 300.0,
        "ny_catskills_adirondacks": 350.0,
    }

    in_box: dict[str, tuple[str, float, float, float, str]] = {}
    for line in sta_text.splitlines():
        sid = line[0:11].strip()
        try:
            lat = float(line[12:20])
            lon = float(line[21:30])
            elev = float(line[31:37])
        except ValueError:
            continue
        name = line[41:71].strip()
        for rid in region_ids:
            spec = NA_REGIONS[rid]
            (s_lat, w_lon), (n_lat, e_lon) = spec.bounds
            if s_lat <= lat <= n_lat and w_lon <= lon <= e_lon and elev >= elev_floor_m.get(rid, 300.0):
                in_box[sid] = (rid, lat, lon, elev, name)
                break

    req_i = urllib.request.Request(GHCN_INVENTORY_URL, headers={"User-Agent": "earth2studio/1.0"})
    inv_text = urllib.request.urlopen(req_i, timeout=30).read().decode("utf-8", "ignore")

    candidates: dict[str, list[tuple[float, str, float, str]]] = {r: [] for r in region_ids}
    for line in inv_text.splitlines():
        sid = line[0:11].strip()
        if sid not in in_box:
            continue
        elem = line[31:35].strip()
        if elem != "SNOW":
            continue
        try:
            y1 = int(line[36:40])
            y2 = int(line[41:45])
        except ValueError:
            continue
        if y1 <= 2023 and y2 >= 2025:
            rid, lat, lon, elev, name = in_box[sid]
            candidates[rid].append((-elev, sid, elev, name))

    chosen_metas: list[dict[str, object]] = []
    chosen_frames: list[pd.DataFrame] = []
    held_out: list[str] = []

    for rid in region_ids:
        pool = sorted(candidates[rid])[:min_candidates]
        print(f"[discover] {rid}: {len(candidates[rid])} active SNOW candidates, probing top {len(pool)}", flush=True)
        picked: list[tuple[dict[str, object], pd.DataFrame, int]] = []
        for _, sid, elev_m, name in pool:
            if len(picked) >= per_region_target:
                break
            try:
                meta, df = fetch_station_ghcn(BacktestStation(sid, name, rid, elev_m * 3.28084))
            except Exception:
                continue
            kept = df.loc[df["qc_passed"]].copy()
            # Filter to winter months (Nov-Apr) for snow-day threshold check
            w = kept[kept["valid_end_utc"].dt.month.isin([11, 12, 1, 2, 3, 4])]
            # Must have coverage in both dev (WY24-25) and test (WY26)
            wys = set(w["water_year"].unique().tolist())
            n_sd = int(w["is_snow_day"].sum())
            if n_sd >= min_snow_days and 2024 in wys and 2025 in wys and 2026 in wys:
                picked.append((meta, kept, n_sd))
                print(f"  + {sid} ({meta['elevation_ft']:.0f} ft, {name}): {len(w)} winter rows, {n_sd} snow days", flush=True)
        if len(picked) < 5:
            raise RuntimeError(f"Region {rid} only found {len(picked)} valid SNOW stations (<5)")
        # Sort by elevation and hold out 2 stratified stations (e.g. rank 1 and ~2/3 down)
        picked.sort(key=lambda x: float(x[0]["elevation_ft"]), reverse=True)
        ho_idxs = sorted({1, max(2, (2 * len(picked)) // 3)})
        for idx, (meta, kept, _) in enumerate(picked):
            chosen_metas.append(meta)
            chosen_frames.append(kept)
            if idx in ho_idxs:
                held_out.append(str(meta["station_id"]))

    stations_df = pd.DataFrame(chosen_metas)
    truth_df = pd.concat(chosen_frames, ignore_index=True).sort_values(
        ["region", "station_id", "valid_end_utc"]
    ).reset_index(drop=True)

    splits_spec: dict[str, object] = {
        "schema": "batch1_splits_v1",
        "regions": list(region_ids),
        "winter_months": [11, 12, 1, 2, 3, 4],
        "dev_water_years": [2024, 2025],
        "test_water_years": [2026],
        "held_out_stations": held_out,
        "rules": {
            "dev": "winter AND water_year in {2024, 2025} AND station_id not in held_out_stations",
            "test": "winter AND (water_year == 2026 OR station_id in held_out_stations)",
        },
    }
    return stations_df, truth_df, splits_spec


def assign_batch_split(df: pd.DataFrame, splits_spec: dict[str, object]) -> pd.Series:
    held_out = set(splits_spec["held_out_stations"])  # type: ignore[arg-type]
    dev_wys = set(splits_spec["dev_water_years"])  # type: ignore[arg-type]
    test_wys = set(splits_spec["test_water_years"])  # type: ignore[arg-type]
    winter_months = set(splits_spec["winter_months"])  # type: ignore[arg-type]

    dt = pd.to_datetime(df["valid_end_utc"], utc=True)
    months = dt.dt.month
    wys = df["water_year"].astype(int) if "water_year" in df.columns else (dt.dt.year + (dt.dt.month >= 10).astype(int))
    in_w = months.isin(winter_months)
    is_ho = df["station_id"].astype(str).isin(held_out)
    out = np.where(in_w & (wys.isin(test_wys) | is_ho), "test", np.where(in_w & wys.isin(dev_wys) & (~is_ho), "dev", "excluded"))
    return pd.Series(out, index=df.index, name="split")


def build_batch1_truth(*, force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    BACKTEST_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if (
        not force
        and BATCH1_STATIONS_PARQUET.exists()
        and BATCH1_TRUTH_PARQUET.exists()
        and BATCH1_SPLITS_JSON.exists()
    ):
        return (
            pd.read_parquet(BATCH1_STATIONS_PARQUET),
            pd.read_parquet(BATCH1_TRUTH_PARQUET),
            json.loads(BATCH1_SPLITS_JSON.read_text(encoding="utf-8")),
        )

    st, tr, sp = discover_region_snow_stations(BATCH1_REGIONS, per_region_target=9, min_snow_days=40)
    st.to_parquet(BATCH1_STATIONS_PARQUET, index=False)
    tr.to_parquet(BATCH1_TRUTH_PARQUET, index=False)
    BATCH1_SPLITS_JSON.write_text(json.dumps(sp, indent=2) + "\n", encoding="utf-8")
    return st, tr, sp


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["truth", "backfill"])
    parser.add_argument("--sources", default="nbm,hrrr,gfs,ifs")
    parser.add_argument("--stride-days", type=int, default=6)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    st, tr, sp = build_batch1_truth(force=args.force)
    if args.cmd == "truth":
        tr = tr.copy()
        tr["split"] = assign_batch_split(tr, sp)
        w = tr[tr["split"].isin(["dev", "test"])]
        print("\n=== BATCH 1 SPLIT x REGION SUMMARY ===")
        print(w.groupby(["split", "region"]).agg(
            n_st=("station_id", "nunique"),
            n_rows=("obs_snow_in", "count"),
            n_sd=("is_snow_day", "sum"),
            mean_sd_in=("obs_snow_in", lambda s: round(s[s >= 1.0].mean(), 2) if (s >= 1.0).any() else 0),
        ).to_string())
        print("Held-out stations:", sp["held_out_stations"])
    else:
        from snowfall.backtest.backfill import run_backfill_custom
        sources = [s.strip() for s in args.sources.split(",") if s.strip()]
        counts = run_backfill_custom(
            st,
            BATCH1_FORECASTS_DIR,
            sources=sources,
            stride_days=args.stride_days,
            max_workers=args.max_workers,
        )
        print("Batch 1 backfill row counts:", counts)
