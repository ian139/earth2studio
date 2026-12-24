"""Colab CUDA ablation runner for CorrDiff-ERA5-HRRR and Atlas-CRPS on WY2025 pilot storms.

Runs on Colab L4/A100/H100 (or local MPS/CUDA) over held-out WY2025 Wasatch + Green Mountains
storm dates, extracts point predictions at all 14 pilot stations, and writes a Parquet file
for local scoring via `snowfall.ablation.evaluate_ablation_candidates`.
"""

from __future__ import annotations

import argparse
import gc
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

PILOT_STATIONS: tuple[tuple[str, str, float, float], ...] = (
    # (station_id, region, lat, lon)
    ("766:UT:SNTL", "wasatch", 40.55947, -111.65848),
    ("366:UT:SNTL", "wasatch", 40.59883, -111.58183),
    ("814:UT:SNTL", "wasatch", 40.61667, -111.53333),
    ("820:UT:SNTL", "wasatch", 40.42763, -111.61775),
    ("332:UT:SNTL", "wasatch", 41.37758, -111.94378),
    ("GHCN:USC00435416", "green_mountains", 44.52500, -72.81500),
    ("2041:VT:SCAN", "green_mountains", 44.53512, -72.83462),
    ("2042:VT:SCAN", "green_mountains", 43.05723, -73.03892),
    ("GHCN:USC00437612", "green_mountains", 44.07310, -72.97110),
    ("GHCN:US1VTBN0003", "green_mountains", 43.27750, -72.82360),
    ("GHCN:US1VTRT0028", "green_mountains", 43.51610, -72.89390),
    ("GHCN:USC00435490", "green_mountains", 44.47780, -72.92780),
    ("GHCN:USC00432773", "green_mountains", 44.90610, -72.80580),
    ("GHCN:USC00434748", "green_mountains", 44.49060, -71.69560),
)

DEFAULT_WY2025_STORMS: tuple[str, ...] = (
    "2025-01-04",  # Wasatch #1 storm (Snowbird 17" / 432 mm)
    "2025-03-06",  # Wasatch #2 storm (406 mm, 79 mm SWE)
    "2025-01-10",  # Green Mountains #1 storm (335 mm)
    "2025-02-09",  # Green Mountains #3 storm (318 mm across 8 stations)
)


def _extract_corrdiff_points(
    storm_dates: list[str],
    device: torch.device,
) -> pd.DataFrame:
    """Run distilled CorrDiff-ERA5-HRRR cropped to Wasatch and Green Mountains."""
    from earth2studio.data import ARCO_ERA5
    from earth2studio.grids import Region
    from earth2studio.models.dx import CorrDiffEra5Hrrr

    print("[CorrDiff] Loading default package (distilled x_pred)...", flush=True)
    t0 = time.time()
    pkg = CorrDiffEra5Hrrr.load_default_package()
    model = CorrDiffEra5Hrrr.load_model(
        pkg,
        device=str(device),
        number_of_samples=1,
        number_of_steps=2,
        distilled_model=True,
    )
    model = model.eval()
    print(f"[CorrDiff] Model loaded in {time.time() - t0:.1f}s", flush=True)

    ds = ARCO_ERA5(cache=True, verbose=False)
    in_sig = model.input_coords()
    in_vars = list(in_sig.coords["variable"].values)
    in_lat = in_sig.coords["lat"].values
    in_lon = in_sig.coords["lon"].values

    regions = {
        "wasatch": Region.box(west=-113.0, south=39.5, east=-110.5, north=42.2),
        "green_mountains": Region.box(west=-74.0, south=42.2, east=-70.8, north=45.6),
    }
    cropped_models = {name: model.with_region(box) for name, box in regions.items()}

    rows: list[dict[str, Any]] = []
    for day_str in storm_dates:
        valid_dt = datetime.strptime(day_str, "%Y-%m-%d") + timedelta(hours=12)
        print(f"[CorrDiff] Fetching ARCO_ERA5 @ {valid_dt}...", flush=True)
        x_era5 = ds(valid_dt, in_vars).sel(lat=in_lat, lon=in_lon, method="nearest")
        x_era5 = x_era5.assign_coords(lat=in_lat, lon=in_lon).astype(np.float32)
        for reg_name, cropped in cropped_models.items():
            reg_stations = [s for s in PILOT_STATIONS if s[1] == reg_name]
            print(f"[CorrDiff] Running MPS Metal DiT for {reg_name} @ {valid_dt}...", flush=True)
            with torch.no_grad():
                out = cropped(x_era5)
            lat2d = np.asarray(out.coords["lat"].values, dtype=np.float64)
            lon2d = np.asarray(out.coords["lon"].values, dtype=np.float64) % 360.0
            out_vars = [str(v) for v in out.coords["variable"].values]
            vals = np.asarray(out.values, dtype=np.float64)
            # Collapse leading sample/time dims to (V, y, x)
            while vals.ndim > 3:
                vals = vals[0]

            for sid, _, slat, slon in reg_stations:
                lon360 = slon % 360.0
                dist2 = (lat2d - slat) ** 2 + (lon2d - lon360) ** 2
                iy, ix = np.unravel_index(int(np.argmin(dist2)), lat2d.shape)
                rec: dict[str, Any] = {
                    "model": "corrdiff_era5_hrrr",
                    "station_id": sid,
                    "region": reg_name,
                    "obs_time_utc": f"{day_str}T00:00:00Z",
                    "member_id": 0,
                }
                for vi, vname in enumerate(out_vars):
                    rec[vname] = float(vals[vi, iy, ix])
                rows.append(rec)
            del out
            if device.type == "cuda":
                torch.cuda.empty_cache()
        del x_era5

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def _extract_atlas_crps_points(
    storm_dates: list[str],
    device: torch.device,
    n_members: int = 3,
) -> pd.DataFrame:
    """Run Atlas-CRPS 24h (4 x 6h steps) ensemble over held-out WY2025 storms."""
    from earth2studio.data import ARCO_ERA5
    from earth2studio.models.px import AtlasCRPS

    print("[Atlas-CRPS] Loading default package...", flush=True)
    t0 = time.time()
    pkg = AtlasCRPS.load_default_package()
    model = AtlasCRPS.load_model(pkg)
    if device.type == "cuda" and torch.cuda.get_device_properties(0).total_memory < 45e9:
        print("[Atlas-CRPS] VRAM < 45 GB; casting weights to bfloat16 for L4 fit", flush=True)
        model = model.to(device=device, dtype=torch.bfloat16).eval()
    else:
        model = model.to(device).eval()
    print(f"[Atlas-CRPS] Model loaded in {time.time() - t0:.1f}s", flush=True)

    ds = ARCO_ERA5(cache=True, verbose=False)
    in_vars = list(model.input_coords().coords["variable"].values)

    rows: list[dict[str, Any]] = []
    for day_str in storm_dates:
        # Init 24h before storm day 00Z (so 4 x 6h steps cover [day 00Z .. day+1 00Z])
        storm_dt = datetime.strptime(day_str, "%Y-%m-%d")
        t_init = storm_dt
        t_prev = t_init - timedelta(hours=6)
        print(f"[Atlas-CRPS] Fetching ARCO_ERA5 [-6h, 0h] for {day_str}...", flush=True)
        da_in = ds([t_prev, t_init], in_vars)
        # Reshape (time=2, variable, lat, lon) -> (time=1, lead_time=2, variable, lat, lon)
        import xarray as xr

        x0 = xr.DataArray(
            da_in.values[None, ...],
            dims=("time", "lead_time", "variable", "lat", "lon"),
            coords={
                "time": np.array([np.datetime64(t_init)], dtype="datetime64[ns]"),
                "lead_time": np.array([np.timedelta64(-6, "h"), np.timedelta64(0, "h")]),
                "variable": da_in.coords["variable"].values,
                "lat": da_in.coords["lat"].values,
                "lon": da_in.coords["lon"].values,
            },
        )
        lat_vals = da_in.coords["lat"].values
        lon_vals = da_in.coords["lon"].values
        st_idx = [
            (sid, reg, int(np.argmin(np.abs(lat_vals - slat))), int(np.argmin(np.abs(lon_vals - (slon % 360.0)))))
            for sid, reg, slat, slon in PILOT_STATIONS
        ]

        for m in range(n_members):
            torch.manual_seed(1000 + m)
            it = model.create_iterator(x0)
            next(it)  # lead 0
            step_vals: list[np.ndarray] = []
            var_names: list[str] = []
            with torch.no_grad():
                for _ in range(4):  # 4 x 6h = 24h
                    step_da = next(it)
                    var_names = [str(v) for v in step_da.coords["variable"].values]
                    arr = np.asarray(step_da.values, dtype=np.float64)
                    while arr.ndim > 3:
                        arr = arr[0]
                    step_vals.append(arr)
            vmap = {v: i for i, v in enumerate(var_names)}
            # Use 12Z midpoint sounding (step index 1) + 24h sum of tp06 if available
            mid = step_vals[1]
            for sid, reg, ilat, ilon in st_idx:
                tp_mm = 0.0
                if "tp06" in vmap:
                    tp_mm = float(sum(max(s[vmap["tp06"], ilat, ilon], 0.0) for s in step_vals)) * 1000.0
                rec: dict[str, Any] = {
                    "model": "atlas_crps",
                    "station_id": sid,
                    "region": reg,
                    "obs_time_utc": f"{day_str}T00:00:00Z",
                    "member_id": m,
                    "tp_mm": tp_mm,
                }
                for key in (
                    "t2m", "d2m", "u10m", "v10m", "sp", "u700", "v700",
                    "t1000", "t925", "t850", "t700", "t600", "t500",
                    "q1000", "q925", "q850", "q700", "q600", "q500",
                    "z1000", "z925", "z850", "z700", "z600", "z500",
                    "w1000", "w925", "w850", "w700", "w600", "w500",
                ):
                    if key in vmap:
                        rec[key] = float(mid[vmap[key], ilat, ilon])
                rows.append(rec)

        del da_in, x0
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del model
    gc.collect()
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run CorrDiff-ERA5-HRRR and Atlas-CRPS storm ablation.")
    parser.add_argument("--out", type=Path, default=Path("/content/ablation_raw.parquet"))
    parser.add_argument("--models", nargs="+", default=["corrdiff", "atlas"], choices=("corrdiff", "atlas"))
    parser.add_argument("--dates", nargs="+", default=list(DEFAULT_WY2025_STORMS))
    parser.add_argument("--atlas-members", type=int, default=3)
    args = parser.parse_args(argv)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    if device.type == "mps":
        from snowfall.metal import install_metal_natten_backend

        installed = install_metal_natten_backend()
        print(f"Apple Silicon MPS detected; Metal NATTEN backend installed={installed}", flush=True)
    print(f"Running ablation on {device} for models={args.models}, dates={args.dates}", flush=True)
    frames: list[pd.DataFrame] = []

    if "corrdiff" in args.models:
        try:
            df_cd = _extract_corrdiff_points(args.dates, device)
            print(f"[CorrDiff] Extracted {len(df_cd)} rows", flush=True)
            frames.append(df_cd)
        except Exception as exc:
            print(f"[CorrDiff] FAILED: {type(exc).__name__}: {exc}", flush=True)

    if "atlas" in args.models:
        try:
            df_at = _extract_atlas_crps_points(args.dates, device, n_members=args.atlas_members)
            print(f"[Atlas-CRPS] Extracted {len(df_at)} rows", flush=True)
            frames.append(df_at)
        except Exception as exc:
            print(f"[Atlas-CRPS] FAILED: {type(exc).__name__}: {exc}", flush=True)

    if not frames:
        raise RuntimeError("No ablation models produced output")

    combined = pd.concat(frames, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(args.out, index=False)
    print(f"Saved {len(combined)} total ablation rows to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
