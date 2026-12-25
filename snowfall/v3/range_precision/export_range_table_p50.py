"""Verify and export the 50% likely range (P25-P75) table for snowfall/conus/range_table.json.

Strictly uses dev (WY2024-WY2026, non-sealed stations per splits_v3.json).
First checks that refitting q=(0.10, 0.90) matches the existing 80% range_table.json
layout and values, then exports q=(0.25, 0.75) (50% likely range).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from snowfall.v3.metrics_v3 import WINDOWS_DAYS
from snowfall.v3.splits_v3 import SPLITS_V3_JSON
from snowfall.v3.range_precision.exp_quantiles import (
    _load_dev_windows,
    fit_eb_rel_table,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TABLE_PATH = REPO_ROOT / "snowfall" / "conus" / "range_table.json"
SIZE_KNOTS = [0.075, 0.45, 1.7, 4.0, 8.0]


def _extract_table_array(
    tables_by_w: dict[int, dict[str, Any]],
    regions: list[str],
    q_lo: float,
) -> np.ndarray:
    """Pack fitted EB tables into shape (window, region + 1_global, knot, 2)."""
    n_bins = len(SIZE_KNOTS)
    arr = np.empty((len(WINDOWS_DAYS), len(regions) + 1, n_bins, 2), dtype=np.float64)
    for wi, w in enumerate(WINDOWS_DAYS):
        tbl = tables_by_w[w]
        for ri, reg in enumerate(regions):
            src = tbl["reg_rel"][reg]
            for bi in range(n_bins):
                st = src[bi]
                lo = -1.0 if st["zfrac"] >= q_lo else float(st["rlo"])
                hi = float(st["rhi"])
                arr[wi, ri, bi, 0] = round(lo, 4)
                arr[wi, ri, bi, 1] = round(hi, 4)
        gsrc = tbl["global_rel"]
        for bi in range(n_bins):
            st = gsrc[bi]
            lo = -1.0 if st["zfrac"] >= q_lo else float(st["rlo"])
            hi = float(st["rhi"])
            arr[wi, len(regions), bi, 0] = round(lo, 4)
            arr[wi, len(regions), bi, 1] = round(hi, 4)
    return arr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_TABLE_PATH)
    parser.add_argument("--shrink-k", type=float, default=60.0)
    args = parser.parse_args()

    existing = json.loads(args.out.read_text(encoding="utf-8"))
    regions: list[str] = list(existing["regions"])
    assert list(existing["window_days"]) == list(WINDOWS_DAYS), f"Unexpected window_days: {existing['window_days']}"
    assert list(existing["size_knots"]) == SIZE_KNOTS, f"Unexpected size_knots: {existing['size_knots']}"

    splits = json.loads(SPLITS_V3_JSON.read_text(encoding="utf-8"))
    sealed_wy = int(splits["sealed_winter_wy"])
    sealed_stations = set(splits["sealed_station_ids"])

    wdfs_dev, _ = _load_dev_windows()
    for w, df in wdfs_dev.items():
        assert not (df["water_year"] == sealed_wy).any(), f"Leakage: sealed WY {sealed_wy} in w={w}"
        assert not df["station_id"].isin(sealed_stations).any(), f"Leakage: sealed station in w={w}"
        assert sorted(df["water_year"].unique().tolist()) == [2024, 2025, 2026]

    # Verify q=(0.10, 0.90) reproduces existing layout & values before overwriting
    tables_80 = {
        w: fit_eb_rel_table(wdfs_dev[w], window_days=w, q_lo=0.10, q_hi=0.90, shrink_k=args.shrink_k)
        for w in WINDOWS_DAYS
    }
    arr_80_fit = _extract_table_array(tables_80, regions, q_lo=0.10)
    arr_80_existing = np.asarray(existing["quantiles"], dtype=np.float64)
    if arr_80_fit.shape != arr_80_existing.shape:
        raise RuntimeError(f"Shape mismatch vs existing range_table.json: {arr_80_fit.shape} != {arr_80_existing.shape}")
    max_abs = float(np.max(np.abs(arr_80_fit - arr_80_existing)))
    mean_abs = float(np.mean(np.abs(arr_80_fit - arr_80_existing)))
    print(f"Check 80% reproduction vs existing range_table.json: shape={arr_80_fit.shape}, max_abs={max_abs:.4f}, mean_abs={mean_abs:.4f}")
    if mean_abs > 0.05:
        raise RuntimeError(f"Refit 80% table diverges too far from existing (mean_abs={mean_abs:.4f}); aborting overwrite")

    # Fit 50% likely range (P25-P75) on dev WY2024-WY2026
    tables_50 = {
        w: fit_eb_rel_table(wdfs_dev[w], window_days=w, q_lo=0.25, q_hi=0.75, shrink_k=args.shrink_k)
        for w in WINDOWS_DAYS
    }
    arr_50 = _extract_table_array(tables_50, regions, q_lo=0.25)

    # Sanity check: 50% interval must be nested within 80% interval everywhere
    assert np.all(arr_50[..., 0] >= arr_80_fit[..., 0] - 1e-4), "P25 below P10!"
    assert np.all(arr_50[..., 1] <= arr_80_fit[..., 1] + 1e-4), "P75 above P90!"

    payload = {
        "source": "dev WY2024-WY2026 eb_rel_k60 (50% likely range, P25-P75)",
        "coverage_pct": 50,
        "quantile_levels": [0.25, 0.75],
        "window_days": list(WINDOWS_DAYS),
        "regions": regions,
        "size_knots": SIZE_KNOTS,
        "quantiles": arr_50.tolist(),
    }
    args.out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote 50% range table to {args.out}")


if __name__ == "__main__":
    main()
