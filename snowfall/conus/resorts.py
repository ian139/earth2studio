"""Vectorized grid sampling and summary/detail JSON generation for CONUS resorts."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from snowfall.nationwide import NAResort

SUMMARY_WINDOWS_H: tuple[tuple[str, int], ...] = (
    ("24h", 24),
    ("72h", 72),
    ("7d", 168),
    ("11d", 264),
)

_BANDS = ("base", "mid", "summit")


def _ptype_label(value: float) -> str:
    if value < 42.0:
        return "none"
    if value < 128.0:
        return "rain"
    if value < 213.0:
        return "mix"
    return "snow"


def _prob_6in(p10: float, p50: float, p90: float) -> float:
    sigma = max(0.25, (p90 - p10) / 2.5631)
    z = (6.0 - p50) / sigma
    prob = 1.0 - 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return round(prob, 3)


def sample_grid_at_resorts(
    grid_bounds: Sequence[Sequence[float]],
    field_thw: np.ndarray,
    resorts: Sequence[NAResort],
    method: str = "bilinear",
) -> np.ndarray:
    """Interpolate a `(T, H, W)` grid at resort `(lat, lon)` coordinates.

    Grid orientation matches the CONUS binary contract:
    `y=0` is NORTH (`grid_bounds[1][0]`), `y=H-1` is SOUTH (`grid_bounds[0][0]`),
    `x=0` is WEST (`grid_bounds[0][1]`), `x=W-1` is EAST (`grid_bounds[1][1]`).
    Returns a float32 array of shape `(T, N)`.
    """
    arr = np.asarray(field_thw, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (T, H, W) array, got shape {arr.shape}")
    t_len, h_len, w_len = arr.shape
    n_resorts = len(resorts)
    if n_resorts == 0:
        return np.empty((t_len, 0), dtype=np.float32)

    lat_min = float(grid_bounds[0][0])
    lon_min = float(grid_bounds[0][1])
    lat_max = float(grid_bounds[1][0])
    lon_max = float(grid_bounds[1][1])

    lats = np.fromiter((r.lat for r in resorts), dtype=np.float64, count=n_resorts)
    lons = np.fromiter((r.lon for r in resorts), dtype=np.float64, count=n_resorts)

    if h_len > 1 and lat_max > lat_min:
        fy = np.clip((lat_max - lats) / (lat_max - lat_min) * (h_len - 1), 0.0, h_len - 1)
    else:
        fy = np.zeros(n_resorts, dtype=np.float64)

    if w_len > 1 and lon_max > lon_min:
        fx = np.clip((lons - lon_min) / (lon_max - lon_min) * (w_len - 1), 0.0, w_len - 1)
    else:
        fx = np.zeros(n_resorts, dtype=np.float64)

    if method == "nearest":
        ry = np.rint(fy).astype(np.intp)
        rx = np.rint(fx).astype(np.intp)
        return arr[:, ry, rx].astype(np.float32, copy=False)

    y0 = np.floor(fy).astype(np.intp)
    x0 = np.floor(fx).astype(np.intp)
    y1 = np.minimum(y0 + 1, h_len - 1)
    x1 = np.minimum(x0 + 1, w_len - 1)

    wy = (fy - y0).astype(np.float32)
    wx = (fx - x0).astype(np.float32)
    w00 = (1.0 - wy) * (1.0 - wx)
    w01 = (1.0 - wy) * wx
    w10 = wy * (1.0 - wx)
    w11 = wy * wx

    c00 = arr[:, y0, x0]
    c01 = arr[:, y0, x1]
    c10 = arr[:, y1, x0]
    c11 = arr[:, y1, x1]

    v00 = np.isfinite(c00)
    v01 = np.isfinite(c01)
    v10 = np.isfinite(c10)
    v11 = np.isfinite(c11)

    eff_w00 = np.where(v00, w00, 0.0)
    eff_w01 = np.where(v01, w01, 0.0)
    eff_w10 = np.where(v10, w10, 0.0)
    eff_w11 = np.where(v11, w11, 0.0)
    w_sum = eff_w00 + eff_w01 + eff_w10 + eff_w11

    num = (
        np.where(v00, c00, 0.0) * eff_w00
        + np.where(v01, c01, 0.0) * eff_w01
        + np.where(v10, c10, 0.0) * eff_w10
        + np.where(v11, c11, 0.0) * eff_w11
    )
    out = np.where(w_sum > 0.0, num / np.where(w_sum > 0.0, w_sum, 1.0), np.nan)
    return out.astype(np.float32, copy=False)


def _extract_bounds_and_fields(
    grid_entry: Mapping[str, Any],
) -> tuple[Sequence[Sequence[float]], Mapping[str, np.ndarray]]:
    bounds = grid_entry["bounds"]
    fields = grid_entry["fields"] if "fields" in grid_entry and isinstance(grid_entry["fields"], Mapping) else grid_entry
    return bounds, fields


def _in_bounds(lat: float, lon: float, bounds: Sequence[Sequence[float]]) -> bool:
    lat_min, lon_min = float(bounds[0][0]), float(bounds[0][1])
    lat_max, lon_max = float(bounds[1][0]), float(bounds[1][1])
    return lat_min <= lat <= lat_max and lon_min <= lon <= lon_max


def _elevation_scale(
    elev_ft: np.ndarray,
    mid_ft: np.ndarray,
    snow_level_ft: np.ndarray,
) -> np.ndarray:
    """Mild elevation-band scaling factor relative to mid elevation and snow level."""
    orographic = np.clip(1.0 + (elev_ft - mid_ft) / 12000.0, 0.88, 1.15)
    below_sl = np.clip(0.5 + (elev_ft - snow_level_ft) / 2000.0, 0.1, 1.0)
    has_sl = np.isfinite(snow_level_ft)
    return np.where(~has_sl | (elev_ft >= snow_level_ft), orographic, orographic * below_sl).astype(
        np.float32
    )


def _clamp_snow_triplets(
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c10 = np.maximum(np.nan_to_num(p10, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    c50 = np.maximum(np.nan_to_num(p50, nan=0.0, posinf=0.0, neginf=0.0), c10)
    c90 = np.maximum(np.nan_to_num(p90, nan=0.0, posinf=0.0, neginf=0.0), c50)
    return c10, c50, c90


def build_conus_resort_outputs(
    conus_grids_dict: Mapping[str, Mapping[str, Any]],
    lead_hours: Sequence[int],
    valid_times_utc: Sequence[str],
    init_time_utc: str,
    resorts: Sequence[NAResort],
    out_cycle_dir: Path | str,
    *,
    generated_at_utc: str,
) -> dict[str, Any]:
    """Sample CONUS + corridor grids at all resorts and write summary + detail JSONs."""
    out_dir = Path(out_cycle_dir)
    resorts_dir = out_dir / "resorts"
    resorts_dir.mkdir(parents=True, exist_ok=True)

    n_steps = len(lead_hours)
    if len(valid_times_utc) != n_steps:
        raise ValueError(
            f"lead_hours length ({n_steps}) does not match valid_times_utc ({len(valid_times_utc)})"
        )

    # Group resorts by their best available grid (corridor if in-bounds, else "conus").
    grouped_indices: dict[str, list[int]] = defaultdict(list)
    assigned_grid: list[str] = [""] * len(resorts)

    parsed_grids = {
        gid: _extract_bounds_and_fields(entry) for gid, entry in conus_grids_dict.items()
    }

    for idx, resort in enumerate(resorts):
        corridor = parsed_grids.get(resort.region)
        if corridor is not None and _in_bounds(resort.lat, resort.lon, corridor[0]):
            gid = resort.region
        elif "conus" in parsed_grids and _in_bounds(
            resort.lat, resort.lon, parsed_grids["conus"][0]
        ):
            gid = "conus"
        else:
            raise ValueError(
                f"No covering grid for resort {resort.slug!r} "
                f"(lat={resort.lat}, lon={resort.lon}, region={resort.region!r})"
            )
        assigned_grid[idx] = gid
        grouped_indices[gid].append(idx)

    # Allocate sampled (T, N) arrays across all resorts.
    n_resorts = len(resorts)
    raw_p10 = np.zeros((n_steps, n_resorts), dtype=np.float32)
    raw_p50 = np.zeros((n_steps, n_resorts), dtype=np.float32)
    raw_p90 = np.zeros((n_steps, n_resorts), dtype=np.float32)
    qpf = np.zeros((n_steps, n_resorts), dtype=np.float32)
    snow_level = np.full((n_steps, n_resorts), np.nan, dtype=np.float32)
    slr = np.full((n_steps, n_resorts), 10.0, dtype=np.float32)
    ptype = np.zeros((n_steps, n_resorts), dtype=np.float32)
    gust = np.zeros((n_steps, n_resorts), dtype=np.float32)

    grid_counts: dict[str, int] = {}
    for gid, idxs in grouped_indices.items():
        grid_counts[gid] = len(idxs)
        bounds, fields = parsed_grids[gid]
        subset = [resorts[i] for i in idxs]
        idx_arr = np.asarray(idxs, dtype=np.intp)

        def _sample(name: str, default: float, method: str = "bilinear") -> np.ndarray:
            arr = fields.get(name)
            if arr is None:
                return np.full((n_steps, len(subset)), default, dtype=np.float32)
            return sample_grid_at_resorts(bounds, arr, subset, method=method)

        raw_p50[:, idx_arr] = _sample("snow_p50_in", 0.0)
        raw_p90[:, idx_arr] = _sample("snow_p90_in", 0.0)
        raw_p10[:, idx_arr] = _sample("snow_p10_in", 0.0)
        qpf[:, idx_arr] = np.maximum(_sample("qpf_in", 0.0), 0.0)
        sl_sampled = _sample("snow_level_ft", np.nan)
        snow_level[:, idx_arr] = np.where(np.isfinite(sl_sampled), np.maximum(sl_sampled, 0.0), np.nan)
        slr[:, idx_arr] = np.clip(_sample("slr", 10.0), 0.0, 30.0)
        ptype[:, idx_arr] = np.clip(_sample("ptype", 0.0, method="nearest"), 0.0, 255.0)
        gust[:, idx_arr] = np.maximum(_sample("gust_mph", 0.0), 0.0)

    raw_p10, raw_p50, raw_p90 = _clamp_snow_triplets(raw_p10, raw_p50, raw_p90)

    # Compute band-scaled (T, N) snowfall arrays.
    base_ft = np.fromiter((r.base_ft for r in resorts), dtype=np.float32, count=n_resorts)[None, :]
    mid_ft = np.fromiter((r.mid_ft for r in resorts), dtype=np.float32, count=n_resorts)[None, :]
    summit_ft = np.fromiter((r.summit_ft for r in resorts), dtype=np.float32, count=n_resorts)[None, :]

    band_elevs = {"base": base_ft, "mid": mid_ft, "summit": summit_ft}
    band_snow: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for band, elev in band_elevs.items():
        scale = _elevation_scale(elev, mid_ft, snow_level)
        band_snow[band] = _clamp_snow_triplets(raw_p10 * scale, raw_p50 * scale, raw_p90 * scale)

    lh_arr = np.asarray(lead_hours, dtype=np.int32)
    window_masks = {label: lh_arr <= max_h for label, max_h in SUMMARY_WINDOWS_H}

    # Precompute cumulative window sums per band using rho=0.75 spread accumulation: shape (N,)
    window_totals: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
        label: {} for label, _ in SUMMARY_WINDOWS_H
    }
    for label, mask in window_masks.items():
        for band in _BANDS:
            b10, b50, b90 = band_snow[band]
            if np.any(mask):
                m10, m50, m90 = b10[mask], b50[mask], b90[mask]
                w50 = m50.sum(axis=0)
                step_sigma = np.maximum(0.0, (m90 - m10) / 2.5631)
                s1 = step_sigma.sum(axis=0)
                s2 = np.square(step_sigma).sum(axis=0)
                cum_sigma = np.sqrt(0.75 * s1 * s1 + 0.25 * s2)
                w10 = np.maximum(0.0, w50 - 1.28155 * cum_sigma)
                w90 = w50 + 1.28155 * cum_sigma
                w10 = np.where(w50 <= 0.0, 0.0, w10)
                w90 = np.where(w50 <= 0.0, 0.0, w90)
            else:
                w10 = np.zeros(n_resorts, dtype=np.float32)
                w50 = np.zeros(n_resorts, dtype=np.float32)
                w90 = np.zeros(n_resorts, dtype=np.float32)
            window_totals[label][band] = _clamp_snow_triplets(w10, w50, w90)

    # Running mid-mountain median at every lead hour, for the ski site's time slider.
    mid_p50_cum = np.round(np.cumsum(band_snow["mid"][1], axis=0, dtype=np.float64), 1)

    summary_rows: list[dict[str, Any]] = []
    resort_files_bytes = 0

    for i, resort in enumerate(resorts):
        totals_compact = {
            label: {
                "p10": round(float(window_totals[label]["mid"][0][i]), 1),
                "p50": round(float(window_totals[label]["mid"][1][i]), 1),
                "p90": round(float(window_totals[label]["mid"][2][i]), 1),
                "prob_6in": _prob_6in(
                    float(window_totals[label]["mid"][0][i]),
                    float(window_totals[label]["mid"][1][i]),
                    float(window_totals[label]["mid"][2][i]),
                ),
            }
            for label, _ in SUMMARY_WINDOWS_H
        }
        cur_sl = (
            int(round(float(snow_level[0, i])))
            if n_steps > 0 and np.isfinite(snow_level[0, i])
            else None
        )
        cur_ptype = _ptype_label(float(ptype[0, i])) if n_steps > 0 else "none"

        summary_rows.append(
            {
                "slug": resort.slug,
                "name": resort.name,
                "state": resort.state,
                "region": resort.region,
                "score_region": resort.score_region,
                "lat": round(resort.lat, 4),
                "lon": round(resort.lon, 4),
                "base_ft": int(round(resort.base_ft)),
                "mid_ft": int(round(resort.mid_ft)),
                "summit_ft": int(round(resort.summit_ft)),
                "totals": totals_compact,
                "mid_p50_cum": mid_p50_cum[:, i].tolist(),
                "snow_level_ft": cur_sl,
                "ptype": cur_ptype,
            }
        )

        windows_detail = {
            label: {
                band: {
                    "p10_in": round(float(window_totals[label][band][0][i]), 2),
                    "p50_in": round(float(window_totals[label][band][1][i]), 2),
                    "p90_in": round(float(window_totals[label][band][2][i]), 2),
                    "prob_6in": _prob_6in(
                        float(window_totals[label][band][0][i]),
                        float(window_totals[label][band][1][i]),
                        float(window_totals[label][band][2][i]),
                    ),
                }
                for band in _BANDS
            }
            for label, _ in SUMMARY_WINDOWS_H
        }

        steps_detail = [
            {
                "lead_hours": int(lead_hours[t]),
                "valid_time_utc": valid_times_utc[t],
                "snow_level_ft": (
                    int(round(float(snow_level[t, i])))
                    if np.isfinite(snow_level[t, i])
                    else None
                ),
                "slr": round(float(slr[t, i]), 1),
                "ptype": _ptype_label(float(ptype[t, i])),
                "gust_mph": round(float(gust[t, i]), 1),
                "qpf_in": round(float(qpf[t, i]), 3),
                "nbm_raw_p50_in": round(float(raw_p50[t, i]), 2),
                "base": {
                    "p10_in": round(float(band_snow["base"][0][t, i]), 2),
                    "p50_in": round(float(band_snow["base"][1][t, i]), 2),
                    "p90_in": round(float(band_snow["base"][2][t, i]), 2),
                },
                "mid": {
                    "p10_in": round(float(band_snow["mid"][0][t, i]), 2),
                    "p50_in": round(float(band_snow["mid"][1][t, i]), 2),
                    "p90_in": round(float(band_snow["mid"][2][t, i]), 2),
                },
                "summit": {
                    "p10_in": round(float(band_snow["summit"][0][t, i]), 2),
                    "p50_in": round(float(band_snow["summit"][1][t, i]), 2),
                    "p90_in": round(float(band_snow["summit"][2][t, i]), 2),
                },
            }
            for t in range(n_steps)
        ]

        detail_payload = {
            "resort": {
                "slug": resort.slug,
                "name": resort.name,
                "state": resort.state,
                "region": resort.region,
                "score_region": resort.score_region,
                "lat": round(resort.lat, 5),
                "lon": round(resort.lon, 5),
                "base_ft": int(round(resort.base_ft)),
                "mid_ft": int(round(resort.mid_ft)),
                "summit_ft": int(round(resort.summit_ft)),
                "is_pilot": resort.is_pilot,
                "grid_id": assigned_grid[i],
            },
            "init_time_utc": init_time_utc,
            "generated_at_utc": generated_at_utc,
            "windows": windows_detail,
            "steps": steps_detail,
        }
        detail_bytes = json.dumps(detail_payload, separators=(",", ":")).encode("utf-8")
        (resorts_dir / f"{resort.slug}.json").write_bytes(detail_bytes)
        resort_files_bytes += len(detail_bytes)

    summary_bytes = json.dumps(summary_rows, separators=(",", ":")).encode("utf-8")
    summary_path = out_dir / "summary.json"
    summary_path.write_bytes(summary_bytes)

    return {
        "resort_count": n_resorts,
        "summary_bytes": len(summary_bytes),
        "resort_files_bytes": resort_files_bytes,
        "total_bytes": len(summary_bytes) + resort_files_bytes,
        "grid_counts": grid_counts,
        "summary_path": str(summary_path),
        "resorts_dir": str(resorts_dir),
    }
