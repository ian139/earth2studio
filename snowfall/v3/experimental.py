"""The optional "Experimental model" forecast: frozen v3 on the map and at resorts.

Builds a complete second forecast from one 12 UTC run, in the same format as the
normal one, so the sites can switch between the two. v3 is used in six regions,
where it did better on the unseen 2022-23 winter, and fades into the sites' normal
method everywhere else, including north of the area HRRR covers, since v3 needs HRRR.

v3 predicts single points and four totals. For the map it runs on a coarse lattice,
once per region, and the results are blended with the same smooth region weights as
the normal range. What reaches the map is how far v3 moves the normal forecast, so
the map keeps its 2.5 km detail. Between the four totals that change is interpolated.

    python -m snowfall.v3.experimental --day 20261225 --ski-tracker ../ski-tracker --out out/
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Proj
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from snowfall.backtest import backfill
from snowfall.conus.nbm_ingest import ConusCycleData, ConusGridData
from snowfall.conus.ranges import _table, region_weights
from snowfall.conus.regions import CONUS_GRIDS
from snowfall.nationwide import NAResort
from snowfall.publish import build_cycle, load_cycle
from snowfall.v3 import trial
from snowfall.v3.inference_api import predict_resorts_v3
from snowfall.v3.metrics_v3 import WINDOWS_DAYS

logger = logging.getLogger(__name__)

REGIONS = (
    "bc_coast",
    "canadian_rockies",
    "colorado_rockies",
    "mid_atlantic_appalachians",
    "midwest_great_lakes",
    "northern_rockies",
)

QUANTILES = ("p10", "p50", "p90")
_LATTICE_DEG = 0.1
# v3's trees predict in steps; about 15 km of smoothing keeps those off the map.
_SMOOTH_CELLS = 1.5
_WATER_CELLS = 6.0
# A region's model is not run where it would count for less than this.
_MIN_WEIGHT = 0.02
# Added to both forecasts before comparing them, so that dry places stay dry and a trace cannot be multiplied.
_TRACE_IN = 0.25
_MAX_CHANGE = 4.0
# HRRR's grid: 1799 x 1059 points, 3 km apart.
_HRRR = Proj(proj="lcc", lat_1=38.5, lat_2=38.5, lat_0=38.5, lon_0=-97.5, R=6371229)
_HRRR_CORNER = (-122.719528, 21.138123)
_HRRR_SIZE_M = (1798 * 3000.0, 1058 * 3000.0)
_HRRR_FADE_M = 150_000.0
# Resorts below this keep the normal forecast, because the map around them has mostly faded back to it.
_MIN_RESORT_COVER = 0.75
_OVER_WATER = r"missing_fields:gfs\.gfs_dweasd_in\(0/\d+\)$"


class _FastSampler(backfill._GridSampler):
    """The same nearest grid cell as training, found quickly for thousands of points."""

    def _init_from_grb(self, g: object) -> None:
        lats, lons = g.latlons()
        if np.allclose(lats[:, 0:1], lats, atol=1e-4):
            super()._init_from_grb(g)
            return

        def xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
            la, lo = np.radians(lat), np.radians(lon)
            return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)

        _, flat = cKDTree(xyz(lats.ravel(), lons.ravel())).query(xyz(self.lats_t, self.lons_t))
        self._iy, self._ix = np.unravel_index(flat, lats.shape)


def region_shares(weights: np.ndarray) -> np.ndarray:
    """Weight of each experimental region at each point, falling smoothly to exactly zero."""
    index = [_table()[0].index(region) for region in REGIONS]
    shares = weights[:, index]
    total = shares.sum(axis=1, keepdims=True)
    t = np.clip((total - 0.05) / 0.9, 0.0, 1.0)
    return shares / np.maximum(total, 1e-9) * (t * t * (3.0 - 2.0 * t))


def hrrr_cover(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """1 well inside the area HRRR covers, falling smoothly to 0 at its edge.

    Outside it, looking up the nearest HRRR cell would return the weather and ground height of the edge.
    """
    corner = _HRRR(*_HRRR_CORNER)
    inside = [
        np.minimum(at - low, low + size - at)
        for at, low, size in zip(_HRRR(lons, lats), corner, _HRRR_SIZE_M, strict=True)
    ]
    t = np.clip(np.minimum(*inside) / _HRRR_FADE_M, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def predict_points(points: pd.DataFrame, shares: np.ndarray, frames: dict[str, pd.DataFrame]) -> np.ndarray:
    """v3 blended with the normal forecast at each point: ``(point, window, low expected high)``.

    Blank over water, where GFS has no snow on the ground.
    """
    normal = _wide(trial.live_forecast(frames["nbm"], points), "live", points)
    out = normal * (1.0 - shares.sum(axis=1))[:, None, None]
    for r, region in enumerate(REGIONS):
        use = shares[:, r] > 0.0
        if not use.any():
            continue
        subset = points[use].assign(region=region).reset_index(drop=True)
        ids = set(subset["station_id"])
        inputs = {k: f[f["station_id"].isin(ids)].assign(region=region) for k, f in frames.items()}
        nbm = inputs.pop("nbm")
        v3 = predict_resorts_v3(nbm, subset, model_path=trial.MODEL_PATH, extra_models=inputs)
        gaps = v3.loc[v3["fallback_reason"] != "", ["station_id", "fallback_reason"]]
        other = gaps.loc[~gaps["fallback_reason"].str.match(_OVER_WATER), "fallback_reason"].unique()
        if len(other):
            raise RuntimeError(f"v3 is missing inputs in {region}: {other[:3].tolist()}")
        values = _wide(v3, "snow", subset)
        values[subset["station_id"].isin(set(gaps["station_id"])).to_numpy()] = np.nan
        out[use] += values * shares[use, r][:, None, None]
        logger.info("%s: %d points", region, len(subset))
    return out


def _wide(frame: pd.DataFrame, prefix: str, points: pd.DataFrame) -> np.ndarray:
    columns = [f"{prefix}_{q}_in" for q in QUANTILES]
    at = pd.MultiIndex.from_product([points["station_id"], WINDOWS_DAYS])
    values = frame.set_index(["station_id", "window_days"])[columns].reindex(at).to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise RuntimeError(f"The {prefix} forecast has gaps")
    return values.reshape(len(points), len(WINDOWS_DAYS), len(QUANTILES))


def change(v3: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Log of how far v3 moves the normal forecast."""
    limit = np.log(_MAX_CHANGE)
    return np.clip(np.log((v3 + _TRACE_IN) / (normal + _TRACE_IN)), -limit, limit)


def smooth_change(v3: np.ndarray, normal: np.ndarray, known: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The change on the lattice ``(window, row, column, quantile)`` and how much snow it may add to bare ground.

    The change is carried smoothly across unknown cells (water). Next to heavy mountain snow it says nothing about a
    bare valley, so there it may add almost none.
    """

    def average(field: np.ndarray, cells: float) -> tuple[np.ndarray, np.ndarray]:
        weight = gaussian_filter(known.astype(np.float64), cells)[None, :, :, None]
        return gaussian_filter(field * known[None, :, :, None], (0, cells, cells, 0)), weight

    smooth = [total / np.maximum(weight, 1e-9) for total, weight in (average(f, _SMOOTH_CELLS) for f in (v3, normal))]
    moved = change(*smooth)
    total, weight = average(moved, _WATER_CELLS)
    # Fades to no change far from shore.
    moved = np.where(known[None, :, :, None], moved, total / (weight + 0.05))
    moved = gaussian_filter(moved, (0, _SMOOTH_CELLS, _SMOOTH_CELLS, 0))
    return moved, _TRACE_IN**2 / (smooth[1] + _TRACE_IN)


def apply_change(
    normal: np.ndarray, log_change: np.ndarray, lead_hours: Sequence[int], trace_in: np.ndarray | None = None
) -> np.ndarray:
    """Move running totals ``(lead, ..., quantile)`` by a change known at the four totals ``(window, ..., quantile)``.

    ``trace_in`` limits how much snow a change can add where the normal forecast has none.
    """
    trace_in = np.full_like(log_change, _TRACE_IN) if trace_in is None else trace_in
    windows = np.log(np.asarray(WINDOWS_DAYS, dtype=np.float64))
    out = np.empty_like(normal)
    for t, lead in enumerate(lead_hours):
        at = np.clip(np.log(lead / 24.0), windows[0], windows[-1])
        w = min(int(np.searchsorted(windows, at, side="right")) - 1, len(windows) - 2)
        f = (at - windows[w]) / (windows[w + 1] - windows[w])
        factor = np.exp(log_change[w] * (1.0 - f) + log_change[w + 1] * f)
        out[t] = normal[t] * factor + (trace_in[w] * (1.0 - f) + trace_in[w + 1] * f) * (factor - 1.0)
    out = np.maximum.accumulate(np.maximum(out, 0.0), axis=0)
    return np.maximum.accumulate(out, axis=-1)


def _bilinear(field: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Sample ``(..., row, column, quantile)`` on a mesh of fractional rows and columns."""
    y0 = np.clip(np.floor(y).astype(int), 0, field.shape[-3] - 2)
    x0 = np.clip(np.floor(x).astype(int), 0, field.shape[-2] - 2)
    fy, fx = np.clip(y - y0, 0, 1)[:, None, None], np.clip(x - x0, 0, 1)[None, :, None]
    rows = field[..., y0, :, :] * (1 - fy) + field[..., y0 + 1, :, :] * fy
    return rows[..., x0, :] * (1 - fx) + rows[..., x0 + 1, :] * fx


def _fetch(day: str, points: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Every point with its model elevations, and one run of every source there."""
    with tempfile.TemporaryDirectory() as tmp:
        elevations = backfill.fetch_static_elevations(
            points, out_path=Path(tmp) / "elevations.parquet", sampler=_FastSampler
        )
    points = points.assign(**{f"{m}_elev_ft": elevations[f"{m}_elev_ft"].to_numpy() for m in ("nbm", "hrrr", "gfs")})
    # A map cell has no ground height of its own, so it stands at the model's.
    points["elevation_ft"] = points["elevation_ft"].fillna(points["nbm_elev_ft"])
    if points.isna().any().any():
        raise RuntimeError("Some points have no elevation")
    return points, trial.fetch_cycle(day, points, sampler=_FastSampler)


def lattice() -> tuple[np.ndarray, np.ndarray]:
    grid = CONUS_GRIDS["conus"]
    return (
        np.arange(grid.south, grid.north + _LATTICE_DEG, _LATTICE_DEG),
        np.arange(grid.west, grid.east + _LATTICE_DEG, _LATTICE_DEG),
    )


def build(day: str, ski_tracker: Path, out_dir: Path) -> None:
    cycle_id = f"{day}T12Z"
    with tempfile.TemporaryDirectory(prefix="snowfall-experimental-") as tmp:
        work = Path(tmp)
        cycle, resorts = load_cycle(cycle_id, work, ski_tracker)

        lats, lons = lattice()
        lon2d, lat2d = np.meshgrid(lons, lats)
        weights = region_weights(lat2d, lon2d, resorts)
        shares = region_shares(weights) * hrrr_cover(lat2d.ravel(), lon2d.ravel())[:, None]
        shares[shares < _MIN_WEIGHT * shares.sum(axis=1, keepdims=True)] = 0.0
        used = np.flatnonzero(shares.sum(axis=1) > 0.0)
        covered = hrrr_cover(np.array([r.lat for r in resorts]), np.array([r.lon for r in resorts])) >= _MIN_RESORT_COVER
        experimental = [r for r, ok in zip(resorts, covered, strict=True) if ok and r.score_region in REGIONS]
        cells = pd.DataFrame(
            {
                "station_id": [f"cell-{i}" for i in used],
                "region": REGIONS[0],
                "lat": lat2d.ravel()[used],
                "lon": lon2d.ravel()[used],
                "elevation_ft": np.nan,
                "live_weights": list(weights[used]),
            }
        )
        places = pd.DataFrame(
            {
                "station_id": [r.slug for r in experimental],
                "region": [r.score_region for r in experimental],
                "lat": [r.lat for r in experimental],
                "lon": [r.lon for r in experimental],
                "elevation_ft": [r.mid_ft for r in experimental],
                "live_weights": list(
                    region_weights([r.lat for r in experimental], [r.lon for r in experimental], resorts)
                ),
            }
        )
        logger.info("%d map points and %d resorts", len(cells), len(places))
        points, frames = _fetch(day, pd.concat([cells, places], ignore_index=True))
        # A resort shows its own region's model in full, as the trial does.
        own = np.array([[r.score_region == region for region in REGIONS] for r in experimental], dtype=np.float64)
        blended = predict_points(points, np.vstack([shares[used], own]), frames)
        normal = _wide(trial.live_forecast(frames["nbm"], points), "live", points)

        water = np.isnan(blended[: len(cells)]).any(axis=(1, 2))
        if np.isnan(blended[len(cells) :]).any() or water.mean() > 0.3:
            raise RuntimeError(f"v3 is blank at a resort or at {water.mean():.0%} of map points")
        land = np.zeros(lat2d.size, dtype=bool)
        land[used] = ~water
        fields = []
        for values in (blended, normal):
            field = np.zeros((lat2d.size, len(WINDOWS_DAYS), len(QUANTILES)))
            field[used] = np.nan_to_num(values[: len(cells)])
            fields.append(field.reshape(*lat2d.shape, *field.shape[1:]).transpose(2, 0, 1, 3))
        outside = np.ones(lat2d.size, dtype=bool)
        outside[used] = False
        moved, trace = smooth_change(*fields, known=(land | outside).reshape(lat2d.shape))
        for grid in cycle.grids.values():
            _move_grid(grid, moved, trace, lats, lons, cycle)

        cycle_dir = build_cycle(cycle, resorts, work)
        _write(cycle_dir, cycle, blended[len(cells) :], experimental, out_dir)


def _move_grid(
    grid: ConusGridData,
    moved: np.ndarray,
    trace: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    cycle: ConusCycleData,
) -> None:
    rows, columns = (grid.spec.lats() - lats[0]) / _LATTICE_DEG, (grid.spec.lons() - lons[0]) / _LATTICE_DEG
    at = _bilinear(moved, rows, columns)
    names = [f"cum_snow_{q}_in" for q in QUANTILES]
    normal = np.stack([getattr(grid, n) for n in names], axis=-1)
    touched = (at != 0.0).any(axis=(0, 3))
    result = apply_change(normal, at, cycle.lead_hours, _bilinear(trace, rows, columns))
    for q, name in enumerate(names):
        # Exactly the normal forecast wherever v3 has no say.
        setattr(grid, name, np.where(touched, result[..., q], normal[..., q]).astype(np.float32))


def _write(
    cycle_dir: Path, cycle: ConusCycleData, totals: np.ndarray, experimental: Sequence[NAResort], out_dir: Path
) -> None:
    generated = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = json.loads((cycle_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest |= {"generated_at_utc": generated, "resorts": sorted(r.slug for r in experimental)}
    has_fast_snow = bool(manifest["grids"])
    for grid_id, grid in manifest["grids"].items():
        grid["layers"] = ["snow_qpf"]
        target = out_dir / "grid" / grid_id / "snow_qpf.bin.gz"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((cycle_dir / grid_id / "snow_qpf.bin.gz").read_bytes())
        fast_src = cycle_dir / grid_id / "snow_p50.bin.gz"
        if fast_src.is_file():
            (out_dir / "grid" / grid_id / "snow_p50.bin.gz").write_bytes(fast_src.read_bytes())
        else:
            has_fast_snow = False
    if has_fast_snow:
        manifest["fast_layers"] = ["snow_p50"]
    else:
        manifest.pop("fast_layers", None)

    labels = [f"{w}d" if w > 3 else f"{24 * w}h" for w in WINDOWS_DAYS]
    by_slug = {r.slug: total for r, total in zip(experimental, totals, strict=True)}
    summary = json.loads((cycle_dir / "summary.json").read_text(encoding="utf-8"))
    for row in summary:
        v3 = by_slug.get(row["slug"])
        row["experimental"] = v3 is not None
        if v3 is None:
            continue
        normal = np.array([[row["totals"][label][q] for q in QUANTILES] for label in labels])
        series = np.asarray(row["mid_p50_cum"], dtype=np.float64)[:, None]
        moved = np.log((v3[:, 1:2] + _TRACE_IN) / (normal[:, 1:2] + _TRACE_IN))
        series = apply_change(series, moved, cycle.lead_hours)[:, 0]
        for w, label in enumerate(labels):
            row["totals"][label] = {q: round(float(v3[w, i]), 2) for i, q in enumerate(QUANTILES)}
            series[list(cycle.lead_hours).index(24 * WINDOWS_DAYS[w])] = v3[w, 1]
        row["mid_p50_cum"] = np.maximum.accumulate(series).round(2).tolist()
    (out_dir / "summary.json").write_text(json.dumps(summary, separators=(",", ":")), encoding="utf-8")
    # Last, so a manifest always points at a complete forecast.
    (out_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    logger.info("Wrote %s: %d resorts use v3", out_dir, len(by_slug))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--day", required=True, help="YYYYMMDD of the 12 UTC run")
    parser.add_argument("--ski-tracker", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build(args.day, args.ski_tracker, args.out)


if __name__ == "__main__":
    main()
