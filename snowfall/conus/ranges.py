"""The expected snow and its low and high ends, chosen from past NBM errors.

``range_table.json`` holds how far measured snow fell from NBM's main snowfall
number (25th and 75th percentile, 50% likely range, relative to the forecast) by
region, forecast size and window length. Fitted on dev winters ending 2024 to
2026 via ``snowfall/v3/range_precision/export_range_table_p50.py``.

The table has steps and four windows. Here it is interpolated between forecast
sizes, lead times and regions, so maps and charts have no jumps.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from statistics import NormalDist

import numpy as np

from snowfall.conus.nbm_ingest import ConusCycleData
from snowfall.nationwide import NAResort

TABLE_PATH = Path(__file__).with_name("range_table.json")

# NBM has a main snowfall number and, for the first two days, a median. The median
# runs low over most of the map. In these regions NBM runs high instead, and the
# median with a cut below the snow level missed by less in the winters ending 2024
# to 2026. Everywhere else the main number did.
MEDIAN_REGIONS = frozenset(
    {"bc_coast", "northern_rockies", "pacific_northwest", "sierra_california", "wasatch"}
)

# Regions blend over about this distance; far from every resort the all-region errors apply.
_BLEND_KM = 110.0
_ALL_REGIONS_WEIGHT = 0.02
_EARTH_DIAMETER_KM = 12742.0
_CHUNK = 16384


@cache
def _table() -> tuple[tuple[str, ...], np.ndarray, np.ndarray, np.ndarray]:
    """Regions, log window days, size knots, and quantiles ``(window, region, knot, low high)``.

    The last region is all regions together. The first knot is a dry forecast, with no spread.
    """
    raw = json.loads(TABLE_PATH.read_text(encoding="utf-8"))
    quantiles = np.asarray(raw["quantiles"], dtype=np.float64)
    dry = np.zeros_like(quantiles[:, :, :1])
    return (
        tuple(raw["regions"]),
        np.log(np.asarray(raw["window_days"], dtype=np.float64)),
        np.concatenate([[0.0], raw["size_knots"]]),
        np.concatenate([dry, quantiles], axis=2),
    )


@cache
def range_quantiles() -> tuple[float, float]:
    """Return the `(q_lo, q_hi)` quantile levels configured in `range_table.json`."""
    raw = json.loads(TABLE_PATH.read_text(encoding="utf-8"))
    levels = raw.get("quantile_levels")
    if levels is None:
        return (0.10, 0.90)
    if not isinstance(levels, (list, tuple)) or len(levels) != 2:
        raise ValueError(f"Expected 2 quantile_levels in {TABLE_PATH.name}, got {levels!r}")
    q_lo, q_hi = float(levels[0]), float(levels[1])
    if not (0.0 < q_lo < 0.5 < q_hi < 1.0):
        raise ValueError(f"Invalid quantile_levels {(q_lo, q_hi)!r} in {TABLE_PATH.name}")
    return (q_lo, q_hi)


def exceedance_prob_from_quantiles(
    low: float,
    mid: float,
    high: float,
    threshold: float,
    *,
    quantiles: tuple[float, float] | None = None,
) -> float:
    """Exceedance probability P(Y >= threshold) from a `(low, mid, high)` forecast triplet."""
    q_lo, q_hi = range_quantiles() if quantiles is None else quantiles
    if not (0.0 < q_lo < 0.5 < q_hi < 1.0):
        raise ValueError(f"Invalid quantile levels {(q_lo, q_hi)!r}")
    if high <= low:
        return 1.0 if mid >= threshold else 0.0
    nd = NormalDist()
    z_lo = -nd.inv_cdf(q_lo)
    z_hi = nd.inv_cdf(q_hi)
    # Tolerate float32/float64 rounding residuals when high or low is clamped to mid.
    tol = max(1e-4, 1e-5 * abs(mid))
    if high - mid <= tol or (mid - low <= tol and threshold < mid):
        sigma = max(0.25, (high - low) / (z_lo + z_hi))
        mu = low + z_lo * sigma
        z = (threshold - mu) / sigma
    elif threshold >= mid:
        sigma = max(0.25, (high - mid) / z_hi)
        z = (threshold - mid) / sigma
    else:
        sigma = max(0.25, (mid - low) / z_lo)
        z = (threshold - mid) / sigma
    return float(min(max(1.0 - nd.cdf(z), 0.0), 1.0))


def region_weights(
    lat: np.ndarray,
    lon: np.ndarray,
    resorts: Sequence[NAResort],
) -> np.ndarray:
    """How much each region's errors count at each point, shape ``(points, regions + 1)``.

    The resorts mark out where each region is.
    """
    regions = _table()[0]
    unknown = {r.score_region for r in resorts} - set(regions)
    if unknown:
        raise ValueError(f"No range for regions {sorted(unknown)}")
    a_lat = np.radians([r.lat for r in resorts])
    a_lon = np.radians([r.lon for r in resorts])
    member = np.zeros((len(resorts), len(regions) + 1))
    member[np.arange(len(resorts)), [regions.index(r.score_region) for r in resorts]] = 1.0
    p_lat = np.radians(np.asarray(lat, dtype=np.float64)).ravel()
    p_lon = np.radians(np.asarray(lon, dtype=np.float64)).ravel()
    out = np.empty((p_lat.size, len(regions) + 1))
    for i in range(0, p_lat.size, _CHUNK):
        la, lo = p_lat[i : i + _CHUNK, None], p_lon[i : i + _CHUNK, None]
        h = np.sin((la - a_lat) / 2) ** 2 + np.cos(la) * np.cos(a_lat) * np.sin((lo - a_lon) / 2) ** 2
        km = _EARTH_DIAMETER_KM * np.arcsin(np.sqrt(h))
        out[i : i + _CHUNK] = np.exp(-0.5 * (km / _BLEND_KM) ** 2) @ member
    out[:, -1] += _ALL_REGIONS_WEIGHT
    return out / out.sum(axis=1, keepdims=True)


def main_share(weights: np.ndarray) -> np.ndarray:
    """How much of the expected snow comes from NBM's main number at each point, 0 to 1."""
    uses_main = [region not in MEDIAN_REGIONS for region in _table()[0]]
    return weights @ np.array([*uses_main, True], dtype=np.float64)


def cumulative_range(
    lead_hours: Sequence[int],
    main_in: np.ndarray,
    expected_in: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Low and high running totals, each shaped like the inputs ``(steps, points)``.

    ``main_in`` is NBM's main snowfall number and ``expected_in`` the total the
    sites show, both running totals. The range always contains the shown total
    and never falls as time goes on.
    """
    _, log_windows, knots, quantiles = _table()
    low = np.empty(main_in.shape, dtype=np.float32)
    high = np.empty(main_in.shape, dtype=np.float32)
    points = np.arange(main_in.shape[1])
    for t, lead in enumerate(lead_hours):
        days = lead / 24.0
        at = np.clip(np.log(days), log_windows[0], log_windows[-1])
        w = min(int(np.searchsorted(log_windows, at, side="right")) - 1, len(log_windows) - 2)
        f = (at - log_windows[w]) / (log_windows[w + 1] - log_windows[w])
        by_region = quantiles[w] * (1.0 - f) + quantiles[w + 1] * f
        curves = np.tensordot(weights, by_region, axes=(1, 0))

        main = np.maximum(main_in[t].astype(np.float64), 0.0)
        size = main / np.sqrt(days)
        k = np.clip(np.searchsorted(knots, size, side="right") - 1, 0, len(knots) - 2)
        g = np.clip((size - knots[k]) / (knots[k + 1] - knots[k]), 0.0, 1.0)[:, None]
        rel = curves[points, k] * (1.0 - g) + curves[points, k + 1] * g
        spread = rel * np.maximum(main, 0.5 * np.sqrt(days))[:, None]
        low[t] = np.clip(main + spread[:, 0], 0.0, expected_in[t])
        high[t] = np.maximum(main + spread[:, 1], expected_in[t])
    return np.maximum.accumulate(low, axis=0), np.maximum.accumulate(high, axis=0)


def add_expected_and_ranges(cycle: ConusCycleData, resorts: Sequence[NAResort]) -> None:
    """Set the expected snow and its low and high ends on every map grid."""
    for grid in cycle.grids.values():
        shape = grid.snow_main_in.shape
        lats, lons = grid.spec.latlon_mesh()
        weights = region_weights(lats, lons, resorts)
        share = main_share(weights).astype(np.float32)
        main = np.cumsum(grid.snow_main_in, axis=0, dtype=np.float32).reshape(shape[0], -1)
        median = np.cumsum(grid.snow_p50_in, axis=0, dtype=np.float32).reshape(shape[0], -1)
        expected = median + (main - median) * share
        low, high = cumulative_range(cycle.lead_hours, main, expected, weights)
        grid.cum_snow_p50_in = expected.reshape(shape)
        grid.cum_snow_p10_in = low.reshape(shape)
        grid.cum_snow_p90_in = high.reshape(shape)
