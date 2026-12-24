"""North America ski region definitions and regional Terrarium DEM loader."""

from __future__ import annotations

import base64
import io
import math
import os
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from snowfall.catalog import WASATCH_RESORT_SLUGS

PILOT_CALIBRATED_REGIONS: frozenset[str] = frozenset({"wasatch", "green_mountains"})

DEFAULT_DEM_WIDTH = 220
DEFAULT_DEM_HEIGHT = 180

TERRARIUM_TILE_URL = (
    "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
)
_TILE_SIZE = 256
_TIMEOUT_S = 10.0
M_TO_FT = 3.28084
_SOURCE_AWS = "aws_terrarium"
_SOURCE_SYNTHETIC = "synthetic"
_SYNTHETIC_SIGMA_KM = 12.0


@dataclass(frozen=True)
class RegionSpec:
    """Metadata and DEM bounding box for a North America ski region."""

    id: str
    name: str
    tz: str
    calibrated: bool
    bounds: tuple[tuple[float, float], tuple[float, float]]  # ((south, west), (north, east))


# Pilot bounds match snowfall/ui/dem_grid.py exactly; all other regions have
# tight padded bounds around their assigned resorts from ski-tracker registry.json.
NA_REGIONS: dict[str, RegionSpec] = {
    "wasatch": RegionSpec(
        id="wasatch",
        name="Wasatch",
        tz="America/Denver",
        calibrated=True,
        bounds=((39.85, -112.35), (41.55, -110.85)),
    ),
    "green_mountains": RegionSpec(
        id="green_mountains",
        name="Green Mountains",
        tz="America/New_York",
        calibrated=True,
        bounds=((42.5, -74.5), (45.1, -71.3)),
    ),
    "northern_new_england": RegionSpec(
        id="northern_new_england",
        name="Northern New England",
        tz="America/New_York",
        calibrated=False,
        bounds=((42.65, -72.55), (45.85, -67.9)),
    ),
    "southern_new_england": RegionSpec(
        id="southern_new_england",
        name="Southern New England",
        tz="America/New_York",
        calibrated=False,
        bounds=((41.15, -73.7), (43.1, -70.7)),
    ),
    "ny_catskills_adirondacks": RegionSpec(
        id="ny_catskills_adirondacks",
        name="New York",
        tz="America/New_York",
        calibrated=False,
        bounds=((40.9, -80.1), (45.1, -73.1)),
    ),
    "mid_atlantic_appalachians": RegionSpec(
        id="mid_atlantic_appalachians",
        name="Mid-Atlantic & Appalachians",
        tz="America/New_York",
        calibrated=False,
        bounds=((34.75, -83.95), (42.2, -73.85)),
    ),
    "midwest_great_lakes": RegionSpec(
        id="midwest_great_lakes",
        name="Midwest & Great Lakes",
        tz="America/Chicago",
        calibrated=False,
        bounds=((38.15, -96.25), (48.05, -80.9)),
    ),
    "colorado_rockies": RegionSpec(
        id="colorado_rockies",
        name="Colorado & Southwest Rockies",
        tz="America/Denver",
        calibrated=False,
        bounds=((33.0, -113.25), (40.85, -104.85)),
    ),
    "northern_rockies": RegionSpec(
        id="northern_rockies",
        name="Northern Rockies",
        tz="America/Denver",
        calibrated=False,
        bounds=((40.95, -117.0), (48.85, -103.45)),
    ),
    "sierra_california": RegionSpec(
        id="sierra_california",
        name="Sierra & California",
        tz="America/Los_Angeles",
        calibrated=False,
        bounds=((33.85, -122.6), (41.7, -115.3)),
    ),
    "pacific_northwest": RegionSpec(
        id="pacific_northwest",
        name="Pacific Northwest",
        tz="America/Los_Angeles",
        calibrated=False,
        bounds=((41.7, -123.1), (49.25, -116.75)),
    ),
    "canadian_rockies": RegionSpec(
        id="canadian_rockies",
        name="Canadian Rockies",
        tz="America/Edmonton",
        calibrated=False,
        bounds=((48.75, -119.65), (53.15, -113.85)),
    ),
    "bc_coast": RegionSpec(
        id="bc_coast",
        name="BC Coast & Interior",
        tz="America/Vancouver",
        calibrated=False,
        bounds=((48.7, -127.65), (55.75, -119.5)),
    ),
    "ontario": RegionSpec(
        id="ontario",
        name="Ontario",
        tz="America/Toronto",
        calibrated=False,
        bounds=((43.15, -89.75), (48.65, -75.95)),
    ),
    "quebec": RegionSpec(
        id="quebec",
        name="Quebec",
        tz="America/Toronto",
        calibrated=False,
        bounds=((44.7, -76.35), (47.65, -70.1)),
    ),
}

_WASATCH_BOUNDS = NA_REGIONS["wasatch"].bounds


def assign_na_region(
    slug: str,
    state: str,
    lat: float,
    lon: float,
    *,
    pilot_regions: dict[str, str] | None = None,
) -> str:
    """Map a ski resort to its ``NA_REGIONS`` key.

    Preserves exact pilot region assignments for all 24 Wasatch/Vermont pilot
    resorts.
    """
    if pilot_regions is not None and slug in pilot_regions:
        return pilot_regions[slug]
    if slug in WASATCH_RESORT_SLUGS:
        return "wasatch"
    (s, w), (n, e) = _WASATCH_BOUNDS
    if state == "UT" and s <= lat <= n and w <= lon <= e:
        return "wasatch"
    if state == "VT":
        return "green_mountains"
    if state in {"NH", "ME"}:
        return "northern_new_england"
    if state in {"MA", "CT", "RI"}:
        return "southern_new_england"
    if state == "NY":
        return "ny_catskills_adirondacks"
    if state in {"NJ", "PA", "MD", "WV", "VA", "NC", "TN"}:
        return "mid_atlantic_appalachians"
    if state in {"MI", "WI", "MN", "OH", "IL", "IA", "IN", "MO"}:
        return "midwest_great_lakes"
    if state in {"CO", "NM", "AZ"} or (state == "UT" and lat < s):
        return "colorado_rockies"
    if state in {"WY", "MT", "ID", "SD"} or (state == "UT" and lat > n):
        return "northern_rockies"
    if state in {"CA", "NV"}:
        return "sierra_california"
    if state in {"WA", "OR"}:
        return "pacific_northwest"
    if state == "AB" or (state == "BC" and lon >= -119.5):
        return "canadian_rockies"
    if state == "BC":
        return "bc_coast"
    if state == "ON":
        return "ontario"
    if state == "QC":
        return "quebec"
    raise ValueError(f"Cannot assign region for resort {slug!r} (state={state!r})")


def _grid_axes(
    bounds: tuple[tuple[float, float], tuple[float, float]], width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    (south, west), (north, east) = bounds
    return np.linspace(north, south, height), np.linspace(west, east, width)


def _to_int16_ft(elev_ft: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(elev_ft), 0, 32767).astype("<i2")


def _select_zoom(
    bounds: tuple[tuple[float, float], tuple[float, float]], width: int
) -> int:
    (_, west), (_, east) = bounds
    lon_span = max(0.25, east - west)
    target_world_px = 360.0 * (width * 1.5) / lon_span
    z = math.ceil(math.log2(max(1.0, target_world_px / _TILE_SIZE)))
    return max(5, min(8, z))


def fetch_terrarium_tile_ft(zoom: int, x: int, y: int) -> np.ndarray:
    """Fetch a single AWS Terrarium PNG tile and decode elevations to feet."""
    url = TERRARIUM_TILE_URL.format(z=zoom, x=x, y=y)
    with urllib.request.urlopen(url, timeout=_TIMEOUT_S) as resp:  # noqa: S310 - fixed https URL
        data = resp.read()
    with Image.open(io.BytesIO(data)) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.float64)
    elev_m = rgb[..., 0] * 256.0 + rgb[..., 1] + rgb[..., 2] / 256.0 - 32768.0
    return elev_m * M_TO_FT


def fetch_na_terrarium_dem(
    region: str,
    *,
    width: int = DEFAULT_DEM_WIDTH,
    height: int = DEFAULT_DEM_HEIGHT,
    zoom: int | None = None,
) -> np.ndarray:
    """Download Terrarium tiles and resample onto a regular lat/lon grid."""
    bounds = NA_REGIONS[region].bounds
    effective_zoom = zoom if zoom is not None else _select_zoom(bounds, width)
    lats, lons = _grid_axes(bounds, width, height)

    world_px = _TILE_SIZE * 2**effective_zoom
    px = (lons + 180.0) / 360.0 * world_px - 0.5
    py = (1.0 - np.arcsinh(np.tan(np.radians(lats))) / math.pi) / 2.0 * world_px - 0.5

    x_min = math.floor(px[0]) // _TILE_SIZE
    x_max = (math.floor(px[-1]) + 1) // _TILE_SIZE
    y_min = math.floor(py[0]) // _TILE_SIZE
    y_max = (math.floor(py[-1]) + 1) // _TILE_SIZE
    mosaic = np.block(
        [
            [fetch_terrarium_tile_ft(effective_zoom, x, y) for x in range(x_min, x_max + 1)]
            for y in range(y_min, y_max + 1)
        ]
    )

    px -= x_min * _TILE_SIZE
    py -= y_min * _TILE_SIZE
    x0 = np.floor(px).astype(int)
    y0 = np.floor(py).astype(int)
    fx = px - x0
    fy = (py - y0)[:, None]
    top = mosaic[np.ix_(y0, x0)] * (1.0 - fx) + mosaic[np.ix_(y0, x0 + 1)] * fx
    bottom = mosaic[np.ix_(y0 + 1, x0)] * (1.0 - fx) + mosaic[np.ix_(y0 + 1, x0 + 1)] * fx
    return _to_int16_ft(top * (1.0 - fy) + bottom * fy)


def _synthetic_dem(region: str, width: int, height: int) -> np.ndarray:
    """Offline fallback DEM: one Gaussian peak per resort in the region."""
    bounds = NA_REGIONS[region].bounds
    lats, lons = _grid_axes(bounds, width, height)
    try:
        from snowfall.catalog_na import load_na_catalog

        resorts = [
            r for r in load_na_catalog(allow_elevation_fetch=False) if r.region == region
        ]
    except Exception:
        resorts = []

    if not resorts:
        return np.zeros((height, width), dtype="<i2")

    floor_ft = min(r.base_ft for r in resorts)
    elev = np.full((height, width), floor_ft, dtype=np.float64)
    for r in resorts:
        dy_km = (lats - r.lat)[:, None] * 111.2
        dx_km = (lons - r.lon) * 111.2 * math.cos(math.radians(r.lat))
        falloff = np.exp(-(dx_km**2 + dy_km**2) / (2.0 * _SYNTHETIC_SIGMA_KM**2))
        np.maximum(elev, floor_ft + (r.summit_ft - floor_ft) * falloff, out=elev)
    return _to_int16_ft(elev)


def _read_cache(path: Path) -> tuple[np.ndarray, str] | None:
    try:
        with np.load(path, allow_pickle=False) as cached:
            return cached["elev_ft"], str(cached["source"])
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None


def _write_cache(path: Path, elev_ft: np.ndarray, source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(fh, elev_ft=elev_ft, source=np.array(source))
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def load_na_region_dem(
    region: str,
    *,
    store_dir: Path | None = None,
    allow_fetch: bool = True,
    width: int = DEFAULT_DEM_WIDTH,
    height: int = DEFAULT_DEM_HEIGHT,
) -> dict[str, Any]:
    """Return the JSON-serializable DEM payload for a North America region.

    Uses the ``ui_dem_<region>.npz`` cache in ``store_dir`` when present, then
    downloads AWS Terrarium terrain tiles, and falls back offline to a synthetic
    Gaussian grid (never cached). Wire format matches ``snowfall/ui/dem_grid.py``.
    """
    spec = NA_REGIONS[region]
    cache_path = (
        Path(store_dir) / f"ui_dem_{region}.npz" if store_dir is not None else None
    )

    loaded = _read_cache(cache_path) if cache_path is not None else None
    if loaded is None and allow_fetch:
        try:
            loaded = (
                fetch_na_terrarium_dem(region, width=width, height=height),
                _SOURCE_AWS,
            )
        except (OSError, HTTPException):
            pass
        else:
            if cache_path is not None:
                _write_cache(cache_path, *loaded)

    elev_ft, source = (
        loaded
        if loaded is not None
        else (_synthetic_dem(region, width, height), _SOURCE_SYNTHETIC)
    )
    out_h, out_w = elev_ft.shape
    return {
        "region": region,
        "bounds": [list(corner) for corner in spec.bounds],
        "width": out_w,
        "height": out_h,
        "dtype": "int16",
        "endian": "little",
        "source": source,
        "elev_ft_b64": base64.b64encode(elev_ft.astype("<i2").tobytes()).decode(
            "ascii"
        ),
    }
