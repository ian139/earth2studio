"""Regional elevation grids for the snowfall UI topographic maps.

Elevations come from the public AWS Terrarium terrain tiles, resampled onto a
regular lat/lon grid and cached as ``ui_dem_<region>.npz``.
"""

from __future__ import annotations

import base64
import io
import math
import os
import tempfile
import urllib.request
import zipfile
from http.client import HTTPException
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from snowfall.catalog import load_pilot_catalog

# ((south, west), (north, east)) in degrees.
REGION_DEM_BOUNDS: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "green_mountains": ((42.5, -74.5), (45.1, -71.3)),
    "wasatch": ((39.85, -112.35), (41.55, -110.85)),
}
DEFAULT_WIDTH = 220
DEFAULT_HEIGHT = 180

_TILE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
_TILE_SIZE = 256
_TIMEOUT_S = 10.0
_M_TO_FT = 3.28084
_SOURCE_AWS = "aws_terrarium"
_SOURCE_SYNTHETIC = "synthetic"
# Gaussian radius of each synthetic mountain in the offline fallback.
_SYNTHETIC_SIGMA_KM = 8.0


def _grid_axes(region: str, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (lats north to south, lons west to east), inclusive of the bounds."""
    (south, west), (north, east) = REGION_DEM_BOUNDS[region]
    return np.linspace(north, south, height), np.linspace(west, east, width)


def _to_int16_ft(elev_ft: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(elev_ft), 0, 32767).astype("<i2")


def _fetch_tile_ft(zoom: int, x: int, y: int) -> np.ndarray:
    url = _TILE_URL.format(z=zoom, x=x, y=y)
    with urllib.request.urlopen(url, timeout=_TIMEOUT_S) as resp:  # noqa: S310 - fixed https URL
        data = resp.read()
    with Image.open(io.BytesIO(data)) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.float64)
    elev_m = rgb[..., 0] * 256.0 + rgb[..., 1] + rgb[..., 2] / 256.0 - 32768.0
    return elev_m * _M_TO_FT


def fetch_terrarium_dem(
    region: str,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    zoom: int = 8,
) -> np.ndarray:
    """Download Terrarium tiles and resample them to a regular lat/lon grid.

    Returns little-endian int16 feet with shape ``(height, width)``; row 0 is the
    north edge and column 0 the west edge. Raises ``KeyError`` for an unknown
    region and ``OSError`` or ``HTTPException`` when a download fails.
    """
    lats, lons = _grid_axes(region, width, height)

    # Global Web Mercator pixel coordinates, shifted so integers are pixel centers.
    world_px = _TILE_SIZE * 2**zoom
    px = (lons + 180.0) / 360.0 * world_px - 0.5
    py = (1.0 - np.arcsinh(np.tan(np.radians(lats))) / math.pi) / 2.0 * world_px - 0.5

    # Tiles covering every bilinear neighbor (floor and floor + 1).
    x_min = math.floor(px[0]) // _TILE_SIZE
    x_max = (math.floor(px[-1]) + 1) // _TILE_SIZE
    y_min = math.floor(py[0]) // _TILE_SIZE
    y_max = (math.floor(py[-1]) + 1) // _TILE_SIZE
    mosaic = np.block(
        [
            [_fetch_tile_ft(zoom, x, y) for x in range(x_min, x_max + 1)]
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


def _synthetic_dem(region: str) -> np.ndarray:
    """Approximate terrain offline: one Gaussian mountain per catalog resort."""
    lats, lons = _grid_axes(region, DEFAULT_WIDTH, DEFAULT_HEIGHT)
    resorts = load_pilot_catalog().resorts_for_region(region)
    floor_ft = min(r.base_ft for r in resorts)
    elev = np.full((DEFAULT_HEIGHT, DEFAULT_WIDTH), floor_ft, dtype=np.float64)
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
        return None  # Missing or unreadable: rebuild it.


def _write_cache(path: Path, elev_ft: np.ndarray, source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(fh, elev_ft=elev_ft, source=np.array(source))
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def load_region_dem(
    region: str,
    *,
    store_dir: Path | None = None,
    allow_fetch: bool = True,
) -> dict[str, Any]:
    """Return the JSON-serializable DEM payload for a pilot region.

    Uses the cache in ``store_dir`` when present, then the network, then a
    synthetic grid (``source == "synthetic"``). The synthetic grid is never
    cached, so real terrain replaces it once the network is back.

    Raises ``KeyError`` for an unknown region.
    """
    bounds = REGION_DEM_BOUNDS[region]
    cache_path = Path(store_dir) / f"ui_dem_{region}.npz" if store_dir is not None else None

    loaded = _read_cache(cache_path) if cache_path is not None else None
    if loaded is None and allow_fetch:
        try:
            loaded = fetch_terrarium_dem(region), _SOURCE_AWS
        except (OSError, HTTPException):
            pass  # Offline: fall through to the synthetic grid.
        else:
            if cache_path is not None:
                _write_cache(cache_path, *loaded)
    elev_ft, source = loaded if loaded is not None else (_synthetic_dem(region), _SOURCE_SYNTHETIC)

    height, width = elev_ft.shape
    return {
        "region": region,
        "bounds": [list(corner) for corner in bounds],
        "width": width,
        "height": height,
        "dtype": "int16",
        "endian": "little",
        "source": source,
        "elev_ft_b64": base64.b64encode(elev_ft.astype("<i2").tobytes()).decode("ascii"),
    }
