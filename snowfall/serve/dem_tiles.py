"""Fetch and encode low-zoom North America Terrarium DEM tiles as lossless WebP."""

from __future__ import annotations

import io
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
from pathlib import Path

import numpy as np
from PIL import Image

TERRARIUM_URL = (
    "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
)
NA_BOUNDS = (-145.0, -45.0, 18.0, 64.0)  # (lon_min, lon_max, lat_min, lat_max)
DEFAULT_ZOOMS = (2, 3, 4, 5)
_TIMEOUT_S = 20
# Low-zoom tiles feed hillshade only: clamp underwater ocean bathymetry (< -100m,
# hidden under the water layer; Death Valley is -86m) and quantize to 16m steps.
_OCEAN_FLOOR_M = -100
_HILLSHADE_STEP_M = 16


def _quantize_hillshade_rgb(img: Image.Image) -> Image.Image:
    arr = np.asarray(img.convert("RGB"), dtype=np.int32)
    elev = arr[..., 0] * 256 + arr[..., 1] - 32768
    elev = np.where(elev < _OCEAN_FLOOR_M, 0, elev)
    q = np.rint(elev / _HILLSHADE_STEP_M).astype(np.int32) * _HILLSHADE_STEP_M + 32768
    out = np.zeros_like(arr, dtype=np.uint8)
    out[..., 0] = np.clip(q >> 8, 0, 255).astype(np.uint8)
    out[..., 1] = (q & 0xFF).astype(np.uint8)
    return Image.fromarray(out)


def tile_range(
    zoom: int, bounds: tuple[float, float, float, float] = NA_BOUNDS
) -> tuple[int, int, int, int]:
    """Return inclusive ``(x_min, x_max, y_min, y_max)`` Web Mercator tile indices."""
    lon_min, lon_max, lat_min, lat_max = bounds
    n = 1 << zoom
    x_min = max(0, min(n - 1, math.floor((lon_min + 180.0) / 360.0 * n)))
    x_max = max(0, min(n - 1, math.floor((lon_max + 180.0) / 360.0 * n)))
    y_min = max(
        0,
        min(
            n - 1,
            math.floor(
                (1.0 - math.asinh(math.tan(math.radians(lat_max))) / math.pi) / 2.0 * n
            ),
        ),
    )
    y_max = max(
        0,
        min(
            n - 1,
            math.floor(
                (1.0 - math.asinh(math.tan(math.radians(lat_min))) / math.pi) / 2.0 * n
            ),
        ),
    )
    return x_min, x_max, y_min, y_max


def iter_dem_tiles(
    zooms: tuple[int, ...] = DEFAULT_ZOOMS,
    bounds: tuple[float, float, float, float] = NA_BOUNDS,
) -> list[tuple[int, int, int]]:
    """List all ``(z, x, y)`` tiles covering ``bounds`` at ``zooms``."""
    out: list[tuple[int, int, int]] = []
    for z in zooms:
        x_min, x_max, y_min, y_max = tile_range(z, bounds)
        for x in range(x_min, x_max + 1):
            for y in range(y_min, y_max + 1):
                out.append((z, x, y))
    return out


def _fetch_one(z: int, x: int, y: int, dest: Path) -> bool:
    if dest.is_file():
        return True
    url = TERRARIUM_URL.format(z=z, x=x, y=y)
    req = urllib.request.Request(url, headers={"User-Agent": "snowfall-dem-sync/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as resp:  # noqa: S310
            png_bytes = resp.read()
        with Image.open(io.BytesIO(png_bytes)) as img:
            rgb = _quantize_hillshade_rgb(img)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".webp.tmp")
            rgb.save(tmp, format="WEBP", lossless=True, method=4)
            tmp.replace(dest)
        return True
    except (OSError, HTTPException) as exc:
        print(f"Could not fetch DEM tile {z}/{x}/{y}: {exc}")
        return False


def ensure_dem_tiles(
    dem_dir: Path,
    *,
    zooms: tuple[int, ...] = DEFAULT_ZOOMS,
    bounds: tuple[float, float, float, float] = NA_BOUNDS,
    max_workers: int = 8,
) -> int:
    """Download missing low-zoom Terrarium tiles into ``dem_dir/{z}/{x}/{y}.webp``."""
    dem_dir = Path(dem_dir)
    missing = [
        (z, x, y, dem_dir / str(z) / str(x) / f"{y}.webp")
        for z, x, y in iter_dem_tiles(zooms, bounds)
        if not (dem_dir / str(z) / str(x) / f"{y}.webp").is_file()
    ]
    if not missing:
        return 0
    written = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_fetch_one, z, x, y, dest) for z, x, y, dest in missing]
        for fut in as_completed(futures):
            if fut.result():
                written += 1
    return written


def export_dem_tiles(dem_dir: Path, out_dem_dir: Path) -> dict[str, int]:
    """Copy cached lossless WebP DEM tiles from ``dem_dir`` to ``out_dem_dir``."""
    import shutil

    dem_dir = Path(dem_dir)
    out_dem_dir = Path(out_dem_dir)
    copied: dict[str, int] = {}
    if not dem_dir.is_dir():
        return copied
    for src in sorted(dem_dir.rglob("*.webp")):
        if not src.is_file():
            continue
        rel = src.relative_to(dem_dir).as_posix()
        dst = out_dem_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied[f"dem/{rel}"] = dst.stat().st_size
    return copied
