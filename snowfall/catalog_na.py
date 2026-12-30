"""North America ski resort catalog loader covering all 391 ski-tracker resorts."""

from __future__ import annotations

import json
import math
import os
import tempfile
from http.client import HTTPException
from pathlib import Path
from typing import Any

from snowfall.catalog import PilotResort, load_pilot_catalog
from snowfall.regions import assign_na_region, fetch_terrarium_tile_ft

#: Checkout of the ski-tracker repo, the source of resort metadata and observations.
SKI_TRACKER_DIR = Path(os.environ.get("SKI_TRACKER_DIR", "../ski-tracker"))
DEFAULT_REGISTRY_PATH = SKI_TRACKER_DIR / "scraper" / "registry.json"
_BACKFILL_FILENAME = "elevation_backfill.json"
_BACKFILL_ZOOM = 10
_TILE_SIZE = 256
_DEFAULT_FALLBACK_BASE_FT = 800.0
_DEFAULT_FALLBACK_VERT_FT = 500.0
_MIN_VERT_FT = 200.0


def _read_backfill_cache(path: Path) -> dict[str, float]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {
                str(k): float(v)
                for k, v in data.items()
                if isinstance(v, (int, float))
            }
    except (OSError, ValueError, TypeError):
        pass
    return {}


def _write_backfill_cache(path: Path, values: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(values, fh, indent=2, sort_keys=True)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _fetch_point_elevation_ft(
    lat: float,
    lon: float,
    *,
    zoom: int = _BACKFILL_ZOOM,
    tile_cache: dict[tuple[int, int, int], Any] | None = None,
) -> float:
    """Sample point elevation in feet from AWS Terrarium tiles."""
    world_px = _TILE_SIZE * 2**zoom
    px = (lon + 180.0) / 360.0 * world_px
    py = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * world_px
    tx = math.floor(px) // _TILE_SIZE
    ty = math.floor(py) // _TILE_SIZE
    key = (zoom, tx, ty)
    if tile_cache is not None and key in tile_cache:
        tile = tile_cache[key]
    else:
        tile = fetch_terrarium_tile_ft(zoom, tx, ty)
        if tile_cache is not None:
            tile_cache[key] = tile
    lx = min(_TILE_SIZE - 1, max(0, int(px - tx * _TILE_SIZE)))
    ly = min(_TILE_SIZE - 1, max(0, int(py - ty * _TILE_SIZE)))
    return float(tile[ly, lx])


def _resolve_elevations(
    slug: str,
    stats: dict[str, Any],
    lat: float,
    lon: float,
    *,
    backfill_cache: dict[str, float],
    dirty: list[bool],
    allow_elevation_fetch: bool,
    tile_cache: dict[tuple[int, int, int], Any],
) -> tuple[float, float]:
    raw_base = stats.get("baseFt")
    raw_summit = stats.get("summitFt")
    raw_vert = stats.get("verticalFt")

    base = float(raw_base) if isinstance(raw_base, (int, float)) else None
    summit = float(raw_summit) if isinstance(raw_summit, (int, float)) else None
    vert = (
        float(raw_vert)
        if isinstance(raw_vert, (int, float)) and raw_vert > 0
        else None
    )

    if base is not None and summit is not None and summit > base:
        return base, summit

    # Try filling missing values from verticalFt if one endpoint is present.
    if base is not None and summit is None:
        return base, base + (vert if vert is not None else _MIN_VERT_FT)
    if summit is not None and base is None:
        resolved_base = max(0.0, summit - (vert if vert is not None else _MIN_VERT_FT))
        if summit <= resolved_base:
            summit = resolved_base + _MIN_VERT_FT
        return resolved_base, summit

    # Both endpoints missing (or invalid): use Terrarium point elevation cache / fetch.
    point_ft = backfill_cache.get(slug)
    if point_ft is None and allow_elevation_fetch:
        try:
            point_ft = _fetch_point_elevation_ft(lat, lon, tile_cache=tile_cache)
        except (OSError, HTTPException, ValueError):
            point_ft = None
        else:
            backfill_cache[slug] = round(point_ft, 1)
            dirty[0] = True

    span = max(_MIN_VERT_FT, vert if vert is not None else _DEFAULT_FALLBACK_VERT_FT)
    if point_ft is not None and point_ft > 0:
        resolved_base = max(0.0, round(point_ft - 0.5 * span, 1))
        resolved_summit = round(max(resolved_base + _MIN_VERT_FT, point_ft + 0.5 * span), 1)
        return resolved_base, resolved_summit

    return _DEFAULT_FALLBACK_BASE_FT, _DEFAULT_FALLBACK_BASE_FT + span


def load_na_catalog(
    registry_path: Path | None = None,
    *,
    store_dir: Path | None = None,
    allow_elevation_fetch: bool = True,
) -> list[PilotResort]:
    """Load all North America ski resorts from ``ski-tracker/scraper/registry.json``.

    Preserves exact pilot region assignments (``wasatch``, ``green_mountains``)
    and ``primary_station_id`` for all 24 pilot resorts from
    ``load_pilot_catalog()``. Missing elevations are backfilled via AWS
    Terrarium point elevations (cached in ``<store_dir>/elevation_backfill.json``)
    with a safe offline fallback guaranteeing ``base_ft < mid_ft < summit_ft``.
    """
    path = Path(registry_path) if registry_path is not None else DEFAULT_REGISTRY_PATH
    raw_entries: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))

    pilot_catalog = load_pilot_catalog()
    pilot_by_slug = pilot_catalog.resorts_by_slug
    pilot_regions = {slug: r.region for slug, r in pilot_by_slug.items()}

    cache_path = Path(store_dir) / _BACKFILL_FILENAME if store_dir is not None else None
    backfill_cache = _read_backfill_cache(cache_path) if cache_path is not None else {}
    dirty = [False]
    tile_cache: dict[tuple[int, int, int], Any] = {}

    resorts: list[PilotResort] = []
    for entry in raw_entries:
        # The registry also lists the Alps and Japan, which have their own forecast.
        if entry["country"] not in ("US", "CA"):
            continue
        slug = str(entry["slug"])
        name = str(entry["name"])
        state = str(entry["region"])
        lat = float(entry["lat"])
        lon = float(entry["lon"])
        stats = entry.get("stats") or {}

        region = assign_na_region(slug, state, lat, lon, pilot_regions=pilot_regions)
        pilot_resort = pilot_by_slug.get(slug)
        primary_station_id = (
            pilot_resort.primary_station_id if pilot_resort is not None else None
        )

        if (
            pilot_resort is not None
            and pilot_resort.summit_ft > pilot_resort.base_ft
            and (stats.get("baseFt") is None or stats.get("summitFt") is None)
        ):
            base_ft, summit_ft = pilot_resort.base_ft, pilot_resort.summit_ft
        else:
            base_ft, summit_ft = _resolve_elevations(
                slug,
                stats,
                lat,
                lon,
                backfill_cache=backfill_cache,
                dirty=dirty,
                allow_elevation_fetch=allow_elevation_fetch,
                tile_cache=tile_cache,
            )

        resorts.append(
            PilotResort(
                slug=slug,
                name=name,
                region=region,
                lat=lat,
                lon=lon,
                base_ft=base_ft,
                summit_ft=summit_ft,
                primary_station_id=primary_station_id,
            )
        )

    if cache_path is not None and dirty[0]:
        _write_backfill_cache(cache_path, backfill_cache)

    return resorts
