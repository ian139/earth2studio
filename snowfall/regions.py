"""North America ski region definitions and Terrarium elevation tiles."""

from __future__ import annotations

import io
import urllib.request
from dataclasses import dataclass

import numpy as np
from PIL import Image

from snowfall.catalog import WASATCH_RESORT_SLUGS

PILOT_CALIBRATED_REGIONS: frozenset[str] = frozenset({"wasatch", "green_mountains"})

TERRARIUM_TILE_URL = (
    "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
)
_TIMEOUT_S = 10.0
M_TO_FT = 3.28084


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


def fetch_terrarium_tile_ft(zoom: int, x: int, y: int) -> np.ndarray:
    """Fetch a single AWS Terrarium PNG tile and decode elevations to feet."""
    url = TERRARIUM_TILE_URL.format(z=zoom, x=x, y=y)
    with urllib.request.urlopen(url, timeout=_TIMEOUT_S) as resp:  # noqa: S310 - fixed https URL
        data = resp.read()
    with Image.open(io.BytesIO(data)) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.float64)
    elev_m = rgb[..., 0] * 256.0 + rgb[..., 1] + rgb[..., 2] / 256.0 - 32768.0
    return elev_m * M_TO_FT
