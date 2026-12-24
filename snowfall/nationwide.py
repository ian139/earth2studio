"""Nationwide US ski resort catalog built from ski-tracker resorts.json with pilot fallback."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from snowfall.catalog import load_pilot_catalog

DEFAULT_RESORTS_JSON = Path("/Users/ian/Projects/ski-tracker/worker/resorts.json")

CONUS_BOUNDS: tuple[tuple[float, float], tuple[float, float]] = (
    (24.0, -125.5),
    (50.0, -66.5),
)

VALID_REGIONS = frozenset(
    {
        "pnw",
        "sierra",
        "wasatch_tetons",
        "colorado_rockies",
        "northern_rockies",
        "northeast",
        "midwest",
        "southeast",
        "alaska",
        "other",
    }
)

STATE_TO_REGION: dict[str, str] = {
    # Pacific Northwest
    "WA": "pnw",
    "OR": "pnw",
    # Sierra Nevada
    "CA": "sierra",
    "NV": "sierra",
    # Wasatch & Tetons
    "UT": "wasatch_tetons",
    "WY": "wasatch_tetons",
    # Colorado & Southern Rockies
    "CO": "colorado_rockies",
    "NM": "colorado_rockies",
    "AZ": "colorado_rockies",
    # Northern Rockies
    "ID": "northern_rockies",
    "MT": "northern_rockies",
    "SD": "northern_rockies",
    # Northeast
    "VT": "northeast",
    "NH": "northeast",
    "ME": "northeast",
    "NY": "northeast",
    "MA": "northeast",
    "CT": "northeast",
    "RI": "northeast",
    "PA": "northeast",
    "NJ": "northeast",
    # Midwest
    "MI": "midwest",
    "WI": "midwest",
    "MN": "midwest",
    "IA": "midwest",
    "IL": "midwest",
    "IN": "midwest",
    "OH": "midwest",
    "MO": "midwest",
    "ND": "midwest",
    "NE": "midwest",
    "KS": "midwest",
    # Southeast / Mid-Atlantic / Appalachia
    "NC": "southeast",
    "VA": "southeast",
    "WV": "southeast",
    "MD": "southeast",
    "TN": "southeast",
    "GA": "southeast",
    "SC": "southeast",
    "KY": "southeast",
    "AL": "southeast",
    "AR": "southeast",
    "DE": "southeast",
    "DC": "southeast",
    "FL": "southeast",
    "LA": "southeast",
    "MS": "southeast",
    "OK": "southeast",
    "TX": "southeast",
    # Alaska
    "AK": "alaska",
    # Hawaii
    "HI": "other",
}

US_STATE_CODES = frozenset(STATE_TO_REGION.keys())

_REGIONAL_DEFAULT_ELEVATIONS_FT: dict[str, tuple[float, float]] = {
    "pnw": (4000.0, 6500.0),
    "sierra": (6200.0, 8800.0),
    "wasatch_tetons": (6500.0, 9600.0),
    "colorado_rockies": (8400.0, 11800.0),
    "northern_rockies": (4500.0, 7600.0),
    "northeast": (1200.0, 3200.0),
    "midwest": (900.0, 1500.0),
    "southeast": (3200.0, 4800.0),
    "alaska": (500.0, 3500.0),
    "other": (2000.0, 4000.0),
}

_PILOT_REGION_MAP: dict[str, tuple[str, str]] = {
    "wasatch": ("UT", "wasatch_tetons"),
    "green_mountains": ("VT", "northeast"),
}

_TITLE_LOWER_WORDS = frozenset({"at", "of", "the", "and", "in", "on", "to"})


@dataclass(frozen=True)
class USResort:
    """US ski resort entry with state, mountain corridor region, and elevation profile."""

    slug: str
    name: str
    state: str
    region: str
    lat: float
    lon: float
    base_ft: float
    mid_ft: float
    summit_ft: float
    is_pilot: bool = False


def region_for_state(state: str) -> str:
    """Map a 2-letter US state code to its corridor/region identifier."""
    return STATE_TO_REGION.get(state.upper().strip(), "other")


def _title_from_slug(slug: str) -> str:
    words = slug.replace("_", "-").split("-")
    titled: list[str] = []
    for idx, word in enumerate(words):
        if not word:
            continue
        if idx > 0 and word.lower() in _TITLE_LOWER_WORDS:
            titled.append(word.lower())
        elif word.lower() == "mt":
            titled.append("Mt.")
        else:
            titled.append(word.capitalize())
    return " ".join(titled) if titled else slug


def _is_in_conus(lat: float, lon: float) -> bool:
    (lat_min, lon_min), (lat_max, lon_max) = CONUS_BOUNDS
    return lat_min <= lat <= lat_max and lon_min <= lon <= lon_max


def _pilot_to_us_resorts() -> tuple[USResort, ...]:
    catalog = load_pilot_catalog()
    out: list[USResort] = []
    for r in catalog.resorts:
        state, region = _PILOT_REGION_MAP.get(r.region, ("", "other"))
        out.append(
            USResort(
                slug=r.slug,
                name=r.name,
                state=state,
                region=region,
                lat=float(r.lat),
                lon=float(r.lon),
                base_ft=float(r.base_ft),
                mid_ft=float(r.mid_ft),
                summit_ft=float(r.summit_ft),
                is_pilot=True,
            )
        )
    return tuple(out)


def load_us_resorts(
    resorts_json_path: Path | str | None = None,
    *,
    conus_only: bool = True,
    elevations_override: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[USResort, ...]:
    """Load US ski resorts from ski-tracker `resorts.json`, merging pilot metadata.

    Falls back to the 24 built-in pilot resorts when `resorts_json_path` does not exist.
    """
    path = DEFAULT_RESORTS_JSON if resorts_json_path is None else Path(resorts_json_path)
    if not path.exists():
        pilot_resorts = _pilot_to_us_resorts()
        if conus_only:
            pilot_resorts = tuple(r for r in pilot_resorts if _is_in_conus(r.lat, r.lon))
        return pilot_resorts

    raw_entries = json.loads(path.read_text(encoding="utf-8"))
    pilot_by_slug = load_pilot_catalog().resorts_by_slug
    overrides = elevations_override or {}

    resorts: list[USResort] = []
    seen_slugs: set[str] = set()
    for entry in raw_entries:
        slug = str(entry.get("id") or entry.get("slug") or "").strip()
        if not slug or slug in seen_slugs:
            continue

        state = str(entry.get("region") or entry.get("state") or "").upper().strip()
        if state not in US_STATE_CODES:
            continue

        lat = float(entry["lat"])
        lon = float(entry["lon"])
        if conus_only and not _is_in_conus(lat, lon):
            continue

        region = region_for_state(state)
        pilot = pilot_by_slug.get(slug)
        if pilot is not None:
            name = pilot.name
            base_ft = float(pilot.base_ft)
            summit_ft = float(pilot.summit_ft)
            mid_ft = float(pilot.mid_ft)
            is_pilot = True
        else:
            name = str(entry.get("name") or "").strip() or _title_from_slug(slug)
            if slug in overrides:
                base_ft, summit_ft = float(overrides[slug][0]), float(overrides[slug][1])
            elif "base_ft" in entry and "summit_ft" in entry:
                base_ft = float(entry["base_ft"])
                summit_ft = float(entry["summit_ft"])
            else:
                base_ft, summit_ft = _REGIONAL_DEFAULT_ELEVATIONS_FT[region]
            mid_ft = float(entry["mid_ft"]) if "mid_ft" in entry else 0.5 * (base_ft + summit_ft)
            is_pilot = False

        seen_slugs.add(slug)
        resorts.append(
            USResort(
                slug=slug,
                name=name,
                state=state,
                region=region,
                lat=lat,
                lon=lon,
                base_ft=base_ft,
                mid_ft=mid_ft,
                summit_ft=summit_ft,
                is_pilot=is_pilot,
            )
        )

    resorts.sort(key=lambda r: (r.region, r.state, r.slug))
    return tuple(resorts)
