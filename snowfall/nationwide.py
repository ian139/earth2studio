"""North America ski resort catalog built from ski-tracker metadata."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from snowfall.catalog import load_pilot_catalog
from snowfall.catalog_na import SKI_TRACKER_DIR, load_na_catalog
from snowfall.conus.regions import CONUS_GRIDS
from snowfall.regions import assign_na_region

logger = logging.getLogger(__name__)

DEFAULT_RESORTS_JSON = SKI_TRACKER_DIR / "worker" / "resorts.json"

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
        "canadian_rockies",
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
}

CA_PROVINCE_CODES = frozenset({"AB", "BC", "ON", "QC"})

NA_REGION_CODES = frozenset(STATE_TO_REGION.keys()) | CA_PROVINCE_CODES

_REGIONAL_DEFAULT_ELEVATIONS_FT: dict[str, tuple[float, float]] = {
    "pnw": (4000.0, 6500.0),
    "sierra": (6200.0, 8800.0),
    "wasatch_tetons": (6500.0, 9600.0),
    "colorado_rockies": (8400.0, 11800.0),
    "northern_rockies": (4500.0, 7600.0),
    "northeast": (1200.0, 3200.0),
    "midwest": (900.0, 1500.0),
    "southeast": (3200.0, 4800.0),
    "canadian_rockies": (4000.0, 7500.0),
    "other": (2000.0, 4000.0),
}

_PILOT_REGION_MAP: dict[str, tuple[str, str]] = {
    "wasatch": ("UT", "wasatch_tetons"),
    "green_mountains": ("VT", "northeast"),
}

_TITLE_LOWER_WORDS = frozenset({"at", "of", "the", "and", "in", "on", "to"})


@dataclass(frozen=True)
class NAResort:
    """North America ski resort with state/province, corridor region, and score region."""

    slug: str
    name: str
    state: str
    region: str
    score_region: str
    lat: float
    lon: float
    base_ft: float
    mid_ft: float
    summit_ft: float
    is_pilot: bool = False


def region_for_state(state: str) -> str:
    """Map a 2-letter US state code to its map-corridor region identifier."""
    return STATE_TO_REGION.get(state.upper().strip(), "other")


def _in_bounds(lat: float, lon: float, grid_id: str) -> bool:
    (lat_min, lon_min), (lat_max, lon_max) = CONUS_GRIDS[grid_id].bounds
    return lat_min <= lat <= lat_max and lon_min <= lon <= lon_max


def _corridor_for_province(lat: float, lon: float) -> str:
    """Pick the map corridor for a Canadian resort.

    Canadian resorts use the canadian_rockies corridor when inside it, the
    northeast corridor when inside it, and otherwise fall back to the CONUS
    overview grid (represented by the "other" corridor bucket).
    """
    if _in_bounds(lat, lon, "canadian_rockies"):
        return "canadian_rockies"
    if _in_bounds(lat, lon, "northeast"):
        return "northeast"
    return "other"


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


def _pilot_to_na_resorts() -> tuple[NAResort, ...]:
    catalog = load_pilot_catalog()
    out: list[NAResort] = []
    for r in catalog.resorts:
        state, region = _PILOT_REGION_MAP.get(r.region, ("", "other"))
        out.append(
            NAResort(
                slug=r.slug,
                name=r.name,
                state=state,
                region=region,
                score_region=r.region,
                lat=float(r.lat),
                lon=float(r.lon),
                base_ft=float(r.base_ft),
                mid_ft=float(r.mid_ft),
                summit_ft=float(r.summit_ft),
                is_pilot=True,
            )
        )
    return tuple(out)


def load_na_resorts(
    resorts_json_path: Path | str | None = None,
    *,
    store_dir: Path | str | None = None,
    allow_elevation_fetch: bool = True,
    elevations_override: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[NAResort, ...]:
    """Load all US and Canadian ski resorts from ski-tracker resort metadata.

    Elevations and score regions come from ``snowfall.catalog_na`` (which
    backfills the 7 resorts without scraped elevation stats). Falls back to the
    24 built-in pilot resorts when ``resorts_json_path`` does not exist.
    """
    path = DEFAULT_RESORTS_JSON if resorts_json_path is None else Path(resorts_json_path)
    if not path.exists():
        return _pilot_to_na_resorts()

    raw_entries = json.loads(path.read_text(encoding="utf-8"))
    na_by_slug = {
        r.slug: r
        for r in load_na_catalog(
            store_dir=Path(store_dir) if store_dir is not None else None,
            allow_elevation_fetch=allow_elevation_fetch,
        )
    }
    pilot_by_slug = load_pilot_catalog().resorts_by_slug
    pilot_regions = {slug: r.region for slug, r in pilot_by_slug.items()}
    overrides = elevations_override or {}

    resorts: list[NAResort] = []
    seen_slugs: set[str] = set()
    for entry in raw_entries:
        slug = str(entry.get("id") or entry.get("slug") or "").strip()
        if not slug or slug in seen_slugs:
            continue

        state = str(entry.get("region") or entry.get("state") or "").upper().strip()
        if state not in NA_REGION_CODES:
            logger.warning("Skipping %s: %r is outside the forecast area", slug, state)
            continue

        lat = float(entry["lat"])
        lon = float(entry["lon"])
        na_rec = na_by_slug.get(slug)
        pilot = pilot_by_slug.get(slug)

        if na_rec is not None:
            score_region = na_rec.region
            name = na_rec.name
            base_ft = float(na_rec.base_ft)
            mid_ft = float(na_rec.mid_ft)
            summit_ft = float(na_rec.summit_ft)
        else:
            score_region = assign_na_region(
                slug, state, lat, lon, pilot_regions=pilot_regions
            )
            if pilot is not None:
                name = pilot.name
                base_ft = float(pilot.base_ft)
                summit_ft = float(pilot.summit_ft)
                mid_ft = float(pilot.mid_ft)
            else:
                name = str(entry.get("name") or "").strip() or _title_from_slug(slug)
                if slug in overrides:
                    base_ft, summit_ft = (
                        float(overrides[slug][0]),
                        float(overrides[slug][1]),
                    )
                elif "base_ft" in entry and "summit_ft" in entry:
                    base_ft = float(entry["base_ft"])
                    summit_ft = float(entry["summit_ft"])
                else:
                    base_ft, summit_ft = _REGIONAL_DEFAULT_ELEVATIONS_FT.get(
                        region_for_state(state), (2000.0, 4000.0)
                    )
                mid_ft = (
                    float(entry["mid_ft"])
                    if "mid_ft" in entry
                    else 0.5 * (base_ft + summit_ft)
                )

        if state in STATE_TO_REGION:
            region = region_for_state(state)
        else:
            region = _corridor_for_province(lat, lon)

        seen_slugs.add(slug)
        resorts.append(
            NAResort(
                slug=slug,
                name=name,
                state=state,
                region=region,
                score_region=score_region,
                lat=lat,
                lon=lon,
                base_ft=base_ft,
                mid_ft=mid_ft,
                summit_ft=summit_ft,
                is_pilot=pilot is not None,
            )
        )

    resorts.sort(key=lambda r: (r.region, r.score_region, r.state, r.slug))
    return tuple(resorts)
