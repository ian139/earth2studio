"""Pilot resort and ground-truth station catalog for Wasatch (UT) and Green Mountains (VT)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

PILOT_REGIONS = ("wasatch", "green_mountains")

WASATCH_RESORT_SLUGS = frozenset(
    {
        "alta-ski-area",
        "snowbird",
        "brighton-resort",
        "solitude-mountain-resort",
        "deer-valley-resort",
        "park-city-mountain-resort",
        "sundance",
        "snowbasin",
        "powder-mountain",
    }
)


@dataclass(frozen=True)
class PilotResort:
    """Ski resort in a pilot region with elevation profile and primary reference station."""

    slug: str
    name: str
    region: str
    lat: float
    lon: float
    base_ft: float
    summit_ft: float
    primary_station_id: str | None = None

    @property
    def mid_ft(self) -> float:
        return 0.5 * (self.base_ft + self.summit_ft)


@dataclass(frozen=True)
class PilotStation:
    """Ground-truth weather/snow station linked to a pilot region."""

    station_id: str
    network: str  # "SNOTEL" | "SCAN" | "GHCN"
    name: str
    region: str
    lat: float
    lon: float
    elevation_ft: float
    linked_resorts: tuple[str, ...] = ()
    role: str = "primary"  # "primary" | "supplemental"


@dataclass(frozen=True)
class PilotCatalog:
    """Container for pilot resorts and ground-truth stations."""

    resorts: tuple[PilotResort, ...]
    stations: tuple[PilotStation, ...]

    @property
    def resorts_by_slug(self) -> dict[str, PilotResort]:
        return {r.slug: r for r in self.resorts}

    @property
    def stations_by_id(self) -> dict[str, PilotStation]:
        return {s.station_id: s for s in self.stations}

    def stations_for_region(self, region: str) -> list[PilotStation]:
        return [s for s in self.stations if s.region == region]

    def resorts_for_region(self, region: str) -> list[PilotResort]:
        return [r for r in self.resorts if r.region == region]

    def stations_by_network(
        self, region: str | None = None
    ) -> dict[str, list[PilotStation]]:
        grouped: dict[str, list[PilotStation]] = {}
        for s in self.stations:
            if region is not None and s.region != region:
                continue
            grouped.setdefault(s.network, []).append(s)
        return grouped

    def resorts_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "resort_slug": r.slug,
                    "name": r.name,
                    "region": r.region,
                    "lat": r.lat,
                    "lon": r.lon,
                    "base_ft": r.base_ft,
                    "mid_ft": r.mid_ft,
                    "summit_ft": r.summit_ft,
                    "primary_station_id": r.primary_station_id,
                }
                for r in self.resorts
            ]
        )

    def stations_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "station_id": s.station_id,
                    "network": s.network,
                    "name": s.name,
                    "region": s.region,
                    "lat": s.lat,
                    "lon": s.lon,
                    "elevation_ft": s.elevation_ft,
                    "linked_resorts": list(s.linked_resorts),
                    "role": s.role,
                }
                for s in self.stations
            ]
        )


# Verified metadata from ski-tracker/scraper/registry.json, snow-stations.json,
# USDA AWDB REST API, and NOAA GHCN-Daily inventory.
_BUILTIN_RESORTS: tuple[PilotResort, ...] = (
    # Wasatch (Utah)
    PilotResort("alta-ski-area", "Alta Ski Area", "wasatch", 40.57362, -111.63583, 8538, 10553, "766:UT:SNTL"),
    PilotResort("snowbird", "Snowbird", "wasatch", 40.57177, -111.64120, 7759, 10957, "766:UT:SNTL"),
    PilotResort("brighton-resort", "Brighton Resort", "wasatch", 40.59464, -111.58215, 8747, 10449, "366:UT:SNTL"),
    PilotResort("solitude-mountain-resort", "Solitude Mountain Resort", "wasatch", 40.61489, -111.60104, 8002, 10010, "366:UT:SNTL"),
    PilotResort("deer-valley-resort", "Deer Valley Resort", "wasatch", 40.62776, -111.48288, 6443, 9553, "814:UT:SNTL"),
    PilotResort("park-city-mountain-resort", "Park City", "wasatch", 40.65673, -111.53773, 6894, 9977, "814:UT:SNTL"),
    PilotResort("sundance", "Sundance", "wasatch", 40.38105, -111.58945, 6097, 8247, "820:UT:SNTL"),
    PilotResort("snowbasin", "Snowbasin", "wasatch", 41.20095, -111.86287, 6360, 9302, "332:UT:SNTL"),
    PilotResort("powder-mountain", "Powder Mountain", "wasatch", 41.37584, -111.76210, 6636, 9005, "332:UT:SNTL"),
    # Green Mountains (Vermont)
    PilotResort("jay-peak", "Jay Peak", "green_mountains", 44.92813, -72.51554, 1838, 3824, "GHCN:USC00432773"),
    PilotResort("stowe-mountain-resort", "Stowe Mountain", "green_mountains", 44.53037, -72.78820, 1311, 3647, "GHCN:USC00435416"),
    PilotResort("smugglers-notch-resort", "Smugglers' Notch Resort", "green_mountains", 44.57265, -72.77038, 1117, 3649, "GHCN:USC00435416"),
    PilotResort("bolton-valley", "Bolton Valley", "green_mountains", 44.41838, -72.84910, 1560, 3116, "GHCN:USC00435490"),
    PilotResort("mad-river-glen", "Mad River Glen", "green_mountains", 44.19862, -72.92274, 1646, 3629, "GHCN:USC00437612"),
    PilotResort("sugarbush", "Sugarbush", "green_mountains", 44.14810, -72.90795, 1511, 4063, "GHCN:USC00437612"),
    PilotResort("killington-resort", "Killington Resort", "green_mountains", 43.61259, -72.79484, 1163, 4139, "GHCN:US1VTRT0028"),
    PilotResort("pico-mountain-at-killington", "Pico Mountain", "green_mountains", 43.65529, -72.84068, 2001, 3933, "GHCN:US1VTRT0028"),
    PilotResort("okemo-mountain-resort", "Okemo Mountain Resort", "green_mountains", 43.40563, -72.72483, 1157, 3321, "GHCN:US1VTBN0003"),
    PilotResort("stratton-mountain", "Stratton Mountain", "green_mountains", 43.10680, -72.90910, 1990, 3883, "2042:VT:SCAN"),
    PilotResort("mount-snow", "Mount Snow", "green_mountains", 42.96280, -72.91062, 1938, 3586, "2042:VT:SCAN"),
    PilotResort("bromley-mountain", "Bromley Mountain", "green_mountains", 43.21999, -72.93791, 1980, 3270, "GHCN:US1VTBN0003"),
    PilotResort("magic-mountain", "Magic Mountain", "green_mountains", 43.19845, -72.76644, 1377, 2851, "GHCN:US1VTBN0003"),
    PilotResort("burke-mountain", "Burke Mountain", "green_mountains", 44.58204, -71.90591, 1216, 3206, "GHCN:USC00434748"),
    PilotResort("suicide-six", "Saskadena Six", "green_mountains", 43.66296, -72.54774, 732, 1350, None),
)

_BUILTIN_STATIONS: tuple[PilotStation, ...] = (
    # Wasatch SNOTEL (USDA AWDB)
    PilotStation("766:UT:SNTL", "SNOTEL", "Snowbird", "wasatch", 40.55947, -111.65848, 9170.0, ("alta-ski-area", "snowbird"), "primary"),
    PilotStation("366:UT:SNTL", "SNOTEL", "Brighton", "wasatch", 40.59883, -111.58183, 8790.0, ("brighton-resort", "solitude-mountain-resort"), "primary"),
    PilotStation("814:UT:SNTL", "SNOTEL", "Thaynes Canyon", "wasatch", 40.61667, -111.53333, 9260.0, ("deer-valley-resort", "park-city-mountain-resort"), "primary"),
    PilotStation("820:UT:SNTL", "SNOTEL", "Timpanogos Divide", "wasatch", 40.42763, -111.61775, 8180.0, ("sundance",), "primary"),
    PilotStation("332:UT:SNTL", "SNOTEL", "Ben Lomond Peak", "wasatch", 41.37758, -111.94378, 7690.0, ("snowbasin", "powder-mountain"), "primary"),
    # Green Mountains high-elevation + supplemental stations
    PilotStation("GHCN:USC00435416", "GHCN", "Mt Mansfield", "green_mountains", 44.52500, -72.81500, 3950.0, ("stowe-mountain-resort", "smugglers-notch-resort"), "primary"),
    PilotStation("2041:VT:SCAN", "SCAN", "Mount Mansfield", "green_mountains", 44.53512, -72.83462, 2310.0, ("stowe-mountain-resort", "smugglers-notch-resort", "bolton-valley"), "supplemental"),
    PilotStation("2042:VT:SCAN", "SCAN", "Lye Brook", "green_mountains", 43.05723, -73.03892, 2440.0, ("stratton-mountain", "mount-snow", "bromley-mountain"), "supplemental"),
    PilotStation("GHCN:USC00437612", "GHCN", "S Lincoln", "green_mountains", 44.07310, -72.97110, 1341.0, ("mad-river-glen", "sugarbush"), "primary"),
    PilotStation("GHCN:US1VTBN0003", "GHCN", "Landgrove 1.1 NNE", "green_mountains", 43.27750, -72.82360, 1809.0, ("bromley-mountain", "magic-mountain", "okemo-mountain-resort", "stratton-mountain"), "primary"),
    PilotStation("GHCN:US1VTRT0028", "GHCN", "Shrewsbury 0.8 W", "green_mountains", 43.51610, -72.89390, 1463.0, ("killington-resort", "pico-mountain-at-killington"), "primary"),
    PilotStation("GHCN:USC00435490", "GHCN", "Nashville 1 E", "green_mountains", 44.47780, -72.92780, 755.0, ("bolton-valley",), "primary"),
    PilotStation("GHCN:USC00432773", "GHCN", "Enosburg Falls 2", "green_mountains", 44.90610, -72.80580, 425.0, ("jay-peak",), "primary"),
    PilotStation("GHCN:USC00434748", "GHCN", "Lunenburg 2 NNW", "green_mountains", 44.49060, -71.69560, 1472.0, ("burke-mountain",), "primary"),
)


def load_pilot_catalog(ski_tracker_dir: Path | None = None) -> PilotCatalog:
    """Return the Wasatch + Green Mountains pilot catalog.

    Uses verified built-in metadata by default so tests run without an external
    `ski-tracker` checkout. When `ski_tracker_dir` is supplied and contains
    `scraper/registry.json`, resort coordinates and elevations are refreshed
    read-only from that file.
    """
    resorts = list(_BUILTIN_RESORTS)
    if ski_tracker_dir is not None:
        registry_path = Path(ski_tracker_dir) / "scraper" / "registry.json"
        if registry_path.exists():
            raw = json.loads(registry_path.read_text(encoding="utf-8"))
            by_slug = {entry["slug"]: entry for entry in raw}
            updated: list[PilotResort] = []
            for r in resorts:
                entry = by_slug.get(r.slug)
                if entry is None:
                    updated.append(r)
                    continue
                stats = entry.get("stats") or {}
                updated.append(
                    PilotResort(
                        slug=r.slug,
                        name=str(entry.get("name", r.name)).strip(),
                        region=r.region,
                        lat=float(entry.get("lat", r.lat)),
                        lon=float(entry.get("lon", r.lon)),
                        base_ft=float(stats.get("baseFt", r.base_ft)),
                        summit_ft=float(stats.get("summitFt", r.summit_ft)),
                        primary_station_id=r.primary_station_id,
                    )
                )
            resorts = updated
    return PilotCatalog(resorts=tuple(resorts), stations=_BUILTIN_STATIONS)


def station_ids_by_network(
    catalog: PilotCatalog, region: str | None = None
) -> dict[str, list[str]]:
    """Return `{network: [station_id, ...]}` for the pilot catalog."""
    return {
        net: [s.station_id for s in stations]
        for net, stations in catalog.stations_by_network(region=region).items()
    }


def station_to_resort_map(catalog: PilotCatalog) -> dict[str, tuple[str, ...]]:
    """Map each station_id to the tuple of pilot resort slugs it represents."""
    return {s.station_id: s.linked_resorts for s in catalog.stations}


def filter_stations(
    stations: Iterable[PilotStation],
    *,
    region: str | None = None,
    networks: Iterable[str] | None = None,
) -> list[PilotStation]:
    """Filter stations by optional region and network set."""
    net_set = set(networks) if networks is not None else None
    return [
        s
        for s in stations
        if (region is None or s.region == region)
        and (net_set is None or s.network in net_set)
    ]
