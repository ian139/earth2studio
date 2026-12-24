"""Load North America ski-resort station mappings and daily observed snowfall."""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

from snowfall.catalog import PilotCatalog, PilotResort
from snowfall.catalog_na import load_na_catalog
from snowfall.regions import NA_REGIONS

logger = logging.getLogger(__name__)

MAX_DAILY_SNOW_IN = 48.0


def _clean_nonneg_float(value: Any, *, cap: float = MAX_DAILY_SNOW_IN) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return min(max(0.0, out), cap)


def _normalize_station(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    station_id = raw.get("id")
    network = raw.get("network")
    if not station_id or not network:
        return None
    elev_raw = raw.get("elevationFt")
    dist_raw = raw.get("distanceMi")
    elev = (
        float(elev_raw)
        if isinstance(elev_raw, (int, float))
        and not isinstance(elev_raw, bool)
        and math.isfinite(elev_raw)
        else None
    )
    dist = (
        float(dist_raw)
        if isinstance(dist_raw, (int, float))
        and not isinstance(dist_raw, bool)
        and math.isfinite(dist_raw)
        else None
    )
    return {
        "id": str(station_id),
        "network": str(network),
        "name": str(raw.get("name") or ""),
        "elevationFt": elev,
        "distanceMi": dist,
    }


def _extract_daily_snow_in(payload: Mapping[str, Any]) -> dict[str, float]:
    """Build ``YYYY-MM-DD -> snow_24h_in`` from reported snowfall and depth deltas.

    Uses ``reportedSnowfall`` entries when present and falls back to positive
    consecutive-day ``stationDays`` snow-depth deltas ``max(0, depth[t] - depth[t-1])``,
    capped at ``MAX_DAILY_SNOW_IN`` for physical QC.
    """
    daily: dict[str, float] = {}

    station_days = payload.get("stationDays")
    if isinstance(station_days, list):
        parsed_days: list[tuple[str, float]] = []
        for entry in station_days:
            if not isinstance(entry, Mapping):
                continue
            date_str = entry.get("date")
            depth_raw = entry.get("depthIn")
            if (
                not isinstance(date_str, str)
                or not date_str
                or depth_raw is None
                or isinstance(depth_raw, bool)
            ):
                continue
            try:
                depth = float(depth_raw)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(depth):
                continue
            parsed_days.append((date_str, depth))
        parsed_days.sort(key=lambda item: item[0])
        for (prev_date, prev_depth), (curr_date, curr_depth) in zip(
            parsed_days, parsed_days[1:]
        ):
            # A delta across missing days is not one day's snowfall.
            if date.fromisoformat(curr_date) - date.fromisoformat(prev_date) != timedelta(days=1):
                continue
            delta = max(0.0, curr_depth - prev_depth)
            daily[curr_date] = round(min(delta, MAX_DAILY_SNOW_IN), 3)

    reported = payload.get("reportedSnowfall")
    if isinstance(reported, list):
        for entry in reported:
            if not isinstance(entry, Mapping):
                continue
            date_str = entry.get("date")
            if not isinstance(date_str, str) or not date_str:
                continue
            inches = _clean_nonneg_float(entry.get("inches"), cap=MAX_DAILY_SNOW_IN)
            if inches is not None:
                daily[date_str] = round(inches, 3)

    return daily


@dataclass(frozen=True)
class ResortStationRecord:
    """Station mapping and daily observed snowfall for a single resort."""

    slug: str
    region: str | None
    station: dict[str, Any] | None
    daily_snow_in: dict[str, float]


@dataclass(frozen=True)
class NAStationInventory:
    """Aggregated North America station mappings, observations, and region counts."""

    records: dict[str, ResortStationRecord]
    total_resorts: int
    station_backed_resorts: int
    networks: dict[str, int]
    regions: dict[str, dict[str, Any]]

    def observed_snow_in(self, slug: str, valid_date: str) -> float | None:
        """Return observed 24h snowfall in inches for ``(slug, valid_date)``."""
        rec = self.records.get(slug)
        if rec is None:
            return None
        return rec.daily_snow_in.get(valid_date)


def _catalog_to_region_map(
    catalog: PilotCatalog | Sequence[PilotResort] | None,
) -> dict[str, str]:
    if catalog is None:
        resorts = load_na_catalog(allow_elevation_fetch=False)
    elif isinstance(catalog, PilotCatalog):
        resorts = catalog.resorts
    else:
        resorts = catalog
    return {r.slug: r.region for r in resorts}


def load_na_station_inventory(
    history_dir: Path | str,
    catalog: PilotCatalog | Sequence[PilotResort] | None = None,
) -> NAStationInventory:
    """Load station mappings and daily observed 24h snowfall from ``history_dir``.

    Reads ``<history_dir>/<slug>.json`` files produced by ``ski-tracker`` and
    aggregates per-region resort counts, station-backed counts, and network
    histograms across all 15 ``NA_REGIONS``.
    """
    hist_path = Path(history_dir)
    region_by_slug = _catalog_to_region_map(catalog)

    region_resort_counts: Counter[str] = Counter()
    for region_id in region_by_slug.values():
        if region_id in NA_REGIONS:
            region_resort_counts[region_id] += 1

    region_station_counts: Counter[str] = Counter()
    region_networks: dict[str, Counter[str]] = {r: Counter() for r in NA_REGIONS}
    total_networks: Counter[str] = Counter()
    records: dict[str, ResortStationRecord] = {}
    station_backed = 0

    if hist_path.is_dir():
        for json_path in sorted(hist_path.glob("*.json")):
            slug = json_path.stem
            try:
                raw = json.loads(json_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Skipping unreadable history file %s: %s", json_path, exc)
                continue
            if not isinstance(raw, Mapping):
                continue

            station = _normalize_station(raw.get("station"))
            daily_snow = _extract_daily_snow_in(raw)
            region_id = region_by_slug.get(slug)

            records[slug] = ResortStationRecord(
                slug=slug,
                region=region_id,
                station=station,
                daily_snow_in=daily_snow,
            )

            if station is not None:
                station_backed += 1
                net = station["network"]
                total_networks[net] += 1
                if region_id in NA_REGIONS:
                    region_station_counts[region_id] += 1
                    region_networks[region_id][net] += 1

    total_resorts = len(region_by_slug) if region_by_slug else len(records)
    regions_summary: dict[str, dict[str, Any]] = {}
    for region_id in NA_REGIONS:
        regions_summary[region_id] = {
            "resort_count": int(region_resort_counts.get(region_id, 0)),
            "station_count": int(region_station_counts.get(region_id, 0)),
            "networks": dict(
                sorted(region_networks[region_id].items(), key=lambda kv: (-kv[1], kv[0]))
            ),
        }

    return NAStationInventory(
        records=records,
        total_resorts=total_resorts,
        station_backed_resorts=station_backed,
        networks=dict(sorted(total_networks.items(), key=lambda kv: (-kv[1], kv[0]))),
        regions=regions_summary,
    )
