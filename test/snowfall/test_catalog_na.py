"""Tests for North America ski regions and 391-resort catalog."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from snowfall.catalog import load_pilot_catalog
from snowfall.catalog_na import load_na_catalog
from snowfall.regions import NA_REGIONS, PILOT_CALIBRATED_REGIONS


def test_na_catalog_loads_all_391_unique_resorts() -> None:
    resorts = load_na_catalog(allow_elevation_fetch=False)
    assert len(resorts) == 391
    slugs = [r.slug for r in resorts]
    assert len(set(slugs)) == 391


def test_every_resort_maps_to_valid_region_and_inside_bounds() -> None:
    resorts = load_na_catalog(allow_elevation_fetch=False)
    for r in resorts:
        assert r.region in NA_REGIONS, f"{r.slug} has unknown region {r.region!r}"
        (south, west), (north, east) = NA_REGIONS[r.region].bounds
        assert south <= r.lat <= north, f"{r.slug} lat {r.lat} outside [{south}, {north}]"
        assert west <= r.lon <= east, f"{r.slug} lon {r.lon} outside [{west}, {east}]"

    counts = Counter(r.region for r in resorts)
    assert set(counts.keys()) == set(NA_REGIONS.keys())


def test_pilot_resorts_and_calibration_preserved() -> None:
    pilot = load_pilot_catalog()
    na_by_slug = {r.slug: r for r in load_na_catalog(allow_elevation_fetch=False)}

    assert len(pilot.resorts) == 24
    for p in pilot.resorts:
        assert p.slug in na_by_slug
        assert na_by_slug[p.slug].region == p.region
        assert na_by_slug[p.slug].primary_station_id == p.primary_station_id

    for region_id, spec in NA_REGIONS.items():
        assert spec.calibrated == (region_id in PILOT_CALIBRATED_REGIONS)
    assert PILOT_CALIBRATED_REGIONS == frozenset({"wasatch", "green_mountains"})


def test_all_elevations_strictly_ordered() -> None:
    resorts = load_na_catalog(allow_elevation_fetch=False)
    for r in resorts:
        assert 0.0 <= r.base_ft < r.mid_ft < r.summit_ft, (
            f"{r.slug}: base={r.base_ft} mid={r.mid_ft} summit={r.summit_ft}"
        )




def test_resorts_outside_north_america_are_left_out(tmp_path: Path) -> None:
    def row(slug: str, country: str, region: str) -> dict[str, object]:
        stats = {"baseFt": 6000, "summitFt": 9000}
        return {"slug": slug, "name": slug, "country": country, "region": region, "lat": 47.0, "lon": 11.0, "stats": stats}

    registry = tmp_path / "registry.json"
    rows = [row("a", "US", "CO"), row("b", "AT", "Tyrol"), row("c", "CA", "BC"), row("d", "JP", "Hokkaido")]
    registry.write_text(json.dumps(rows), encoding="utf-8")
    assert [r.slug for r in load_na_catalog(registry, allow_elevation_fetch=False)] == ["a", "c"]
