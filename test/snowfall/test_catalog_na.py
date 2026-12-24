"""Tests for North America ski regions and 391-resort catalog."""

from __future__ import annotations

import base64
from collections import Counter

import numpy as np

from snowfall.catalog import load_pilot_catalog
from snowfall.catalog_na import load_na_catalog
from snowfall.regions import NA_REGIONS, PILOT_CALIBRATED_REGIONS, load_na_region_dem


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


def test_load_na_region_dem_offline_valid_b64_int16() -> None:
    for region_id in ("wasatch", "green_mountains", "colorado_rockies", "quebec"):
        payload = load_na_region_dem(region_id, allow_fetch=False, width=64, height=48)
        assert payload["region"] == region_id
        assert payload["source"] == "synthetic"
        assert payload["width"] == 64
        assert payload["height"] == 48
        assert payload["bounds"] == [list(c) for c in NA_REGIONS[region_id].bounds]
        assert payload["dtype"] == "int16"
        assert payload["endian"] == "little"

        raw = base64.b64decode(payload["elev_ft_b64"])
        arr = np.frombuffer(raw, dtype="<i2")
        assert arr.size == 64 * 48
        assert np.all(arr >= 0)
        assert int(arr.max()) > int(arr.min())
