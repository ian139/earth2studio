"""Unit tests for snowfall.catalog and snowfall.store."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from snowfall.catalog import load_pilot_catalog, station_ids_by_network
from snowfall.store import (
    GroundTruthStore,
    compute_water_year,
    derive_daily_snow_events,
)


def test_pilot_catalog_covers_wasatch_and_green_mountains() -> None:
    cat = load_pilot_catalog()
    assert len(cat.resorts_for_region("wasatch")) == 9
    assert len(cat.resorts_for_region("green_mountains")) == 15

    by_net = station_ids_by_network(cat)
    assert {"766:UT:SNTL", "366:UT:SNTL", "814:UT:SNTL", "820:UT:SNTL", "332:UT:SNTL"} <= set(
        by_net["SNOTEL"]
    )
    assert {"2041:VT:SCAN", "2042:VT:SCAN"} <= set(by_net["SCAN"])
    assert "GHCN:USC00435416" in by_net["GHCN"]


def test_store_roundtrip_and_idempotent_upsert(tmp_path: Path) -> None:
    store = GroundTruthStore(tmp_path)
    cat = load_pilot_catalog()
    store.write_catalog(cat)
    assert store.stations_path.exists()
    assert store.resorts_path.exists()

    obs = pd.DataFrame(
        [
            {
                "station_id": "766:UT:SNTL",
                "network": "SNOTEL",
                "region": "wasatch",
                "obs_time_utc": "2025-01-15",
                "swe_mm": 500.0,
                "snow_depth_mm": 1800.0,
                "precip_mm": 25.4,
                "temp_obs_c": -8.0,
                "qc_passed": True,
                "source": "awdb_daily",
            },
            {
                "station_id": "766:UT:SNTL",
                "network": "SNOTEL",
                "region": "wasatch",
                "obs_time_utc": "2025-01-16",
                "swe_mm": -5.0,
                "snow_depth_mm": 1800.0,
                "precip_mm": 0.0,
                "temp_obs_c": -9.0,
                "qc_passed": False,
                "source": "awdb_daily",
            },
        ]
    )
    n1 = store.upsert_observations(obs, freq="daily")
    assert n1 == 2

    # Repeat upsert with updated value on Jan 15 should deduplicate, not grow rows.
    obs_update = obs.iloc[[0]].copy()
    obs_update["swe_mm"] = 510.0
    n2 = store.upsert_observations(obs_update, freq="daily")
    assert n2 == 2

    clean = store.read_observations(freq="daily", region="wasatch", qc_only=True)
    assert len(clean) == 1
    assert clean.loc[0, "swe_mm"] == pytest.approx(510.0)
    assert int(clean.loc[0, "water_year"]) == 2025

    all_rows = store.read_observations(freq="daily", region="wasatch", qc_only=False)
    assert len(all_rows) == 2


def test_derive_daily_snow_events_respects_day_gaps_and_slr_qc() -> None:
    obs = pd.DataFrame(
        [
            # Day 1 -> Day 2: consecutive, +20 mm SWE, +300 mm depth -> SLR = 15.0 (valid)
            {
                "station_id": "766:UT:SNTL",
                "network": "SNOTEL",
                "region": "wasatch",
                "obs_time_utc": "2025-02-01",
                "swe_mm": 400.0,
                "snow_depth_mm": 1500.0,
                "precip_mm": np.nan,
                "snowfall_mm": np.nan,
                "qc_passed": True,
                "source": "awdb_daily",
            },
            {
                "station_id": "766:UT:SNTL",
                "network": "SNOTEL",
                "region": "wasatch",
                "obs_time_utc": "2025-02-02",
                "swe_mm": 420.0,
                "snow_depth_mm": 1800.0,
                "precip_mm": np.nan,
                "snowfall_mm": np.nan,
                "qc_passed": True,
                "source": "awdb_daily",
            },
            # Gap of 2 days (Feb 3 missing) -> delta must be NaN, NOT +40/+600!
            {
                "station_id": "766:UT:SNTL",
                "network": "SNOTEL",
                "region": "wasatch",
                "obs_time_utc": "2025-02-04",
                "swe_mm": 460.0,
                "snow_depth_mm": 2400.0,
                "precip_mm": np.nan,
                "snowfall_mm": np.nan,
                "qc_passed": True,
                "source": "awdb_daily",
            },
            # Consecutive Feb 5 with absurd SLR (3mm precip, 300mm snow -> SLR=100 -> qc False)
            {
                "station_id": "766:UT:SNTL",
                "network": "SNOTEL",
                "region": "wasatch",
                "obs_time_utc": "2025-02-05",
                "swe_mm": 463.0,
                "snow_depth_mm": 2700.0,
                "precip_mm": 3.0,
                "snowfall_mm": 300.0,
                "qc_passed": True,
                "source": "awdb_daily",
            },
        ]
    )
    events = derive_daily_snow_events(obs, min_qpf_mm=2.54)
    assert len(events) == 4

    # Feb 2: valid 15:1 powder storm
    row_feb2 = events.iloc[1]
    assert row_feb2["qpf_mm"] == pytest.approx(20.0)
    assert row_feb2["qsf_mm"] == pytest.approx(300.0)
    assert row_feb2["slr"] == pytest.approx(15.0)
    assert bool(row_feb2["slr_qc_passed"]) is True

    # Feb 4: missing-day gap must produce NaN deltas
    row_feb4 = events.iloc[2]
    assert np.isnan(row_feb4["delta_swe_mm"])
    assert np.isnan(row_feb4["delta_depth_mm"])
    assert np.isnan(row_feb4["slr"])

    # Feb 5: SLR=100 exceeds physical bound 50 -> slr_qc_passed == False
    row_feb5 = events.iloc[3]
    assert row_feb5["slr"] == pytest.approx(100.0)
    assert bool(row_feb5["slr_qc_passed"]) is False


def test_water_year_boundary() -> None:
    wy = compute_water_year(pd.to_datetime(["2025-09-30", "2025-10-01", "2026-01-15"]))
    assert wy.tolist() == [2025, 2026, 2026]
