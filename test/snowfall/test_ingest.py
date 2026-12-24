"""Unit tests for AWDB, GHCN-Daily, and ski-tracker baseline parsers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from snowfall.catalog import load_pilot_catalog
from snowfall.ingest.awdb import parse_awdb_response
from snowfall.ingest.baselines import (
    archive_ski_tracker_forecast,
    parse_ski_tracker_forecast,
)
from snowfall.ingest.ghcn import parse_ghcn_csv_lines
from snowfall.store import GroundTruthStore


def test_parse_awdb_response_converts_units_and_flags_bad_qc() -> None:
    cat = load_pilot_catalog()
    stations = cat.stations_by_id
    payload = [
        {
            "stationTriplet": "766:UT:SNTL",
            "data": [
                {
                    "stationElement": {"elementCode": "WTEQ", "storedUnitCode": "in"},
                    "values": [
                        {"date": "2025-01-10", "value": 20.0},
                        {"date": "2025-01-11", "value": -2.0},
                    ],
                },
                {
                    "stationElement": {"elementCode": "SNWD", "storedUnitCode": "in"},
                    "values": [
                        {"date": "2025-01-10", "value": 60.0},
                        {"date": "2025-01-11", "value": 62.0},
                    ],
                },
                {
                    "stationElement": {"elementCode": "TOBS", "storedUnitCode": "degF"},
                    "values": [
                        {"date": "2025-01-10", "value": 14.0},
                        {"date": "2025-01-11", "value": 10.0},
                    ],
                },
                {
                    "stationElement": {"elementCode": "PRCP", "storedUnitCode": "bogus_unit"},
                    "values": [{"date": "2025-01-10", "value": 1.0}],
                },
            ],
        },
        {
            "stationTriplet": "2041:VT:SCAN",
            "data": [
                {
                    "stationElement": {"elementCode": "RHUM", "storedUnitCode": "pct"},
                    "values": [{"date": "2025-01-10", "value": 88.0}],
                },
                {
                    "stationElement": {"elementCode": "SNWD", "storedUnitCode": "in"},
                    "values": [{"date": "2025-01-10", "value": 30.0}],
                },
            ],
        },
    ]

    df = parse_awdb_response(payload, stations, freq="daily")
    assert len(df) == 3

    ut_ok = df[(df["station_id"] == "766:UT:SNTL") & (df["obs_time_utc"] == "2025-01-10T00:00:00Z")].iloc[0]
    assert ut_ok["swe_mm"] == pytest.approx(20.0 * 25.4)
    assert ut_ok["snow_depth_mm"] == pytest.approx(60.0 * 25.4)
    assert ut_ok["temp_obs_c"] == pytest.approx(-10.0)
    assert np.isnan(ut_ok["precip_mm"])  # bogus_unit skipped
    assert bool(ut_ok["qc_passed"]) is True

    ut_bad = df[(df["station_id"] == "766:UT:SNTL") & (df["obs_time_utc"] == "2025-01-11T00:00:00Z")].iloc[0]
    assert bool(ut_bad["qc_passed"]) is False  # negative SWE fails physical QC

    vt_scan = df[df["station_id"] == "2041:VT:SCAN"].iloc[0]
    assert vt_scan["region"] == "green_mountains"
    assert vt_scan["rh_pct"] == pytest.approx(88.0)
    assert vt_scan["snow_depth_mm"] == pytest.approx(30.0 * 25.4)


def test_parse_ghcn_csv_lines_drops_q_flagged_values_and_scales_units() -> None:
    cat = load_pilot_catalog()
    mansfield = cat.stations_by_id["GHCN:USC00435416"]
    lines = [
        # Jan 10: valid PRCP (152 tenths mm = 15.2 mm), SNOW (254 mm), SNWD (1100 mm), TMIN (-120 -> -12 C), TMAX (-40 -> -4 C)
        "USC00435416,20250110,PRCP,152,,,7,0700",
        "USC00435416,20250110,SNOW,254,,,7,0700",
        "USC00435416,20250110,SNWD,1100,,,7,0700",
        "USC00435416,20250110,TMIN,-120,,,7,0700",
        "USC00435416,20250110,TMAX,-40,,,7,0700",
        # Jan 11: SNOW has Q_FLAG='X' -> must be dropped, PRCP valid
        "USC00435416,20250111,SNOW,999,,X,7,0700",
        "USC00435416,20250111,PRCP,50,,,7,0700",
        # Outside date filter -> excluded
        "USC00435416,20240101,SNOW,100,,,7,0700",
    ]
    df = parse_ghcn_csv_lines(lines, mansfield, begin_date="2025-01-01", end_date="2025-01-31")
    assert len(df) == 2

    d10 = df.iloc[0]
    assert d10["precip_mm"] == pytest.approx(15.2)
    assert d10["snowfall_mm"] == pytest.approx(254.0)
    assert d10["new_snow_cm"] == pytest.approx(25.4)
    assert d10["measurement_type"] == "new_snow"
    assert d10["precip_measured_mm"] == pytest.approx(15.2)
    assert d10["obs_end_utc"].hour == 12
    assert (d10["obs_end_utc"] - d10["obs_start_utc"]).total_seconds() == 86400
    assert d10["snow_depth_mm"] == pytest.approx(1100.0)
    assert d10["temp_min_c"] == pytest.approx(-12.0)
    assert d10["temp_max_c"] == pytest.approx(-4.0)
    assert d10["temp_avg_c"] == pytest.approx(-8.0)

    d11 = df.iloc[1]
    assert d11["precip_mm"] == pytest.approx(5.0)
    assert np.isnan(d11["snowfall_mm"])  # Q_FLAG='X' dropped


def test_parse_and_archive_ski_tracker_forecast(tmp_path: Path) -> None:
    cat = load_pilot_catalog()
    payload = {
        "generatedAt": "2026-12-23T12:00:00Z",
        "resorts": {
            "alta-ski-area": {"snow24hIn": 10.0, "snow72hIn": 24.0, "snow7dIn": 36.0, "source": "nws"},
            "stowe-mountain-resort": {"snow24hIn": 4.0, "snow72hIn": 8.0, "snow7dIn": 12.0, "source": "nbm"},
            "non-pilot-resort": {"snow24hIn": 5.0, "snow72hIn": 5.0, "snow7dIn": 5.0, "source": "nws"},
        },
    }
    df = parse_ski_tracker_forecast(payload, cat)
    assert len(df) == 6  # 2 pilot resorts x 3 windows; non-pilot excluded
    assert set(df["resort_slug"]) == {"alta-ski-area", "stowe-mountain-resort"}
    assert set(df["window_hours"]) == {24, 72, 168}

    alta_24 = df[(df["resort_slug"] == "alta-ski-area") & (df["window_hours"] == 24)].iloc[0]
    assert alta_24["snowfall_mm"] == pytest.approx(254.0)
    assert int(alta_24["member_id"]) == -1

    fc_path = tmp_path / "forecast.json"
    fc_path.write_text(json.dumps(payload), encoding="utf-8")
    store = GroundTruthStore(tmp_path / "store")
    n = archive_ski_tracker_forecast(fc_path, store, cat)
    assert n == 6
    # Re-archiving the same snapshot is idempotent
    assert archive_ski_tracker_forecast(fc_path, store, cat) == 6
