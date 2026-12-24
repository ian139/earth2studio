"""Unit tests for NA station inventory and regional verification scorecards."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pytest

from snowfall.catalog import PilotResort
from snowfall.ingest.na_stations import MAX_DAILY_SNOW_IN, load_na_station_inventory
from snowfall.regions import NA_REGIONS
from snowfall.verify.regional_scorecard import (
    archive_na_forecast_snapshot,
    compute_regional_scorecard,
    evaluate_promotion,
    main,
)


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _make_payload(
    slug: str,
    region: str,
    init_time_utc: str,
    p10: float,
    p50: float,
    p90: float,
    *,
    nbm_24h_in: float | None = None,
) -> dict:
    payload: dict = {
        "schema_version": "1.0",
        "resort_slug": slug,
        "name": slug,
        "region": region,
        "init_time_utc": init_time_utc,
        "elevations": {
            "mid": {
                "totals": {
                    "24h": {"p10_in": p10, "p50_in": p50, "p90_in": p90},
                }
            }
        },
    }
    if nbm_24h_in is not None:
        payload["nbm_24h_in"] = nbm_24h_in
    return payload


def test_station_inventory_counts_fallback_and_qc_cap(tmp_path: Path) -> None:
    hist = tmp_path / "history"
    _write_json(
        hist / "alta-ski-area.json",
        {
            "station": {
                "id": "766:UT:SNTL",
                "network": "SNOTEL",
                "name": "Snowbird",
                "elevationFt": 9170,
                "distanceMi": 1.2,
            },
            "stationDays": [
                {"date": "2026-12-01", "depthIn": 10.0},
                {"date": "2026-12-02", "depthIn": 18.0},  # +8 fallback
                {"date": "2026-12-03", "depthIn": 15.0},  # negative -> 0 fallback
                {"date": "2026-12-04", "depthIn": 90.0},  # +75 -> capped at 48
                {"date": "2026-12-05", "depthIn": 92.0},  # overridden by reported
            ],
            "reportedSnowfall": [
                {"date": "2026-12-05", "inches": 11.5},
                {"date": "2026-12-06", "inches": 60.0},  # capped at 48
            ],
        },
    )
    _write_json(
        hist / "whistler-blackcomb.json",
        {
            "station": {
                "id": "BCASWS:3A20P",
                "network": "BC ASWS",
                "name": "Callaghan Creek",
                "elevationFt": 3337,
                "distanceMi": 7.9,
            },
            "stationDays": [],
            "reportedSnowfall": [{"date": "2026-12-02", "inches": 4.0}],
        },
    )
    _write_json(
        hist / "suicide-six.json",
        {
            "station": None,
            "stationDays": [],
            "reportedSnowfall": [],
        },
    )

    catalog = [
        PilotResort("alta-ski-area", "Alta", "wasatch", 40.57, -111.63, 8538, 10553, "766:UT:SNTL"),
        PilotResort("whistler-blackcomb", "Whistler", "bc_coast", 50.11, -122.95, 2214, 7494, None),
        PilotResort("suicide-six", "Saskadena Six", "green_mountains", 43.66, -72.54, 732, 1350, None),
    ]

    inv = load_na_station_inventory(hist, catalog=catalog)
    assert inv.total_resorts == 3
    assert inv.station_backed_resorts == 2
    assert inv.networks == {"BC ASWS": 1, "SNOTEL": 1}
    assert set(inv.regions.keys()) == set(NA_REGIONS.keys())
    assert inv.regions["wasatch"] == {
        "resort_count": 1,
        "station_count": 1,
        "networks": {"SNOTEL": 1},
    }
    assert inv.regions["bc_coast"] == {
        "resort_count": 1,
        "station_count": 1,
        "networks": {"BC ASWS": 1},
    }
    assert inv.regions["green_mountains"] == {
        "resort_count": 1,
        "station_count": 0,
        "networks": {},
    }

    assert inv.observed_snow_in("alta-ski-area", "2026-12-02") == pytest.approx(8.0)
    assert inv.observed_snow_in("alta-ski-area", "2026-12-03") == pytest.approx(0.0)
    assert inv.observed_snow_in("alta-ski-area", "2026-12-04") == pytest.approx(MAX_DAILY_SNOW_IN)
    assert inv.observed_snow_in("alta-ski-area", "2026-12-05") == pytest.approx(11.5)
    assert inv.observed_snow_in("alta-ski-area", "2026-12-06") == pytest.approx(MAX_DAILY_SNOW_IN)
    assert inv.observed_snow_in("missing-resort", "2026-12-05") is None


def test_archive_na_forecast_snapshot_writes_baselines_and_valid_date(tmp_path: Path) -> None:
    payloads = tmp_path / "payloads"
    archive = tmp_path / "archive"
    _write_json(
        payloads / "resorts" / "alta-ski-area.json",
        _make_payload(
            "alta-ski-area",
            "wasatch",
            "2026-12-20T18:00:00Z",
            p10=4.0,
            p50=7.0,
            p90=11.0,
            nbm_24h_in=6.5,
        ),
    )
    _write_json(
        payloads / "resorts" / "whistler-blackcomb.json",
        _make_payload(
            "whistler-blackcomb",
            "bc_coast",
            "2026-12-20T18:00:00Z",
            p10=2.0,
            p50=5.0,
            p90=9.0,
        ),
    )
    fc_path = tmp_path / "forecast.json"
    _write_json(
        fc_path,
        {
            "generatedAt": "2026-12-20T18:00:00Z",
            "resorts": {
                "alta-ski-area": {"snow24hIn": 8.0, "source": "nws"},
                "whistler-blackcomb": {"snow24hIn": 4.2, "source": "hrdps"},
            },
        },
    )

    out = archive_na_forecast_snapshot(
        payloads,
        archive,
        ski_tracker_forecast_path=fc_path,
        snapshot_time_utc=datetime(2026, 12, 20, 18, 5, 0, tzinfo=timezone.utc),
    )
    assert out == archive / "20261220T180500Z.json"
    snap = json.loads(out.read_text(encoding="utf-8"))
    assert snap["resort_count"] == 2
    assert snap["resorts"]["alta-ski-area"] == {
        "init_time_utc": "2026-12-20T18:00:00+00:00",
        "valid_date": "2026-12-21",
        "region": "wasatch",
        "our_p10_24h_in": 4.0,
        "our_p50_24h_in": 7.0,
        "our_p90_24h_in": 11.0,
        "nws_24h_in": 8.0,
        "nbm_24h_in": 6.5,
    }
    assert snap["resorts"]["whistler-blackcomb"]["nws_24h_in"] == 4.2
    assert snap["resorts"]["whistler-blackcomb"]["nbm_24h_in"] is None


def test_evaluate_promotion_all_branches() -> None:
    promoted, status, reason = evaluate_promotion(10, 1.0, 0.0, 2.0, 0.0, 2.0, min_samples=30)
    assert (promoted, status) == (False, "collecting_samples")
    assert "30" in reason and "10" in reason

    promoted, status, _ = evaluate_promotion(30, 1.2, 0.1, 1.8, 0.2, 2.0, min_samples=30)
    assert (promoted, status) == (True, "promoted")

    promoted, status, reason = evaluate_promotion(30, 1.8, 0.1, 1.8, 0.1, 2.0, min_samples=30)
    assert (promoted, status) == (False, "below_baseline")
    assert "NBM MAE" in reason

    promoted, status, reason = evaluate_promotion(30, 1.9, 0.1, 2.5, 0.1, 1.8, min_samples=30)
    assert (promoted, status) == (False, "below_baseline")
    assert "NWS MAE" in reason

    promoted, status, reason = evaluate_promotion(30, 1.0, 0.8, 1.8, 0.2, 2.0, min_samples=30)
    assert (promoted, status) == (False, "below_baseline")
    assert "bias" in reason.lower()


def test_compute_regional_scorecard_metrics_and_pilot_oos(tmp_path: Path) -> None:
    hist = tmp_path / "history"
    archive = tmp_path / "archive"
    pilot_path = tmp_path / "pilot_scorecard.json"

    _write_json(
        hist / "alta-ski-area.json",
        {
            "station": {
                "id": "766:UT:SNTL",
                "network": "SNOTEL",
                "name": "Snowbird",
                "elevationFt": 9170,
                "distanceMi": 1.2,
            },
            "stationDays": [],
            "reportedSnowfall": [
                {"date": "2026-12-01", "inches": 8.0},
                {"date": "2026-12-02", "inches": 2.0},
            ],
        },
    )
    _write_json(
        archive / "20261130T120000Z.json",
        {
            "resorts": {
                "alta-ski-area": {
                    "valid_date": "2026-12-01",
                    "region": "wasatch",
                    "our_p10_24h_in": 5.0,
                    "our_p50_24h_in": 7.0,
                    "our_p90_24h_in": 9.0,
                    "nbm_24h_in": 6.0,
                    "nws_24h_in": 5.0,
                }
            }
        },
    )
    _write_json(
        archive / "20261201T120000Z.json",
        {
            "resorts": {
                "alta-ski-area": {
                    "valid_date": "2026-12-02",
                    "region": "wasatch",
                    "our_p10_24h_in": 1.0,
                    "our_p50_24h_in": 3.0,
                    "our_p90_24h_in": 5.0,
                    "nbm_24h_in": 5.0,
                    "nws_24h_in": 6.0,
                }
            }
        },
    )
    _write_json(
        pilot_path,
        {
            "schema_version": "1.0",
            "rows": [
                {"region": "wasatch", "model": "our_model", "qsf_mae_in": 1.4},
                {"region": "green_mountains", "model": "our_model", "qsf_mae_in": 1.7},
            ],
        },
    )

    scorecard = compute_regional_scorecard(
        archive,
        hist,
        pilot_scorecard_path=pilot_path,
        min_samples=2,
    )
    assert scorecard["schema_version"] == "2.0"
    assert scorecard["promotion_criteria"] == {
        "min_samples": 2,
        "must_beat_baselines": ["nbm", "nws"],
        "primary_metric": "qsf_mae_in",
    }
    assert scorecard["summary"]["regions_total"] == 15
    assert scorecard["summary"]["regions_promoted"] == 1

    by_region = {r["region"]: r for r in scorecard["regions"]}
    w = by_region["wasatch"]
    assert w["promoted"] is True
    assert w["status"] == "promoted"
    assert w["n_pairs"] == 2
    assert w["our_model"]["qsf_mae_in"] == pytest.approx(1.0)
    assert w["our_model"]["qsf_rmse_in"] == pytest.approx(1.0)
    assert w["our_model"]["qsf_bias_in"] == pytest.approx(0.0)
    assert w["our_model"]["crps_in"] is not None and w["our_model"]["crps_in"] >= 0.0
    assert w["our_model"]["bss_6in"] is not None and math.isfinite(w["our_model"]["bss_6in"])
    assert w["baselines"]["nbm"] == {"qsf_mae_in": 2.5, "qsf_bias_in": 0.5}
    assert w["baselines"]["nws"] == {"qsf_mae_in": 3.5, "qsf_bias_in": 0.5}
    assert w["historical_pilot_oos"] == [
        {"region": "wasatch", "model": "our_model", "qsf_mae_in": 1.4}
    ]
    assert by_region["green_mountains"]["historical_pilot_oos"] == [
        {"region": "green_mountains", "model": "our_model", "qsf_mae_in": 1.7}
    ]
    assert by_region["bc_coast"]["promoted"] is False
    assert by_region["bc_coast"]["status"] == "collecting_samples"
    assert by_region["bc_coast"]["historical_pilot_oos"] is None


def test_cli_end_to_end(tmp_path: Path) -> None:
    payloads = tmp_path / "payloads"
    archive = tmp_path / "archive"
    hist = tmp_path / "history"
    out = tmp_path / "scorecard.json"

    _write_json(
        payloads / "resorts" / "alta-ski-area.json",
        _make_payload("alta-ski-area", "wasatch", "2026-12-20T00:00:00Z", 2.0, 4.0, 6.0),
    )
    _write_json(
        hist / "alta-ski-area.json",
        {
            "station": {"id": "766:UT:SNTL", "network": "SNOTEL", "name": "Snowbird"},
            "stationDays": [],
            "reportedSnowfall": [{"date": "2026-12-21", "inches": 4.0}],
        },
    )

    rc = main(
        [
            "--payloads-dir",
            str(payloads),
            "--archive-dir",
            str(archive),
            "--history-dir",
            str(hist),
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema_version"] == "2.0"
    assert len(data["regions"]) == 15
