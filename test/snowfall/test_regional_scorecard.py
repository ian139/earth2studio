"""Unit tests for NA station inventory and regional verification scorecards."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from snowfall.catalog import PilotResort
from snowfall.ingest.na_stations import MAX_DAILY_SNOW_IN, load_na_station_inventory
from snowfall.regions import NA_REGIONS
from snowfall.verify.regional_scorecard import (
    ARCHIVE_SCHEMA_VERSION,
    archive_na_forecast_snapshot,
    compute_regional_scorecard,
    evaluate_promotion,
    main,
)


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _make_detail(
    slug: str,
    score_region: str,
    init_time_utc: str,
    *,
    p10: float,
    p50: float,
    p90: float,
    nbm: float,
    generated_at_utc: str = "2026-12-20T01:00:00Z",
    include_lead_30: bool = True,
) -> dict:
    steps = [
        {
            "lead_hours": lead,
            "valid_time_utc": (
                datetime.fromisoformat(init_time_utc.replace("Z", "+00:00"))
                + timedelta(hours=lead)
            ).isoformat(),
            "snow_level_ft": 5000,
            "slr": 12.0,
            "ptype": "snow",
            "gust_mph": 20.0,
            "qpf_in": 0.1,
            "nbm_raw_p50_in": nbm,
            "base": {"p50_in": p50},
            "mid": {"p50_in": p50},
            "summit": {"p50_in": p50},
        }
        for lead in (6, 12, 18, 24)
    ]
    if include_lead_30:
        steps.append(
            {
                "lead_hours": 30,
                "valid_time_utc": "2026-12-21T06:00:00Z",
                "snow_level_ft": 5000,
                "slr": 12.0,
                "ptype": "snow",
                "gust_mph": 20.0,
                "qpf_in": 0.1,
                "nbm_raw_p50_in": 99.0,
                "base": {"p50_in": 99.0},
                "mid": {"p50_in": 99.0},
                "summit": {"p50_in": 99.0},
            }
        )
    return {
        "resort": {
            "slug": slug,
            "name": slug,
            "score_region": score_region,
            "grid_id": "conus",
        },
        "init_time_utc": init_time_utc,
        "generated_at_utc": generated_at_utc,
        "windows": {"24h": {"mid": {"p10_in": 4 * p10, "p50_in": 4 * p50, "p90_in": 4 * p90}}},
        "steps": steps,
    }


def _write_cycle(
    cycle_dir: Path,
    *,
    cycle_id: str,
    init_time_utc: str,
    resorts: list[dict],
    generated_at_utc: str = "2026-12-20T01:00:00Z",
) -> None:
    _write_json(
        cycle_dir / "manifest.json",
        {
            "cycle_id": cycle_id,
            "init_time_utc": init_time_utc,
            "generated_at_utc": generated_at_utc,
        },
    )
    for detail in resorts:
        slug = detail["resort"]["slug"]
        _write_json(cycle_dir / "resorts" / f"{slug}.json", detail)


def _write_history_day(hist: Path, slug: str, date: str, inches: float) -> None:
    path = hist / f"{slug}.json"
    data = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.exists()
        else {
            "station": {"id": "X:Y", "network": "SNOTEL", "name": "Test"},
            "stationDays": [],
            "reportedSnowfall": [],
        }
    )
    entries = {entry["date"]: entry for entry in data.get("reportedSnowfall", [])}
    entries[date] = {"date": date, "inches": inches}
    data["reportedSnowfall"] = [entries[d] for d in sorted(entries)]
    _write_json(path, data)


def _archive_record(
    *,
    slug: str,
    region: str,
    valid_date: str,
    init_time_utc: str,
    window_end_utc: str,
    p50: float,
    nbm: float | None,
    nws: float | None,
    obs_p10: float | None = None,
    obs_p90: float | None = None,
) -> dict:
    return {
        "init_time_utc": init_time_utc,
        "valid_date": valid_date,
        "window_end_utc": window_end_utc,
        "region": region,
        "our_p10_24h_in": p50 if obs_p10 is None else obs_p10,
        "our_p50_24h_in": p50,
        "our_p90_24h_in": p50 if obs_p90 is None else obs_p90,
        "nbm_24h_in": nbm,
        "nws_24h_in": nws,
    }


def _write_snapshot(
    archive: Path,
    cycle_id: str,
    resorts: dict[str, dict],
    *,
    schema_version: str = ARCHIVE_SCHEMA_VERSION,
    init_time_utc: str = "2026-12-20T00:00:00+00:00",
) -> None:
    _write_json(
        archive / f"{cycle_id}.json",
        {
            "schema_version": schema_version,
            "cycle_id": cycle_id,
            "init_time_utc": init_time_utc,
            "generated_at_utc": "2026-12-20T01:00:00+00:00",
            "snapshot_time_utc": "2026-12-20T01:05:00+00:00",
            "resort_count": len(resorts),
            "resorts": resorts,
        },
    )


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
                {"date": "2026-12-08", "depthIn": 99.0},  # after a gap -> no daily value
                {"date": "2026-12-09", "depthIn": 101.0},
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
    assert inv.observed_snow_in("alta-ski-area", "2026-12-08") is None
    assert inv.observed_snow_in("alta-ski-area", "2026-12-09") == pytest.approx(2.0)
    assert inv.observed_snow_in("missing-resort", "2026-12-05") is None


def test_archive_from_conus_cycle_is_idempotent_and_sums_24h(tmp_path: Path) -> None:
    cycle_dir = tmp_path / "conus" / "cycles" / "20261220T00Z"
    archive = tmp_path / "archive"
    _write_cycle(
        cycle_dir,
        cycle_id="20261220T00Z",
        init_time_utc="2026-12-20T00:00:00Z",
        resorts=[
            _make_detail(
                "alta-ski-area",
                "wasatch",
                "2026-12-20T00:00:00Z",
                p10=1.0,
                p50=2.0,
                p90=3.0,
                nbm=0.5,
            ),
            _make_detail(
                "whistler-blackcomb",
                "bc_coast",
                "2026-12-20T00:00:00Z",
                p10=0.5,
                p50=1.5,
                p90=2.5,
                nbm=0.25,
            ),
        ],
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

    out1 = archive_na_forecast_snapshot(
        cycle_dir,
        archive,
        ski_tracker_forecast_path=fc_path,
        snapshot_time_utc=datetime(2026, 12, 20, 18, 5, 0, tzinfo=timezone.utc),
    )
    out2 = archive_na_forecast_snapshot(
        cycle_dir,
        archive,
        ski_tracker_forecast_path=fc_path,
        snapshot_time_utc=datetime(2026, 12, 20, 18, 6, 0, tzinfo=timezone.utc),
    )
    assert out1 == archive / "20261220T00Z.json"
    assert out2 == out1
    assert sorted(p.name for p in archive.glob("*.json")) == ["20261220T00Z.json"]

    snap = json.loads(out1.read_text(encoding="utf-8"))
    assert snap["schema_version"] == ARCHIVE_SCHEMA_VERSION
    assert snap["range_quantiles"] == [0.25, 0.75]
    assert snap["cycle_id"] == "20261220T00Z"
    assert snap["resort_count"] == 2
    alta = snap["resorts"]["alta-ski-area"]
    assert alta["valid_date"] == "2026-12-21"
    assert alta["region"] == "wasatch"
    assert alta["our_p10_24h_in"] == pytest.approx(4.0)
    assert alta["our_p50_24h_in"] == pytest.approx(8.0)
    assert alta["our_p90_24h_in"] == pytest.approx(12.0)
    assert alta["nbm_24h_in"] == pytest.approx(2.0)
    # forecast.json generated 18h from cycle init -> NWS value dropped
    assert alta["nws_24h_in"] is None
    assert snap["resorts"]["whistler-blackcomb"]["nws_24h_in"] is None

    # Fresh forecast.json within 12h keeps the NWS/HRDPS value.
    fc_fresh = tmp_path / "forecast_fresh.json"
    _write_json(
        fc_fresh,
        {
            "generatedAt": "2026-12-20T06:00:00Z",
            "resorts": {
                "alta-ski-area": {"snow24hIn": 8.0, "source": "nws"},
                "whistler-blackcomb": {"snow24hIn": 4.2, "source": "hrdps"},
            },
        },
    )
    snap_fresh = json.loads(
        archive_na_forecast_snapshot(
            cycle_dir,
            archive,
            ski_tracker_forecast_path=fc_fresh,
        ).read_text(encoding="utf-8")
    )
    assert snap_fresh["resorts"]["alta-ski-area"]["nws_24h_in"] == pytest.approx(8.0)
    assert snap_fresh["resorts"]["whistler-blackcomb"]["nws_24h_in"] == pytest.approx(4.2)

    # Once NWS is recorded, a later refresh must not replace the original forecast.
    _write_json(
        fc_fresh,
        {
            "generatedAt": "2026-12-20T09:00:00Z",
            "resorts": {"alta-ski-area": {"snow24hIn": 1.0, "source": "nws"}},
        },
    )
    kept = json.loads(
        archive_na_forecast_snapshot(
            cycle_dir, archive, ski_tracker_forecast_path=fc_fresh
        ).read_text(encoding="utf-8")
    )
    assert kept["resorts"]["alta-ski-area"]["nws_24h_in"] == pytest.approx(8.0)


def test_evaluate_promotion_requires_pairs_days_snow_days_and_baselines() -> None:
    # 30 pairs but only one date blocks.
    promoted, status, _ = evaluate_promotion(30, 1, 1, 1.0, 0.0, 2.0, 0.0, 2.0)
    assert (promoted, status) == (False, "collecting_samples")

    # 9 distinct dates blocks.
    promoted, status, _ = evaluate_promotion(30, 9, 5, 1.0, 0.0, 2.0, 0.0, 2.0)
    assert (promoted, status) == (False, "collecting_samples")

    # fewer than 5 snow days blocks.
    promoted, status, _ = evaluate_promotion(30, 10, 4, 1.0, 0.0, 2.0, 0.0, 2.0)
    assert (promoted, status) == (False, "collecting_samples")

    # Missing NBM blocks promotion (never skipped).
    promoted, status, reason = evaluate_promotion(30, 10, 5, 1.0, 0.0, None, None, 2.0)
    assert promoted is False
    assert status == "blocked"
    assert "NBM" in reason

    # Missing NWS blocks promotion.
    promoted, status, reason = evaluate_promotion(30, 10, 5, 1.0, 0.0, 2.0, 0.0, None)
    assert promoted is False
    assert status == "blocked"
    assert "NWS" in reason

    promoted, status, reason = evaluate_promotion(10, 1, 1, 1.0, 0.0, 2.0, 0.0, 2.0, min_pairs=30)
    assert (promoted, status) == (False, "collecting_samples")
    assert "30" in reason and "10" in reason

    promoted, status, _ = evaluate_promotion(30, 10, 5, 1.2, 0.1, 1.8, 0.2, 2.0)
    assert (promoted, status) == (True, "promoted")

    promoted, status, reason = evaluate_promotion(30, 10, 5, 1.8, 0.1, 1.8, 0.1, 2.0)
    assert (promoted, status) == (False, "below_baseline")
    assert "NBM MAE" in reason

    promoted, status, reason = evaluate_promotion(30, 10, 5, 1.9, 0.1, 2.5, 0.1, 1.8)
    assert (promoted, status) == (False, "below_baseline")
    assert "NWS MAE" in reason

    promoted, status, reason = evaluate_promotion(30, 10, 5, 1.0, 0.8, 1.8, 0.2, 2.0)
    assert (promoted, status) == (False, "below_baseline")
    assert "bias" in reason.lower()


def test_scorecard_dedups_cycles_and_ignores_old_schema(tmp_path: Path) -> None:
    hist = tmp_path / "history"
    archive = tmp_path / "archive"
    _write_history_day(hist, "alta-ski-area", "2026-12-21", 2.0)

    # Two cycles whose 24h windows end on the same observation date.
    _write_snapshot(
        archive,
        "20261220T00Z",
        {
            "alta-ski-area": _archive_record(
                slug="alta-ski-area",
                region="wasatch",
                valid_date="2026-12-21",
                init_time_utc="2026-12-20T00:00:00+00:00",
                window_end_utc="2026-12-21T00:00:00+00:00",
                p50=9.0,
                nbm=8.0,
                nws=7.0,
            )
        },
        init_time_utc="2026-12-20T00:00:00+00:00",
    )
    _write_snapshot(
        archive,
        "20261220T12Z",
        {
            "alta-ski-area": _archive_record(
                slug="alta-ski-area",
                region="wasatch",
                valid_date="2026-12-21",
                init_time_utc="2026-12-20T12:00:00+00:00",
                window_end_utc="2026-12-21T12:00:00+00:00",
                p50=3.0,
                nbm=4.0,
                nws=5.0,
            )
        },
        init_time_utc="2026-12-20T12:00:00+00:00",
    )
    # Old-schema archive from the retired model must be ignored.
    _write_snapshot(
        archive,
        "20261219T12Z",
        {
            "alta-ski-area": _archive_record(
                slug="alta-ski-area",
                region="wasatch",
                valid_date="2026-12-21",
                init_time_utc="2026-12-19T12:00:00+00:00",
                window_end_utc="2026-12-20T12:00:00+00:00",
                p50=100.0,
                nbm=0.0,
                nws=0.0,
            )
        },
        schema_version="2.0",
        init_time_utc="2026-12-19T12:00:00+00:00",
    )

    scorecard = compute_regional_scorecard(
        archive, hist, min_pairs=1, min_days=1, min_snow_days=1
    )
    wasatch = next(r for r in scorecard["regions"] if r["region"] == "wasatch")
    assert wasatch["n_pairs"] == 1
    assert wasatch["n_days"] == 1
    assert wasatch["n_snow_days"] == 1


def test_scorecard_uses_snapshot_range_quantiles_for_crps_and_bss6(tmp_path: Path) -> None:
    def _score_with_quantiles(quantiles: list[float] | None) -> dict:
        hist = tmp_path / ("h_none" if quantiles is None else f"h_{quantiles[0]}")
        archive = tmp_path / ("a_none" if quantiles is None else f"a_{quantiles[0]}")
        base = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
        for i in range(10):
            day = (base + timedelta(days=i)).date()
            obs_date = day.isoformat()
            is_storm = i == 0
            obs_in = 8.0 if is_storm else 0.0
            _write_history_day(hist, "alta-ski-area", obs_date, obs_in)
            init = (
                datetime.combine(day - timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc)
                + timedelta(hours=12)
            )
            cycle_id = init.strftime("%Y%m%dT%HZ")
            p10, p50, p90 = (5.0, 8.0, 11.0) if is_storm else (0.0, 0.2, 0.6)
            payload = {
                "schema_version": ARCHIVE_SCHEMA_VERSION,
                "cycle_id": cycle_id,
                "init_time_utc": init.isoformat(),
                "generated_at_utc": (init + timedelta(hours=1)).isoformat(),
                "snapshot_time_utc": (init + timedelta(hours=1)).isoformat(),
                "resort_count": 1,
                "resorts": {
                    "alta-ski-area": _archive_record(
                        slug="alta-ski-area",
                        region="wasatch",
                        valid_date=obs_date,
                        init_time_utc=init.isoformat(),
                        window_end_utc=(init + timedelta(hours=24)).isoformat(),
                        p50=p50,
                        nbm=p50,
                        nws=p50,
                        obs_p10=p10,
                        obs_p90=p90,
                    )
                },
            }
            if quantiles is not None:
                payload["range_quantiles"] = quantiles
            _write_json(archive / f"{cycle_id}.json", payload)
        sc = compute_regional_scorecard(archive, hist, min_pairs=1, min_days=1, min_snow_days=1)
        return next(r for r in sc["regions"] if r["region"] == "wasatch")

    w_default = _score_with_quantiles(None)
    w_80 = _score_with_quantiles([0.10, 0.90])
    w_50 = _score_with_quantiles([0.25, 0.75])

    assert w_default["our_model"]["crps_in"] == pytest.approx(w_80["our_model"]["crps_in"])
    assert w_50["our_model"]["crps_in"] != pytest.approx(w_80["our_model"]["crps_in"])
    assert w_50["our_model"]["bss_6in"] > 0.5
    assert w_80["our_model"]["bss_6in"] > 0.5
    # The 12Z cycle's window ends at 12:00Z on Dec 21 and is selected.
    assert wasatch["our_model"]["qsf_mae_in"] == pytest.approx(1.0)


def test_full_pass_promotes_with_calibrated_false(tmp_path: Path) -> None:
    hist = tmp_path / "history"
    archive = tmp_path / "archive"
    base = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    for i in range(12):
        day = (base + timedelta(days=i)).date()
        obs_date = day.isoformat()
        obs_in = 2.0 if i < 6 else 0.0
        _write_history_day(hist, "alta-ski-area", obs_date, obs_in)
        init = datetime.combine(day - timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc) + timedelta(hours=12)
        cycle_id = init.strftime("%Y%m%dT%HZ")
        _write_snapshot(
            archive,
            cycle_id,
            {
                "alta-ski-area": _archive_record(
                    slug="alta-ski-area",
                    region="wasatch",
                    valid_date=obs_date,
                    init_time_utc=init.isoformat(),
                    window_end_utc=(init + timedelta(hours=24)).isoformat(),
                    p50=obs_in + 0.1,
                    nbm=obs_in + 1.0,
                    nws=obs_in + 2.0,
                )
            },
            init_time_utc=init.isoformat(),
        )
    # Need 30+ pairs: add 3 more resort slugs for the same 10 dates.
    # Reuse one extra resort record per date via separate snapshots would collide on
    # (slug, date), so instead extend each snapshot with two more resorts.
    for i in range(12):
        day = (base + timedelta(days=i)).date()
        obs_date = day.isoformat()
        obs_in = 2.0 if i < 6 else 0.0
        for slug in ("snowbird", "brighton-resort"):
            _write_history_day(hist, slug, obs_date, obs_in)
        init = datetime.combine(day - timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc) + timedelta(hours=12)
        cycle_id = init.strftime("%Y%m%dT%HZ")
        path = archive / f"{cycle_id}.json"
        snap = json.loads(path.read_text(encoding="utf-8"))
        for slug in ("snowbird", "brighton-resort"):
            snap["resorts"][slug] = _archive_record(
                slug=slug,
                region="wasatch",
                valid_date=obs_date,
                init_time_utc=init.isoformat(),
                window_end_utc=(init + timedelta(hours=24)).isoformat(),
                p50=obs_in + 0.1,
                nbm=obs_in + 1.0,
                nws=obs_in + 2.0,
            )
        snap["resort_count"] = len(snap["resorts"])
        _write_json(path, snap)

    scorecard = compute_regional_scorecard(archive, hist)
    assert scorecard["schema_version"] == "2.0"
    assert scorecard["promotion_criteria"] == {
        "min_pairs": 30,
        "min_days": 10,
        "min_snow_days": 5,
        "must_beat_baselines": ["nbm", "nws"],
    }
    assert scorecard["summary"]["regions_total"] == 15
    assert scorecard["summary"]["regions_promoted"] == 1

    wasatch = next(r for r in scorecard["regions"] if r["region"] == "wasatch")
    assert wasatch["promoted"] is True
    assert wasatch["status"] == "promoted"
    assert wasatch["calibrated"] is False
    assert wasatch["n_pairs"] == 36
    assert wasatch["n_days"] == 12
    assert wasatch["n_snow_days"] == 6
    assert wasatch["our_model"]["qsf_mae_in"] == pytest.approx(0.1)
    assert wasatch["baselines"]["nbm"]["qsf_mae_in"] == pytest.approx(1.0)
    assert wasatch["baselines"]["nws"]["qsf_mae_in"] == pytest.approx(2.0)

    # A missing NBM baseline on one of the pairs removes it from the scored set.
    first_path = next(iter(sorted(archive.glob("*.json"))))
    snap = json.loads(first_path.read_text(encoding="utf-8"))
    snap["resorts"]["snowbird"]["nbm_24h_in"] = None
    _write_json(first_path, snap)
    scorecard2 = compute_regional_scorecard(archive, hist)
    wasatch2 = next(r for r in scorecard2["regions"] if r["region"] == "wasatch")
    assert wasatch2["n_pairs"] == 35
    # Baselines are scored on the same complete set as our model.
    assert wasatch2["baselines"]["nbm"]["qsf_mae_in"] == pytest.approx(1.0)


def test_cli_end_to_end(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    cycle_dir = data_dir / "conus" / "cycles" / "20261220T00Z"
    hist = tmp_path / "history"
    _write_cycle(
        cycle_dir,
        cycle_id="20261220T00Z",
        init_time_utc="2026-12-20T00:00:00Z",
        resorts=[
            _make_detail(
                "alta-ski-area",
                "wasatch",
                "2026-12-20T00:00:00Z",
                p10=1.5,
                p50=3.0,
                p90=4.5,
                nbm=1.0,
            )
        ],
    )
    _write_history_day(hist, "alta-ski-area", "2026-12-21", 3.0)
    fc_path = tmp_path / "forecast.json"
    _write_json(
        fc_path,
        {"generatedAt": "2026-12-20T06:00:00Z", "resorts": {"alta-ski-area": {"snow24hIn": 3.5, "source": "nws"}}},
    )

    rc = main(
        [
            "--data-dir",
            str(data_dir),
            "--cycle-dir",
            str(cycle_dir),
            "--history-dir",
            str(hist),
            "--ski-tracker-forecast",
            str(fc_path),
        ]
    )
    assert rc == 0
    assert (data_dir / "na_forecast_archive" / "20261220T00Z.json").is_file()
    out = data_dir / "na_scorecard.json"
    assert out.is_file()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema_version"] == "2.0"
    assert len(data["regions"]) == 15
    wasatch = next(r for r in data["regions"] if r["region"] == "wasatch")
    assert wasatch["n_pairs"] == 1
    assert wasatch["n_days"] == 1
    assert wasatch["n_snow_days"] == 1


def test_scorecard_uses_snapshot_range_quantiles_for_crps_and_bss6(tmp_path: Path) -> None:
    def _score_with_quantiles(quantiles: list[float] | None) -> dict:
        hist = tmp_path / ("h_none" if quantiles is None else f"h_{quantiles[0]}")
        archive = tmp_path / ("a_none" if quantiles is None else f"a_{quantiles[0]}")
        base = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
        for i in range(10):
            day = (base + timedelta(days=i)).date()
            obs_date = day.isoformat()
            is_storm = i == 0
            obs_in = 8.0 if is_storm else 0.0
            _write_history_day(hist, "alta-ski-area", obs_date, obs_in)
            init = (
                datetime.combine(day - timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc)
                + timedelta(hours=12)
            )
            cycle_id = init.strftime("%Y%m%dT%HZ")
            p10, p50, p90 = (5.0, 8.0, 11.0) if is_storm else (0.0, 0.2, 0.6)
            payload = {
                "schema_version": ARCHIVE_SCHEMA_VERSION,
                "cycle_id": cycle_id,
                "init_time_utc": init.isoformat(),
                "generated_at_utc": (init + timedelta(hours=1)).isoformat(),
                "snapshot_time_utc": (init + timedelta(hours=1)).isoformat(),
                "resort_count": 1,
                "resorts": {
                    "alta-ski-area": _archive_record(
                        slug="alta-ski-area",
                        region="wasatch",
                        valid_date=obs_date,
                        init_time_utc=init.isoformat(),
                        window_end_utc=(init + timedelta(hours=24)).isoformat(),
                        p50=p50,
                        nbm=p50,
                        nws=p50,
                        obs_p10=p10,
                        obs_p90=p90,
                    )
                },
            }
            if quantiles is not None:
                payload["range_quantiles"] = quantiles
            _write_json(archive / f"{cycle_id}.json", payload)
        sc = compute_regional_scorecard(archive, hist, min_pairs=1, min_days=1, min_snow_days=1)
        return next(r for r in sc["regions"] if r["region"] == "wasatch")

    w_default = _score_with_quantiles(None)
    w_80 = _score_with_quantiles([0.10, 0.90])
    w_50 = _score_with_quantiles([0.25, 0.75])

    assert w_default["our_model"]["crps_in"] == pytest.approx(w_80["our_model"]["crps_in"])
    assert w_50["our_model"]["crps_in"] != pytest.approx(w_80["our_model"]["crps_in"])
    assert w_50["our_model"]["bss_6in"] > 0.5
    assert w_80["our_model"]["bss_6in"] > 0.5
