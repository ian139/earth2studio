"""Unit tests for shadow-mode payload archiving and live verification scorecard refresh."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from snowfall.catalog import PilotResort, load_pilot_catalog
from snowfall.ensemble.elevation import EXCEEDANCE_THRESHOLDS_IN
from snowfall.serve.payload import (
    build_public_scorecard_payload,
    write_payload_bundle,
)
from snowfall.serve.shadow import (
    FORECAST_COLUMNS,
    archive_payload_snapshot,
    build_resort_truth_from_store,
    load_archived_payload_forecasts,
    run_shadow_verification,
)
from snowfall.store import GroundTruthStore
from snowfall.verify.metrics import INCHES_TO_MM


def _make_resort_payload(
    resort: PilotResort,
    *,
    init_time_utc: str,
    totals_mid_in: dict[str, tuple[float, float, float]],
    slr: float = 12.0,
) -> dict:
    """Create a schema-valid per-resort JSON payload with deterministic totals."""
    init_ts = pd.Timestamp(init_time_utc, tz="UTC") if "T" not in init_time_utc else pd.to_datetime(init_time_utc, utc=True)

    def _window_block(p10: float, p50: float, p90: float) -> dict:
        return {
            "p10_in": round(p10, 2),
            "p50_in": round(p50, 2),
            "p90_in": round(p90, 2),
            **{
                f"prob_{thr}in": 0.5 if p50 >= float(thr) else 0.1
                for thr in EXCEEDANCE_THRESHOLDS_IN
            },
        }

    totals_full = {
        label: _window_block(*totals_mid_in[label])
        for label in ("24h", "72h", "7d", "15d")
    }
    elevations = {
        band: {
            "elevation_ft": round(
                resort.base_ft if band == "base" else resort.mid_ft if band == "mid" else resort.summit_ft,
                1,
            ),
            "totals": totals_full,
        }
        for band in ("base", "mid", "summit")
    }
    timeline = [
        {
            "valid_end_utc": (init_ts + pd.Timedelta(hours=lh)).isoformat(),
            "lead_hours": lh,
            "snow_level_ft": 5000,
            "slr": slr,
            "precip_type": "snow",
            "rime_risk": 0.1,
            "wind_gust_mph": 20.0,
            "wind_hold_risk": 0.1,
            "base": {"p10_in": 1.0, "p50_in": 2.0, "p90_in": 3.0, "precip_type": "snow"},
            "mid": {"p10_in": 1.0, "p50_in": 2.0, "p90_in": 3.0, "precip_type": "snow"},
            "summit": {"p10_in": 1.0, "p50_in": 2.0, "p90_in": 3.0, "precip_type": "snow"},
        }
        for lh in (24, 72, 168)
    ]
    return {
        "schema_version": "1.0",
        "resort_slug": resort.slug,
        "name": resort.name,
        "region": resort.region,
        "init_time_utc": init_ts.isoformat(),
        "generated_at_utc": init_ts.isoformat(),
        "metadata": {
            "model_mix_weights": {"ncep_hrrr_conus": 0.5, "ecmwf_ifs025": 0.5},
            "feed_ages_hours": {"ncep_hrrr_conus": 0.5, "ecmwf_ifs025": 1.0},
            "stale_feeds": [],
            "degraded": False,
            "n_members": 21,
            "calibration_applied": {"phase2_ml": True, "phase3_emos": True},
        },
        "elevations": elevations,
        "timeline": timeline,
    }


def _write_bundle(out_dir: Path, payloads: dict[str, dict]) -> None:
    sc = build_public_scorecard_payload(pd.DataFrame())
    write_payload_bundle(out_dir, payloads, sc)


def _daily_obs_rows(
    station_id: str,
    region: str,
    dates: list[str],
    snowfall_mm: list[float],
    precip_mm: list[float],
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station_id": station_id,
            "network": "SNOTEL" if region == "wasatch" else "GHCN",
            "region": region,
            "obs_time_utc": pd.to_datetime(dates, utc=True),
            "snowfall_mm": snowfall_mm,
            "precip_mm": precip_mm,
            "swe_mm": np.nan,
            "snow_depth_mm": np.nan,
            "precip_accum_mm": np.nan,
            "temp_obs_c": -5.0,
            "temp_avg_c": -5.0,
            "temp_min_c": -8.0,
            "temp_max_c": -2.0,
            "rh_pct": 80.0,
            "qc_passed": True,
            "source": "synthetic",
        }
    )


def test_archive_payload_snapshot_idempotent(tmp_path: Path) -> None:
    cat = load_pilot_catalog()
    alta = cat.resorts_by_slug["alta-ski-area"]
    payloads_dir = tmp_path / "payloads"
    archive_dir = tmp_path / "archive"

    # Empty / nonexistent payloads_dir returns None
    assert archive_payload_snapshot(payloads_dir, archive_dir) is None

    payload = _make_resort_payload(
        alta,
        init_time_utc="2026-01-15T18:00:00Z",
        totals_mid_in={
            "24h": (4.0, 6.0, 10.0),
            "72h": (8.0, 14.0, 22.0),
            "7d": (12.0, 20.0, 32.0),
            "15d": (18.0, 30.0, 46.0),
        },
    )
    _write_bundle(payloads_dir, {alta.slug: payload})

    snap1 = archive_payload_snapshot(payloads_dir, archive_dir)
    assert snap1 == archive_dir / "20260115T180000Z"
    assert (snap1 / "resorts" / f"{alta.slug}.json").is_file()
    assert (snap1 / "manifest.json").is_file()

    mtime_before = (snap1 / "resorts" / f"{alta.slug}.json").stat().st_mtime_ns
    snap2 = archive_payload_snapshot(payloads_dir, archive_dir)
    assert snap2 == snap1
    assert (snap2 / "resorts" / f"{alta.slug}.json").stat().st_mtime_ns == mtime_before


def test_load_archived_payload_forecasts_monotonic_and_mm_conversion(tmp_path: Path) -> None:
    cat = load_pilot_catalog()
    alta = cat.resorts_by_slug["alta-ski-area"]
    payloads_dir = tmp_path / "payloads"
    archive_dir = tmp_path / "archive"

    totals_in = {
        "24h": (2.0, 5.0, 9.0),
        "72h": (6.0, 12.0, 20.0),
        "7d": (10.0, 18.0, 30.0),
        "15d": (15.0, 25.0, 40.0),
    }
    p1 = _make_resort_payload(alta, init_time_utc="2026-01-15T18:00:00Z", totals_mid_in=totals_in)
    p2 = _make_resort_payload(alta, init_time_utc="2026-01-16T18:00:00Z", totals_mid_in=totals_in)

    _write_bundle(payloads_dir, {alta.slug: p1})
    single_df = load_archived_payload_forecasts(payloads_dir, band="mid")
    assert tuple(single_df.columns) == FORECAST_COLUMNS
    # 1 resort * 3 windows (24h, 72h, 7d) * 21 members = 63 rows
    assert len(single_df) == 63
    assert sorted(single_df["lead_hours"].unique().tolist()) == [24, 72, 168]
    assert set(single_df["source"].unique()) == {"snowfall_live"}

    for label, lh in (("24h", 24), ("72h", 72), ("7d", 168)):
        sub = single_df[single_df["lead_hours"] == lh].sort_values("member_id")
        vals = sub["snowfall_mm"].to_numpy()
        assert len(vals) == 21
        assert sub["member_id"].tolist() == list(range(21))
        assert np.all(vals >= 0.0)
        assert np.all(np.diff(vals) >= -1e-9)
        p10_in, p50_in, p90_in = totals_in[label]
        assert np.percentile(vals, 10) == pytest.approx(p10_in * INCHES_TO_MM, rel=1e-6)
        assert np.percentile(vals, 50) == pytest.approx(p50_in * INCHES_TO_MM, rel=1e-6)
        assert np.percentile(vals, 90) == pytest.approx(p90_in * INCHES_TO_MM, rel=1e-6)

    # Multi-snapshot archive directory
    archive_payload_snapshot(payloads_dir, archive_dir)
    _write_bundle(payloads_dir, {alta.slug: p2})
    archive_payload_snapshot(payloads_dir, archive_dir)

    multi_df = load_archived_payload_forecasts(archive_dir, band="mid")
    assert len(multi_df) == 126
    assert multi_df["init_time_utc"].nunique() == 2


def test_build_resort_truth_from_store_rolling_windows(tmp_path: Path) -> None:
    cat = load_pilot_catalog()
    alta = cat.resorts_by_slug["alta-ski-area"]
    assert alta.primary_station_id is not None

    store = GroundTruthStore(tmp_path / "store")
    dates = [f"2026-01-{d:02d}T00:00:00Z" for d in range(10, 18)]  # 8 consecutive days
    snow = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
    precip = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    store.upsert_observations(
        _daily_obs_rows(alta.primary_station_id, alta.region, dates, snow, precip),
        freq="daily",
    )

    truth = build_resort_truth_from_store(store, cat, window_hours=(24, 72, 168))
    alta_truth = truth[truth["resort_slug"] == alta.slug]

    t24 = alta_truth[alta_truth["window_hours"] == 24].set_index("obs_time_utc")
    t72 = alta_truth[alta_truth["window_hours"] == 72].set_index("obs_time_utc")
    t168 = alta_truth[alta_truth["window_hours"] == 168].set_index("obs_time_utc")

    end_ts = pd.Timestamp("2026-01-17T00:00:00Z")
    assert t24.loc[end_ts, "qsf_mm"] == pytest.approx(80.0)
    assert t72.loc[end_ts, "qsf_mm"] == pytest.approx(60.0 + 70.0 + 80.0)
    assert t168.loc[end_ts, "qsf_mm"] == pytest.approx(sum(snow[1:]))
    assert t168.loc[end_ts, "qpf_mm"] == pytest.approx(sum(precip[1:]))
    assert len(t72) == 6  # days 12..17
    assert len(t168) == 2  # days 16..17


def test_run_shadow_verification_end_to_end_and_tolerant_alignment(tmp_path: Path) -> None:
    cat = load_pilot_catalog()
    alta = cat.resorts_by_slug["alta-ski-area"]
    stowe = cat.resorts_for_region("green_mountains")[0]
    assert alta.primary_station_id is not None
    assert stowe.primary_station_id is not None

    store = GroundTruthStore(tmp_path / "store")
    payloads_dir = tmp_path / "payloads"
    archive_dir = tmp_path / "archive"
    sc_parquet = store.root / "scorecard.parquet"
    sc_json = payloads_dir / "scorecard.json"

    # Seed historical OOS scorecard rows (without eval_mode column to verify auto-tagging)
    hist_df = pd.DataFrame(
        [
            {"source": "phase3_emos", "region": "wasatch", "n": 150, "qsf_crps": 14.6},
            {"source": "phase3_emos", "region": "green_mountains", "n": 140, "qsf_crps": 12.2},
        ]
    )
    hist_df.to_parquet(sc_parquet, index=False, engine="pyarrow")

    # Daily observations at 00:00Z from Jan 10 to Jan 25 (16 consecutive days)
    dates = [f"2026-01-{d:02d}T00:00:00Z" for d in range(10, 26)]
    obs_ut = _daily_obs_rows(
        alta.primary_station_id,
        alta.region,
        dates,
        [150.0] * len(dates),
        [12.0] * len(dates),
    )
    obs_vt = _daily_obs_rows(
        stowe.primary_station_id,
        stowe.region,
        dates,
        [100.0] * len(dates),
        [10.0] * len(dates),
    )
    store.upsert_observations(pd.concat([obs_ut, obs_vt], ignore_index=True), freq="daily")

    # Archive two snapshots initialized at 18:00Z (so valid_end_utc is 18:00Z,
    # 6h before next 00:00Z daily report -> tests +/-12h tolerant matching!)
    for init_str in ("2026-01-14T18:00:00Z", "2026-01-15T18:00:00Z"):
        p_ut = _make_resort_payload(
            alta,
            init_time_utc=init_str,
            totals_mid_in={
                "24h": (4.0, 6.0, 8.0),
                "72h": (14.0, 18.0, 22.0),
                "7d": (35.0, 42.0, 50.0),
                "15d": (60.0, 75.0, 90.0),
            },
        )
        p_vt = _make_resort_payload(
            stowe,
            init_time_utc=init_str,
            totals_mid_in={
                "24h": (3.0, 4.0, 6.0),
                "72h": (9.0, 12.0, 16.0),
                "7d": (22.0, 28.0, 35.0),
                "15d": (40.0, 50.0, 65.0),
            },
        )
        _write_bundle(payloads_dir, {alta.slug: p_ut, stowe.slug: p_vt})
        archive_payload_snapshot(payloads_dir, archive_dir)

    # Add NWS baseline forecasts overlapping the same windows
    nws_rows = [
        {
            "init_time_utc": pd.Timestamp(init_str),
            "valid_start_utc": pd.Timestamp(init_str),
            "valid_end_utc": pd.Timestamp(init_str) + pd.Timedelta(hours=w_h),
            "window_hours": w_h,
            "lead_hours": w_h,
            "resort_slug": resort.slug,
            "region": resort.region,
            "source": "nws",
            "snowfall_mm": daily_mm * (w_h / 24.0),
            "qpf_mm": (daily_mm / 12.0) * (w_h / 24.0),
            "slr": 12.0,
            "member_id": -1,
        }
        for init_str in ("2026-01-14T18:00:00Z", "2026-01-15T18:00:00Z")
        for resort, daily_mm in ((alta, 160.0), (stowe, 110.0))
        for w_h in (24, 72)
    ]
    store.upsert_baselines(pd.DataFrame(nws_rows))

    refreshed = run_shadow_verification(
        store,
        cat,
        payloads_dir=payloads_dir,
        archive_dir=archive_dir,
        scorecard_parquet=sc_parquet,
        scorecard_json=sc_json,
    )

    assert "eval_mode" in refreshed.columns
    shadow_rows = refreshed[refreshed["eval_mode"] == "shadow_live"]
    hist_rows = refreshed[refreshed["eval_mode"] == "historical_oos"]

    assert len(hist_rows) == 2
    assert set(hist_rows["source"]) == {"phase3_emos"}
    assert {"snowfall_live", "nws"}.issubset(set(shadow_rows["source"]))
    assert set(shadow_rows["region"]) == {"wasatch", "green_mountains"}
    assert (shadow_rows["n"] > 0).all()

    # Validate scorecard.json strictly with allow_nan=False
    assert sc_json.is_file()
    raw_text = sc_json.read_text(encoding="utf-8")
    parsed = json.loads(raw_text)
    json.dumps(parsed, allow_nan=False)
    assert len(parsed["rows"]) == len(refreshed)

    # Re-running is idempotent (does not duplicate shadow_live rows)
    refreshed_again = run_shadow_verification(
        store,
        cat,
        payloads_dir=payloads_dir,
        archive_dir=archive_dir,
        scorecard_parquet=sc_parquet,
        scorecard_json=sc_json,
    )
    assert len(refreshed_again) == len(refreshed)


def test_run_shadow_verification_preserves_historical_oos_without_future_obs(
    tmp_path: Path,
) -> None:
    cat = load_pilot_catalog()
    alta = cat.resorts_by_slug["alta-ski-area"]

    store = GroundTruthStore(tmp_path / "store")
    payloads_dir = tmp_path / "payloads"
    archive_dir = tmp_path / "archive"
    sc_parquet = store.root / "scorecard.parquet"
    sc_json = payloads_dir / "scorecard.json"

    hist_df = pd.DataFrame(
        [
            {
                "source": "phase3_emos",
                "region": "wasatch",
                "eval_mode": "historical_oos",
                "n": 200,
                "qsf_crps": 14.6,
            }
        ]
    )
    hist_df.to_parquet(sc_parquet, index=False, engine="pyarrow")

    # Payload initialized far in the future where zero obs exist
    p_future = _make_resort_payload(
        alta,
        init_time_utc="2027-01-10T00:00:00Z",
        totals_mid_in={
            "24h": (2.0, 4.0, 7.0),
            "72h": (6.0, 10.0, 15.0),
            "7d": (12.0, 18.0, 26.0),
            "15d": (20.0, 30.0, 44.0),
        },
    )
    _write_bundle(payloads_dir, {alta.slug: p_future})

    refreshed = run_shadow_verification(
        store,
        cat,
        payloads_dir=payloads_dir,
        archive_dir=archive_dir,
        scorecard_parquet=sc_parquet,
        scorecard_json=sc_json,
    )

    assert len(refreshed) == 1
    assert refreshed.iloc[0]["source"] == "phase3_emos"
    assert refreshed.iloc[0]["eval_mode"] == "historical_oos"
    assert refreshed.iloc[0]["qsf_crps"] == pytest.approx(14.6)

    parsed = json.loads(sc_json.read_text(encoding="utf-8"))
    json.dumps(parsed, allow_nan=False)
    assert len(parsed["rows"]) == 1
    assert parsed["rows"][0]["eval_mode"] == "historical_oos"
