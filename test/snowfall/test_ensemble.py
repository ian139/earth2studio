"""Unit tests for Phase 3 ensemble stitching, EMOS calibration, and elevation downscaling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from snowfall.catalog import load_pilot_catalog
from snowfall.ensemble.calibrate import EMOSCalibrator, apply_live_calibration
from snowfall.ensemble.elevation import downscale_elevation_profile
from snowfall.ensemble.stitch import (
    align_accumulation_to_6h,
    handoff_weight,
    parse_open_meteo_hourly,
    stitch_ensembles,
)


def test_align_accumulation_conserves_total_precip_across_cadences() -> None:
    init = pd.Timestamp("2026-12-23T00:00:00Z")
    # 12 hourly steps with 2 mm/h = 24 mm total -> two 6h buckets of 12 mm each
    df_1h = pd.DataFrame(
        {
            "resort_slug": "alta-ski-area",
            "region": "wasatch",
            "source": "hrrr",
            "member_id": 0,
            "init_time_utc": init,
            "lead_hours": list(range(1, 13)),
            "snowfall_mm": [20.0] * 12,
            "qpf_mm": [2.0] * 12,
        }
    )
    out_6h = align_accumulation_to_6h(df_1h, native_step_hours=1)
    assert len(out_6h) == 2
    assert out_6h["lead_hours"].tolist() == [6, 12]
    assert out_6h["qpf_mm"].sum() == pytest.approx(24.0)
    assert out_6h["snowfall_mm"].sum() == pytest.approx(240.0)

    # 3-hourly GEFS cadence: 4 steps of 6 mm -> two 6h buckets of 12 mm each
    df_3h = pd.DataFrame(
        {
            "resort_slug": "alta-ski-area",
            "region": "wasatch",
            "source": "gefs",
            "member_id": 0,
            "init_time_utc": init,
            "lead_hours": [3, 6, 9, 12],
            "snowfall_mm": [60.0] * 4,
            "qpf_mm": [6.0] * 4,
        }
    )
    out_gefs = align_accumulation_to_6h(df_3h, native_step_hours=3)
    assert out_gefs["qpf_mm"].tolist() == pytest.approx([12.0, 12.0])


def test_handoff_weight_and_stitch_preserves_member_spread() -> None:
    w = handoff_weight(np.array([12, 36, 48, 60, 120]))
    assert w[0] == pytest.approx(1.0)
    assert w[1] == pytest.approx(1.0)
    assert w[2] == pytest.approx(0.5)
    assert w[3] == pytest.approx(0.0)
    assert w[4] == pytest.approx(0.0)

    init = pd.Timestamp("2026-12-23T00:00:00Z")
    reg = pd.DataFrame(
        [
            {
                "resort_slug": "alta-ski-area",
                "region": "wasatch",
                "init_time_utc": init,
                "lead_hours": lh,
                "member_id": m,
                "snowfall_mm": 100.0 + 10.0 * m,
                "qpf_mm": 10.0,
                "slr": 12.0,
                "tw2m_c": -8.0,
                "snow_level_m": 1500.0,
                "wind_gust_mps": 8.0,
            }
            for lh in (24, 48)
            for m in range(5)
        ]
    )
    glb = pd.DataFrame(
        [
            {
                "resort_slug": "alta-ski-area",
                "region": "wasatch",
                "init_time_utc": init,
                "lead_hours": lh,
                "member_id": m,
                "snowfall_mm": 40.0 + 15.0 * m,
                "qpf_mm": 8.0,
                "slr": 10.0,
                "tw2m_c": -6.0,
                "snow_level_m": 1600.0,
                "wind_gust_mps": 9.0,
            }
            for lh in (24, 48, 72)
            for m in range(10)
        ]
    )
    stitched = stitch_ensembles(reg, glb, n_target_members=11)
    assert set(stitched["lead_hours"]) == {24, 48, 72}
    # At 48h handoff, distribution is 50/50 blend and preserves spread (std > 0)
    s48 = stitched[stitched["lead_hours"] == 48]["snowfall_mm"].to_numpy()
    assert len(s48) == 11
    assert np.std(s48) > 15.0
    assert s48[0] < s48[-1]


def test_emos_calibrator_fixes_bias_and_underdispersion() -> None:
    rng = np.random.default_rng(11)
    n, m = 250, 15
    truth = np.maximum(rng.normal(150.0, 55.0, size=n), 0.0)
    # Biased low (-35 mm) and strongly underdispersed (sigma = 10 mm vs 55 mm truth)
    raw_ens = np.maximum(
        (truth - 35.0)[:, None] + rng.normal(0.0, 10.0, size=(n, m)),
        0.0,
    )
    cal = EMOSCalibrator()
    report = cal.fit_and_verify(raw_ens, truth, rng_seed=11)
    assert report["calibrated_crps"] < report["raw_crps"] * 0.75
    assert abs(report["calibrated_underdispersion"] - 1.0) < abs(
        report["raw_underdispersion"] - 1.0
    )


def test_downscale_elevation_profile_splits_rain_snow_line() -> None:
    cat = load_pilot_catalog()
    stowe = cat.resorts_by_slug["stowe-mountain-resort"]  # base 1311 ft, summit 3647 ft
    # Mid elevation ~2479 ft (~755 m) right near freezing (+0.5 C): base is rain, summit is snow!
    members_qpf = np.linspace(15.0, 25.0, 11)
    members_slr = np.full(11, 10.0)
    members_snow = members_qpf * 0.5 * members_slr

    prof = downscale_elevation_profile(
        stowe,
        members_snow,
        members_qpf,
        members_slr,
        tw_ref_c=0.5,
        ref_elev_m=stowe.mid_ft * 0.3048,
        snow_level_m=750.0,
        wind_gust_mps=14.0,
    )
    base = prof["bands"]["base"]
    summit = prof["bands"]["summit"]
    assert summit["p50_in"] > base["p50_in"] + 3.0
    assert summit["precip_type"] == "snow"
    assert base["precip_type"] in ("rain", "mix")
    assert base["p10_in"] <= base["p50_in"] <= base["p90_in"]
    assert summit["p10_in"] <= summit["p50_in"] <= summit["p90_in"]
    assert 0.0 <= summit["prob_6in"] <= 1.0


def test_parse_open_meteo_hourly_handles_ensemble_members() -> None:
    cat = load_pilot_catalog()
    alta = cat.resorts_by_slug["alta-ski-area"]
    init = pd.Timestamp("2026-12-23T00:00:00Z")
    payload = {
        "hourly": {
            "time": ["2026-12-23T01:00", "2026-12-23T02:00"],
            "precipitation_member01": [1.0, 2.0],
            "precipitation_member02": [2.0, 3.0],
            "snowfall_member01": [1.5, 3.0],
            "snowfall_member02": [3.0, 4.5],
            "temperature_2m_member01": [-8.0, -9.0],
            "temperature_2m_member02": [-7.0, -8.0],
        }
    }
    df = parse_open_meteo_hourly(payload, alta, source="ecmwf_ifs025", init_time_utc=init)
    assert len(df) == 4
    assert set(df["member_id"]) == {0, 1}
    assert df[df["member_id"] == 0]["snowfall_mm"].tolist() == pytest.approx([15.0, 30.0])


def test_emos_persistence_and_apply_live_calibration(tmp_path: Path) -> None:
    emos = EMOSCalibrator(a0=2.0, a1=1.2, b0=0.8)
    path = tmp_path / "emos.joblib"
    emos.save(path)
    loaded = EMOSCalibrator.load(path)
    assert loaded.a1 == pytest.approx(1.2)

    init = pd.Timestamp("2026-12-23T00:00:00Z")
    stitched = pd.DataFrame(
        [
            {
                "init_time_utc": init,
                "valid_end_utc": init + pd.Timedelta(hours=lh),
                "lead_hours": lh,
                "resort_slug": "alta-ski-area",
                "region": "wasatch",
                "member_id": m,
                "snowfall_mm": 0.0 if lh == 6 else 10.0 + 2.0 * m,
                "qpf_mm": 0.0 if lh == 6 else 1.5,
                "slr": 12.0,
                "tw2m_c": -8.0,
                "snow_level_m": 1500.0,
                "wind_gust_mps": 8.0,
            }
            for lh in (6, 12)
            for m in range(5)
        ]
    )
    cal_df, flags = apply_live_calibration(
        stitched, terrain_row={"dem_elevation_m": 3000.0}, ml_bundle=None, emos=loaded
    )
    assert flags == {"phase2_ml": False, "phase3_emos": True}
    # Dry 6h bucket remains strictly 0.0 mm; wet 12h bucket gets calibrated upward by a1=1.2
    assert cal_df[cal_df["lead_hours"] == 6]["snowfall_mm"].max() == 0.0
    assert cal_df[cal_df["lead_hours"] == 12]["snowfall_mm"].mean() > stitched[stitched["lead_hours"] == 12]["snowfall_mm"].mean()
