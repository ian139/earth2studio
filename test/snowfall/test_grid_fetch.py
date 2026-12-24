"""Unit tests for direct NOAA GRIB2 byte-range fetching and grid sampling."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from snowfall.catalog import PilotResort
from snowfall.ensemble.calibrate import EMOSCalibrator
from snowfall.ensemble.grid_fetch import (
    GEFS_MODEL_KEY,
    HRRR_MODEL_KEY,
    NBM_MODEL_KEY,
    _build_model_frame,
    apply_nbm_anchor,
    build_grid_sampler,
    build_payloads_from_grids,
    compute_cycle_age_hours,
    discover_latest_cycle,
    gefs_member_names,
    parse_grib_idx,
    select_gefs_entries,
    select_hrrr_entries,
    select_nbm_entries,
    write_grid_payloads,
)


def _make_resort(slug: str, region: str, lat: float, lon: float, base_ft: float = 7000.0, summit_ft: float = 10000.0) -> PilotResort:
    return PilotResort(slug=slug, name=slug.replace("-", " ").title(), region=region, lat=lat, lon=lon, base_ft=base_ft, summit_ft=summit_ft)


def test_parse_grib_idx_computes_byte_ranges() -> None:
    idx_text = "\n".join(
        [
            "1:0:d=2026122300:APCP:surface:0-6 hour acc fcst:",
            "2:1024:d=2026122300:ASNOW:surface:0-6 hour acc fcst:",
            "3:2500:d=2026122300:TMP:2 m above ground:6 hour fcst:",
            "4:4096:d=2026122300:RH:2 m above ground:6 hour fcst:",
            "",
        ]
    )
    entries = parse_grib_idx(idx_text)
    assert len(entries) == 4
    assert (entries[0].start_byte, entries[0].end_byte) == (0, 1023)
    assert (entries[1].start_byte, entries[1].end_byte) == (1024, 2499)
    assert (entries[2].start_byte, entries[2].end_byte) == (2500, 4095)
    assert (entries[3].start_byte, entries[3].end_byte) == (4096, None)
    assert entries[0].var == "APCP"
    assert entries[2].level == "2 m above ground"


def test_idx_selectors_prefer_exact_fields_and_skip_probs() -> None:
    nbm_idx = "\n".join(
        [
            "1:0:d=2026122300:APCP:surface:6-12 hour acc fcst:prob >0.254:",
            "2:500:d=2026122300:APCP:surface:6-12 hour acc fcst:",
            "3:1000:d=2026122300:ASNOW:surface:6-12 hour acc fcst:",
            "4:1500:d=2026122300:TMP:2 m above ground:12 hour fcst:",
            "5:2000:d=2026122300:RH:2 m above ground:12 hour fcst:",
            "6:2500:d=2026122300:GUST:surface:12 hour fcst:",
            "7:3000:d=2026122300:SNOWLVL:0 m above mean sea level:12 hour fcst:",
        ]
    )
    nbm_sel = select_nbm_entries(parse_grib_idx(nbm_idx), lead_hour=12)
    assert set(nbm_sel.keys()) == {"qpf", "snow", "t2m", "rh2m", "gust", "snowlvl"}
    assert nbm_sel["qpf"].msg_num == 2  # skipped probability message 1

    hrrr_idx = "\n".join(
        [
            "1:0:d=2026122300:APCP:surface:11-12 hour acc fcst:",
            "2:500:d=2026122300:APCP:surface:0-12 hour acc fcst:",
            "3:1000:d=2026122300:ASNOW:surface:0-12 hour acc fcst:",
            "4:1500:d=2026122300:TMP:2 m above ground:12 hour fcst:",
            "5:2000:d=2026122300:RH:2 m above ground:12 hour fcst:",
            "6:2500:d=2026122300:GUST:surface:12 hour fcst:",
        ]
    )
    hrrr_sel = select_hrrr_entries(parse_grib_idx(hrrr_idx), lead_hour=12)
    assert set(hrrr_sel.keys()) == {"qpf", "snow", "t2m", "rh2m", "gust"}
    assert hrrr_sel["qpf"].msg_num == 2  # prefers cumulative 0-12h

    gefs_idx = "\n".join(
        [
            "1:0:d=2026122300:APCP:surface:6-12 hour acc fcst:",
            "2:500:d=2026122300:TMP:2 m above ground:12 hour fcst:",
            "3:1000:d=2026122300:RH:2 m above ground:12 hour fcst:",
            "4:1500:d=2026122300:WEASD:surface:12 hour fcst:",
        ]
    )
    gefs_sel = select_gefs_entries(parse_grib_idx(gefs_idx), lead_hour=12)
    assert set(gefs_sel.keys()) == {"qpf", "t2m", "rh2m", "weasd"}
    assert gefs_member_names(11) == ["c00", *(f"p{i:02d}" for i in range(1, 11))]


def test_regular_grid_sampler_bilinear_and_lon_wrap() -> None:
    lats_1d = np.arange(90.0, -90.5, -0.5)
    lons_1d = np.arange(0.0, 360.0, 0.5)
    lons_2d, lats_2d = np.meshgrid(lons_1d, lats_1d)
    field = lats_2d * 2.0 + lons_2d * 0.1

    sampler = build_grid_sampler(
        lats_2d,
        lons_2d,
        target_lats=[40.25, 44.5],
        target_lons=[-111.75, -72.5],  # west longitudes mapped to 0..360
    )
    assert sampler.mode == "regular"
    assert np.all(sampler.in_domain)

    sampled = sampler.sample(field)
    expected_0 = 40.25 * 2.0 + (360.0 - 111.75) * 0.1
    expected_1 = 44.5 * 2.0 + (360.0 - 72.5) * 0.1
    assert sampled[0] == pytest.approx(expected_0, abs=1e-6)
    assert sampled[1] == pytest.approx(expected_1, abs=1e-6)


def test_projected_grid_sampler_masks_out_of_domain_and_masked_values() -> None:
    # Small CONUS-like synthetic curvilinear grid around Utah/Colorado
    y = np.linspace(37.0, 43.0, 40)
    x = np.linspace(-114.0, -106.0, 40)
    lon2d, lat2d = np.meshgrid(x, y)
    # Introduce slight curvature so it uses cKDTree path
    lat2d = lat2d + 0.02 * (lon2d + 110.0) ** 2
    values = np.ma.array(lat2d + 10.0, mask=np.zeros_like(lat2d, dtype=bool))
    values.mask[0, 0] = True

    sampler = build_grid_sampler(
        lat2d,
        lon2d,
        target_lats=[40.588, 55.0],  # Alta UT (in-domain), northern BC (out-of-domain)
        target_lons=[-111.638, -120.0],
        max_dist_km=25.0,
    )
    assert sampler.mode == "kdtree"
    assert list(sampler.in_domain) == [True, False]

    sampled = sampler.sample(values)
    assert np.isfinite(sampled[0])
    assert np.isnan(sampled[1])


def test_discover_latest_cycle_steps_back_and_computes_real_age() -> None:
    now_utc = pd.Timestamp("2026-12-23T14:30:00Z")
    expected_cycle = pd.Timestamp("2026-12-23T06:00:00Z")

    def handler(request: httpx.Request) -> httpx.Response:
        if "20261223/12" in str(request.url):
            return httpx.Response(404)
        if "20261223/06" in str(request.url):
            return httpx.Response(200)
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        disc = discover_latest_cycle(
            client,
            lambda c: f"https://example.com/blend.{c.strftime('%Y%m%d')}/{c.strftime('%H')}/f006",
            now_utc=now_utc,
        )
    assert disc is not None
    cyc, age_h = disc
    assert cyc == expected_cycle
    assert age_h == pytest.approx(8.5, abs=1e-6)
    assert compute_cycle_age_hours(cyc, now_utc) == pytest.approx(8.5, abs=1e-6)


def test_apply_nbm_anchor_scales_within_guard_and_handles_outlier() -> None:
    init_ts = pd.Timestamp("2026-12-23T06:00:00Z")
    glb_rows = []
    for m, (q, s) in enumerate([(2.0, 20.0), (4.0, 40.0), (6.0, 60.0)]):
        glb_rows.append(
            {
                "init_time_utc": init_ts,
                "valid_end_utc": init_ts + pd.Timedelta(hours=24),
                "lead_hours": 24,
                "resort_slug": "alta-ski-area",
                "region": "wasatch",
                "source": GEFS_MODEL_KEY,
                "member_id": m,
                "qpf_mm": q,
                "snowfall_mm": s,
                "tw2m_c": -6.0,
                "snow_level_m": 1800.0,
                "wind_gust_mps": 8.0,
                "slr": 10.0,
            }
        )
    glb_df = pd.DataFrame(glb_rows)
    nbm_df = pd.DataFrame(
        [
            {
                "lead_hours": 24,
                "qpf_mm": 12.0,  # target = 0.75*12 + 0.25*4 = 10.0; ratio=2.5 <= 5.0
                "snowfall_mm": 120.0,
                "snow_level_m": 1500.0,
                "slr": 12.0,
            }
        ]
    )
    anchored = apply_nbm_anchor(glb_df, nbm_df, nbm_weight=0.75, max_scale_ratio=5.0)
    assert np.median(anchored["qpf_mm"]) == pytest.approx(10.0, abs=1e-6)
    assert np.median(anchored["snowfall_mm"]) == pytest.approx(120.0 * 0.75 + 40.0 * 0.25, abs=1e-6)
    assert np.allclose(anchored["snow_level_m"], 1500.0)
    # Outlier case (target/med > 5.0) still produces realistic ordered spread around target_med
    nbm_outlier = nbm_df.copy()
    nbm_outlier["qpf_mm"] = 100.0  # target=76, ratio=19 > 5
    anchored_out = apply_nbm_anchor(glb_df, nbm_outlier, nbm_weight=0.75, max_scale_ratio=5.0)
    vals = np.sort(anchored_out["qpf_mm"].to_numpy())
    assert vals[0] == pytest.approx(76.0 * 0.65, abs=1e-6)
    assert vals[-1] == pytest.approx(76.0 * 1.35, abs=1e-6)


def test_build_and_write_payloads_marks_pilot_calibrated_and_others_uncalibrated(tmp_path: Path) -> None:
    init_ts = pd.Timestamp("2026-12-23T06:00:00Z")
    alta = _make_resort("alta-ski-area", "wasatch", 40.588, -111.638, 8530.0, 11068.0)
    whistler = _make_resort("whistler-blackcomb", "coast_bc", 50.116, -122.957, 2214.0, 7494.0)
    resorts = [alta, whistler]

    step_data = {
        6: {
            "qpf": np.array([5.0, 8.0]),
            "snow": np.array([60.0, 80.0]),
            "t2m": np.array([-6.0, -3.0]),
            "rh2m": np.array([90.0, 92.0]),
            "gust": np.array([9.0, 11.0]),
            "snowlvl": np.array([1500.0, 1400.0]),
        },
        12: {
            "qpf": np.array([10.0, 14.0]),
            "snow": np.array([120.0, 140.0]),
            "t2m": np.array([-7.0, -4.0]),
            "rh2m": np.array([91.0, 90.0]),
            "gust": np.array([10.0, 12.0]),
            "snowlvl": np.array([1400.0, 1300.0]),
        },
    }
    cums = {6: {"qpf": False, "snow": False}, 12: {"qpf": True, "snow": True}}

    nbm_6h = _build_model_frame(resorts, step_data, cums, source=NBM_MODEL_KEY, init_time_utc=init_ts)
    reg_6h = _build_model_frame(resorts, step_data, cums, source=HRRR_MODEL_KEY, init_time_utc=init_ts)
    glb_6h = pd.concat(
        [
            _build_model_frame(resorts, step_data, cums, source=GEFS_MODEL_KEY, init_time_utc=init_ts, member_id=m)
            for m in range(3)
        ],
        ignore_index=True,
    )
    # Cumulative differencing check: lead 12 QPF should be 10 - 5 = 5 for Alta
    assert float(nbm_6h[(nbm_6h["resort_slug"] == "alta-ski-area") & (nbm_6h["lead_hours"] == 12)]["qpf_mm"].iloc[0]) == pytest.approx(5.0)

    feed_ages = {NBM_MODEL_KEY: 2.0, HRRR_MODEL_KEY: 1.5, GEFS_MODEL_KEY: 3.0}
    payloads = build_payloads_from_grids(
        resorts,
        reg_6h,
        nbm_6h,
        glb_6h,
        feed_ages,
        init_ts,
        emos=EMOSCalibrator(),
    )
    assert payloads["alta-ski-area"]["metadata"]["calibration_applied"] == {
        "phase2_ml": False,
        "phase3_emos": True,
    }
    assert payloads["whistler-blackcomb"]["metadata"]["calibration_applied"] == {
        "phase2_ml": False,
        "phase3_emos": False,
    }

    written = write_grid_payloads(tmp_path / "out", payloads, init_time_utc=init_ts)
    assert (tmp_path / "out" / "manifest.json").exists()
    assert (tmp_path / "out" / "resorts" / "alta-ski-area.json").exists()
    assert (tmp_path / "out" / "resorts" / "whistler-blackcomb.json").exists()
    assert len(written) == 3

    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["resorts"] == ["alta-ski-area", "whistler-blackcomb"]
    assert manifest["degraded_resorts"] == []
