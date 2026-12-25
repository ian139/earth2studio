"""Unit tests for the North America resort catalog and CONUS grid sampling/outputs."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pytest

from snowfall.conus.resorts import build_conus_resort_outputs, sample_grid_at_resorts
from snowfall.nationwide import NAResort, load_na_resorts
from snowfall.regions import NA_REGIONS


def test_load_na_resorts_real_catalog_includes_canada() -> None:
    resorts = load_na_resorts(allow_elevation_fetch=False)
    assert len(resorts) == 391
    assert len({r.slug for r in resorts}) == 391
    assert sum(1 for r in resorts if r.state in {"AB", "BC", "ON", "QC"}) == 54
    for r in resorts:
        assert r.region in {
            "pnw",
            "sierra",
            "wasatch_tetons",
            "colorado_rockies",
            "northern_rockies",
            "northeast",
            "midwest",
            "southeast",
            "canadian_rockies",
            "other",
        }
        assert r.score_region in NA_REGIONS
        assert 0.0 <= r.base_ft < r.mid_ft < r.summit_ft

    by_slug = {r.slug: r for r in resorts}
    whistler = by_slug["whistler-blackcomb"]
    assert (whistler.state, whistler.region, whistler.score_region) == (
        "BC",
        "canadian_rockies",
        "bc_coast",
    )
    calabogie = by_slug["calabogie-peaks"]
    assert (calabogie.state, calabogie.region, calabogie.score_region) == (
        "ON",
        "other",
        "ontario",
    )
    powder_king = by_slug["powder-king"]
    assert (powder_king.region, powder_king.score_region) == ("other", "bc_coast")
    quebec_corridor = by_slug["mont-orford"]
    assert (quebec_corridor.state, quebec_corridor.region, quebec_corridor.score_region) == (
        "QC",
        "northeast",
        "quebec",
    )
    # The 7 resorts without scraped elevation stats get ordered backfill/fallback values.
    woodbury = by_slug["woodbury-ski-area"]
    assert 0.0 <= woodbury.base_ft < woodbury.mid_ft < woodbury.summit_ft


def test_load_na_resorts_synthetic_json_and_fallback(tmp_path: Path) -> None:
    resorts_file = tmp_path / "resorts.json"
    resorts_file.write_text(
        json.dumps(
            [
                # Pilot resort: should merge catalog_na name and elevations
                {"id": "alta-ski-area", "lat": 40.5736, "lon": -111.6358, "region": "UT"},
                # Synthetic non-pilot resorts use fallback titles / elevations
                {"id": "test-baker", "lat": 48.857, "lon": -121.665, "region": "WA"},
                {"id": "test-heavenly", "lat": 38.935, "lon": -119.940, "region": "CA"},
                {"id": "test-vail", "lat": 39.640, "lon": -106.374, "region": "CO"},
                {"id": "test-big-sky", "lat": 45.285, "lon": -111.401, "region": "MT"},
                {"id": "test-sugarloaf", "lat": 45.031, "lon": -70.313, "region": "ME"},
                {"id": "test-lutsen", "lat": 47.663, "lon": -90.713, "region": "MN"},
                {"id": "test-snowshoe", "lat": 38.412, "lon": -79.994, "region": "WV"},
                # Canadian resorts are included in their map corridors
                {"id": "whistler-blackcomb", "lat": 50.116, "lon": -122.957, "region": "BC"},
                {"id": "lake-louise", "lat": 51.453, "lon": -116.131, "region": "AB"},
                {"id": "test-quebec", "lat": 45.6, "lon": -75.85, "region": "QC"},
                {"id": "test-ontario", "lat": 45.27, "lon": -76.78, "region": "ON"},
                # Unsupported / out-of-coverage state is excluded
                {"id": "alyeska-resort", "lat": 60.970, "lon": -149.098, "region": "AK"},
            ]
        ),
        encoding="utf-8",
    )

    loaded = load_na_resorts(resorts_file, allow_elevation_fetch=False)
    by_slug = {r.slug: r for r in loaded}
    assert "alyeska-resort" not in by_slug
    assert len(loaded) == 12

    alta = by_slug["alta-ski-area"]
    assert alta.is_pilot is True
    assert alta.name == "Alta Ski Area"
    assert alta.region == "wasatch_tetons"
    assert alta.score_region == "wasatch"
    assert alta.base_ft == 8538.0
    assert alta.summit_ft == 10553.0

    baker = by_slug["test-baker"]
    assert baker.is_pilot is False
    assert baker.name == "Test Baker"
    assert baker.region == "pnw"
    assert baker.score_region == "pacific_northwest"
    assert by_slug["test-heavenly"].region == "sierra"
    assert by_slug["test-vail"].region == "colorado_rockies"
    assert by_slug["test-big-sky"].region == "northern_rockies"
    assert by_slug["test-sugarloaf"].region == "northeast"
    assert by_slug["test-lutsen"].region == "midwest"
    assert by_slug["test-snowshoe"].region == "southeast"

    assert by_slug["whistler-blackcomb"].region == "canadian_rockies"
    assert by_slug["whistler-blackcomb"].score_region == "bc_coast"
    assert by_slug["lake-louise"].region == "canadian_rockies"
    assert by_slug["lake-louise"].score_region == "canadian_rockies"
    assert by_slug["test-quebec"].region == "northeast"
    assert by_slug["test-quebec"].score_region == "quebec"
    assert by_slug["test-ontario"].region == "other"
    assert by_slug["test-ontario"].score_region == "ontario"


def test_load_na_resorts_fallback_when_missing(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.json"
    resorts = load_na_resorts(missing_path)
    assert len(resorts) == 24
    assert all(r.is_pilot for r in resorts)
    assert {r.state for r in resorts} == {"UT", "VT"}
    assert {r.region for r in resorts} == {"wasatch_tetons", "northeast"}
    assert {r.score_region for r in resorts} == {"wasatch", "green_mountains"}


def test_sample_grid_at_resorts_bilinear_linear_ramp() -> None:
    # Bounds: [[lat_min, lon_min], [lat_max, lon_max]]
    bounds = [[40.0, -110.0], [44.0, -106.0]]
    h, w, t_len = 5, 5, 3
    lats_north_to_south = np.linspace(44.0, 40.0, h, dtype=np.float32)
    lons_west_to_east = np.linspace(-110.0, -106.0, w, dtype=np.float32)
    lat_grid, lon_grid = np.meshgrid(lats_north_to_south, lons_west_to_east, indexing="ij")

    # Exact linear plane per timestep: f(t, lat, lon) = 10*t + 2*(lat - 40) + 3*(lon + 110)
    field = np.stack(
        [10.0 * t + 2.0 * (lat_grid - 40.0) + 3.0 * (lon_grid + 110.0) for t in range(t_len)],
        axis=0,
    ).astype(np.float32)

    resorts = [
        NAResort("p0", "P0", "CO", "colorado_rockies", "colorado_rockies", 40.0, -110.0, 8000, 9500, 11000),
        NAResort("p1", "P1", "CO", "colorado_rockies", "colorado_rockies", 44.0, -106.0, 8000, 9500, 11000),
        NAResort("p2", "P2", "CO", "colorado_rockies", "colorado_rockies", 41.3, -108.7, 8000, 9500, 11000),
        NAResort("p3", "P3", "CO", "colorado_rockies", "colorado_rockies", 43.25, -106.4, 8000, 9500, 11000),
    ]

    t0 = time.perf_counter()
    sampled = sample_grid_at_resorts(bounds, field, resorts)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0
    assert sampled.shape == (t_len, len(resorts))
    assert sampled.dtype == np.float32

    for t in range(t_len):
        for i, r in enumerate(resorts):
            expected = 10.0 * t + 2.0 * (r.lat - 40.0) + 3.0 * (r.lon + 110.0)
            np.testing.assert_allclose(sampled[t, i], expected, atol=1e-4)


def test_build_conus_resort_outputs_300_resorts(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n_resorts = 300
    regions = ("pnw", "sierra", "wasatch_tetons", "colorado_rockies", "northern_rockies", "northeast")
    resorts = [
        NAResort(
            slug=f"resort-{i:03d}",
            name=f"Resort {i:03d}",
            state="UT" if regions[i % len(regions)] == "wasatch_tetons" else "CO",
            region=regions[i % len(regions)],
            score_region="wasatch" if regions[i % len(regions)] == "wasatch_tetons" else "colorado_rockies",
            lat=38.0 + (i % 10) * 0.5,
            lon=-115.0 + (i // 10) * 0.4,
            base_ft=6500.0,
            mid_ft=8000.0,
            summit_ft=9500.0,
            is_pilot=False,
        )
        for i in range(n_resorts)
    ]

    lead_hours = [6, 12, 24, 48, 72, 120, 168, 240, 264]
    valid_times = [f"2026-12-24T{lh % 24:02d}:00:00Z" for lh in lead_hours]
    t_len = len(lead_hours)

    def _make_grid(h: int, w: int, base_snow: float) -> dict[str, np.ndarray]:
        p50 = np.full((t_len, h, w), base_snow, dtype=np.float32) + rng.uniform(0.0, 1.5, (t_len, h, w)).astype(np.float32)
        return {
            "snow_main_in": p50 * 1.2,
            "snow_p50_in": p50,
            "qpf_in": p50 / 12.0,
            "snow_level_ft": np.full((t_len, h, w), 7500.0, dtype=np.float32),
            "slr": np.full((t_len, h, w), 12.0, dtype=np.float32),
            "ptype": np.full((t_len, h, w), 255.0, dtype=np.float32),
            "gust_mph": np.full((t_len, h, w), 22.0, dtype=np.float32),
        }

    grids = {
        "conus": {"bounds": [[24.0, -125.5], [50.0, -66.5]], "fields": _make_grid(16, 24, 1.0)},
        "wasatch_tetons": {"bounds": [[39.0, -113.0], [44.0, -109.0]], "fields": _make_grid(16, 16, 2.5)},
    }

    out_dir = tmp_path / "cycle"
    stats = build_conus_resort_outputs(
        conus_grids_dict=grids,
        lead_hours=lead_hours,
        valid_times_utc=valid_times,
        init_time_utc="2026-12-24T00:00:00Z",
        resorts=resorts,
        out_cycle_dir=out_dir,
        generated_at_utc="2026-12-24T01:00:00Z",
    )

    assert stats["resort_count"] == n_resorts
    summary_path = out_dir / "summary.json"
    assert summary_path.exists()
    raw_summary_bytes = summary_path.read_bytes()
    assert len(raw_summary_bytes) < 150 * 1024

    summary = json.loads(raw_summary_bytes)
    assert len(summary) == n_resorts
    for row in summary:
        for win in ("24h", "72h", "7d", "11d"):
            t = row["totals"][win]
            assert 0.0 <= t["p10"] <= t["p50"] <= t["p90"]
        assert row["totals"]["24h"]["p50"] <= row["totals"]["72h"]["p50"] <= row["totals"]["7d"]["p50"] <= row["totals"]["11d"]["p50"]
        # The slider's running total must agree with the published windows.
        assert len(row["mid_p50_cum"]) == t_len
        for win, end in (("24h", 24), ("72h", 72), ("7d", 168), ("11d", 264)):
            frame = max(i for i, lead in enumerate(lead_hours) if lead <= end)
            assert row["mid_p50_cum"][frame] == pytest.approx(row["totals"][win]["p50"], abs=0.011)

    resorts_dir = out_dir / "resorts"
    assert len(list(resorts_dir.glob("*.json"))) == n_resorts

    # Out-of-bounds wasatch_tetons resort falls back to conus; in-bounds uses corridor.
    oob_detail = json.loads((resorts_dir / "resort-002.json").read_text(encoding="utf-8"))
    assert oob_detail["resort"]["grid_id"] == "conus"
    sample_detail = json.loads((resorts_dir / "resort-062.json").read_text(encoding="utf-8"))
    assert sample_detail["resort"]["grid_id"] == "wasatch_tetons"
    assert sample_detail["resort"]["score_region"] == "wasatch"
    assert sample_detail["init_time_utc"] == "2026-12-24T00:00:00Z"
    assert sample_detail["generated_at_utc"] == "2026-12-24T01:00:00Z"
    assert len(sample_detail["steps"]) == t_len
    # The published windows are the running totals at their last step, and those never fall.
    windows = {24: "24h", 72: "72h", 168: "7d", 264: "11d"}
    for band in ("base", "mid", "summit"):
        expected = low = high = 0.0
        for step in sample_detail["steps"]:
            b = step[band]
            expected += b["p50_in"]
            assert low <= b["cum_p10_in"] <= expected + 0.05
            assert b["cum_p90_in"] >= max(high, expected - 0.05)
            low, high = b["cum_p10_in"], b["cum_p90_in"]
            if step["lead_hours"] in windows:
                w = sample_detail["windows"][windows[step["lead_hours"]]][band]
                assert (w["p10_in"], w["p90_in"]) == (low, high)

    for win in ("24h", "72h", "7d", "11d"):
        for band in ("base", "mid", "summit"):
            w = sample_detail["windows"][win][band]
            assert "prob_6in" in w
            assert 0.0 <= w["prob_6in"] <= 1.0
            side = w["p90_in"] - w["p50_in"] if w["p50_in"] < 6 else w["p50_in"] - w["p10_in"]
            sigma = max(0.25, side / 1.28155)
            expected_prob = round(1.0 - 0.5 * (1.0 + math.erf(((6.0 - w["p50_in"]) / sigma) / math.sqrt(2.0))), 3)
            assert w["prob_6in"] == pytest.approx(expected_prob, abs=0.005)


def test_build_conus_resort_outputs_raises_outside_all_grids(tmp_path: Path) -> None:
    resorts = [
        NAResort("too-far-north", "Too Far North", "BC", "other", "bc_coast", 60.0, -120.0, 3000, 4000, 5000),
    ]
    grid = {
        "snow_main_in": np.ones((1, 2, 2), dtype=np.float32),
        "snow_p50_in": np.ones((1, 2, 2), dtype=np.float32),
        "qpf_in": np.ones((1, 2, 2), dtype=np.float32),
        "snow_level_ft": np.full((1, 2, 2), 5000.0, dtype=np.float32),
        "slr": np.full((1, 2, 2), 10.0, dtype=np.float32),
        "ptype": np.full((1, 2, 2), 255.0, dtype=np.float32),
        "gust_mph": np.full((1, 2, 2), 15.0, dtype=np.float32),
    }
    with pytest.raises(ValueError, match="No covering grid"):
        build_conus_resort_outputs(
            conus_grids_dict={"conus": {"bounds": [[24.0, -125.5], [50.0, -66.5]], "fields": grid}},
            lead_hours=[6],
            valid_times_utc=["2026-12-24T06:00:00Z"],
            init_time_utc="2026-12-24T00:00:00Z",
            resorts=resorts,
            out_cycle_dir=tmp_path / "out",
            generated_at_utc="2026-12-24T01:00:00Z",
        )


def test_sample_grid_nearest_preserves_categorical_ptype() -> None:
    bounds = [[40.0, -110.0], [42.0, -108.0]]
    grid = np.array([[[0.0, 85.0], [170.0, 255.0]]], dtype=np.float32)
    resorts = [
        NAResort("r0", "R0", "CO", "colorado_rockies", "colorado_rockies", 41.9, -109.9, 8000, 9000, 10000),
        NAResort("r1", "R1", "CO", "colorado_rockies", "colorado_rockies", 41.2, -108.8, 8000, 9000, 10000),
        NAResort("r2", "R2", "CO", "colorado_rockies", "colorado_rockies", 40.7, -109.4, 8000, 9000, 10000),
        NAResort("r3", "R3", "CO", "colorado_rockies", "colorado_rockies", 40.1, -108.1, 8000, 9000, 10000),
    ]
    sampled = sample_grid_at_resorts(bounds, grid, resorts, method="nearest")
    assert sampled.shape == (1, 4)
    assert set(sampled[0].tolist()).issubset({0.0, 85.0, 170.0, 255.0})
    np.testing.assert_array_equal(sampled[0], np.array([0.0, 85.0, 170.0, 255.0], dtype=np.float32))


def test_snow_level_zero_and_nan_serialization(tmp_path: Path) -> None:
    resorts = [
        NAResort("sl-zero", "SL Zero", "CO", "colorado_rockies", "colorado_rockies", 40.5, -109.5, 6000, 7500, 9000),
        NAResort("sl-nan", "SL NaN", "CO", "colorado_rockies", "colorado_rockies", 41.5, -108.5, 6000, 7500, 9000),
    ]
    sl_grid = np.array(
        [
            [[np.nan, np.nan], [0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    grids = {
        "conus": {
            "bounds": [[40.0, -110.0], [42.0, -108.0]],
            "fields": {
                "snow_main_in": np.full((1, 2, 2), 2.0, dtype=np.float32),
                "snow_p50_in": np.full((1, 2, 2), 2.0, dtype=np.float32),
                "qpf_in": np.full((1, 2, 2), 0.2, dtype=np.float32),
                "snow_level_ft": sl_grid,
                "slr": np.full((1, 2, 2), 10.0, dtype=np.float32),
                "ptype": np.full((1, 2, 2), 255.0, dtype=np.float32),
                "gust_mph": np.full((1, 2, 2), 15.0, dtype=np.float32),
            },
        }
    }
    # Force exact corners via a 2-resort grid with sl-zero at south and sl-nan at north
    sl_grid_clean = np.array(
        [
            [[np.nan, np.nan], [np.nan, np.nan]],
        ],
        dtype=np.float32,
    )
    out_zero = tmp_path / "zero"
    grids_zero = {
        "conus": {
            "bounds": [[40.0, -110.0], [42.0, -108.0]],
            "fields": {**grids["conus"]["fields"], "snow_level_ft": np.zeros((1, 2, 2), dtype=np.float32)},
        }
    }
    build_conus_resort_outputs(
        grids_zero,
        [6],
        ["2026-12-24T06:00:00Z"],
        "2026-12-24T00:00:00Z",
        [resorts[0]],
        out_zero,
        generated_at_utc="2026-12-24T01:00:00Z",
    )
    summary_zero = json.loads((out_zero / "summary.json").read_text(encoding="utf-8"))
    detail_zero = json.loads((out_zero / "resorts" / "sl-zero.json").read_text(encoding="utf-8"))
    assert summary_zero[0]["snow_level_ft"] == 0
    assert detail_zero["steps"][0]["snow_level_ft"] == 0

    out_nan = tmp_path / "nan"
    grids_nan = {
        "conus": {
            "bounds": [[40.0, -110.0], [42.0, -108.0]],
            "fields": {**grids["conus"]["fields"], "snow_level_ft": sl_grid_clean},
        }
    }
    build_conus_resort_outputs(
        grids_nan,
        [6],
        ["2026-12-24T06:00:00Z"],
        "2026-12-24T00:00:00Z",
        [resorts[1]],
        out_nan,
        generated_at_utc="2026-12-24T01:00:00Z",
    )
    summary_nan = json.loads((out_nan / "summary.json").read_text(encoding="utf-8"))
    detail_nan = json.loads((out_nan / "resorts" / "sl-nan.json").read_text(encoding="utf-8"))
    assert summary_nan[0]["snow_level_ft"] is None
    assert detail_nan["steps"][0]["snow_level_ft"] is None
