"""Unit tests for nationwide US resort catalog and CONUS grid sampling/outputs."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from snowfall.conus.resorts import build_conus_resort_outputs, sample_grid_at_resorts
from snowfall.nationwide import USResort, load_us_resorts


def test_load_us_resorts_synthetic_json(tmp_path: Path) -> None:
    resorts_file = tmp_path / "resorts.json"
    resorts_file.write_text(
        json.dumps(
            [
                # Pilot resort: should merge accurate name and elevations
                {"id": "alta-ski-area", "lat": 40.5736, "lon": -111.6358, "region": "UT"},
                # Non-pilot CONUS resorts
                {"id": "mt-baker-ski-area", "lat": 48.857, "lon": -121.665, "region": "WA"},
                {"id": "heavenly-mountain", "lat": 38.935, "lon": -119.940, "region": "CA"},
                {"id": "vail-mountain", "lat": 39.640, "lon": -106.374, "region": "CO"},
                {"id": "big-sky-resort", "lat": 45.285, "lon": -111.401, "region": "MT"},
                {"id": "sugarloaf", "lat": 45.031, "lon": -70.313, "region": "ME"},
                {"id": "lutsen-mountains", "lat": 47.663, "lon": -90.713, "region": "MN"},
                {"id": "snowshoe-mountain", "lat": 38.412, "lon": -79.994, "region": "WV"},
                # Canadian resorts: always excluded
                {"id": "whistler-blackcomb", "lat": 50.116, "lon": -122.957, "region": "BC"},
                {"id": "lake-louise", "lat": 51.453, "lon": -116.131, "region": "AB"},
                # Alaska resort: excluded when conus_only=True, kept when False
                {"id": "alyeska-resort", "lat": 60.970, "lon": -149.098, "region": "AK"},
            ]
        ),
        encoding="utf-8",
    )

    conus = load_us_resorts(resorts_file, conus_only=True)
    by_slug = {r.slug: r for r in conus}
    assert "whistler-blackcomb" not in by_slug
    assert "lake-louise" not in by_slug
    assert "alyeska-resort" not in by_slug
    assert len(conus) == 8

    alta = by_slug["alta-ski-area"]
    assert alta.is_pilot is True
    assert alta.name == "Alta Ski Area"
    assert alta.region == "wasatch_tetons"
    assert alta.base_ft == 8538.0
    assert alta.summit_ft == 10553.0

    baker = by_slug["mt-baker-ski-area"]
    assert baker.is_pilot is False
    assert baker.name == "Mt. Baker Ski Area"
    assert baker.region == "pnw"
    assert by_slug["heavenly-mountain"].region == "sierra"
    assert by_slug["vail-mountain"].region == "colorado_rockies"
    assert by_slug["big-sky-resort"].region == "northern_rockies"
    assert by_slug["sugarloaf"].region == "northeast"
    assert by_slug["lutsen-mountains"].region == "midwest"
    assert by_slug["snowshoe-mountain"].region == "southeast"

    with_ak = load_us_resorts(resorts_file, conus_only=False)
    ak_by_slug = {r.slug: r for r in with_ak}
    assert "alyeska-resort" in ak_by_slug
    assert ak_by_slug["alyeska-resort"].region == "alaska"
    assert "whistler-blackcomb" not in ak_by_slug


def test_load_us_resorts_fallback_when_missing(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.json"
    resorts = load_us_resorts(missing_path)
    assert len(resorts) == 24
    assert all(r.is_pilot for r in resorts)
    assert {r.state for r in resorts} == {"UT", "VT"}
    assert {r.region for r in resorts} == {"wasatch_tetons", "northeast"}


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
        USResort("p0", "P0", "CO", "colorado_rockies", 40.0, -110.0, 8000, 9500, 11000),
        USResort("p1", "P1", "CO", "colorado_rockies", 44.0, -106.0, 8000, 9500, 11000),
        USResort("p2", "P2", "CO", "colorado_rockies", 41.3, -108.7, 8000, 9500, 11000),
        USResort("p3", "P3", "CO", "colorado_rockies", 43.25, -106.4, 8000, 9500, 11000),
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
        USResort(
            slug=f"resort-{i:03d}",
            name=f"Resort {i:03d}",
            state="UT" if regions[i % len(regions)] == "wasatch_tetons" else "CO",
            region=regions[i % len(regions)],
            lat=38.0 + (i % 10) * 0.5,
            lon=-115.0 + (i // 10) * 0.4,
            base_ft=6500.0,
            mid_ft=8000.0,
            summit_ft=9500.0,
            is_pilot=False,
        )
        for i in range(n_resorts)
    ]

    lead_hours = [6, 12, 24, 48, 72, 120, 168, 240, 360]
    valid_times = [f"2026-12-24T{lh % 24:02d}:00:00Z" for lh in lead_hours]
    t_len = len(lead_hours)

    def _make_grid(h: int, w: int, base_snow: float) -> dict[str, np.ndarray]:
        p50 = np.full((t_len, h, w), base_snow, dtype=np.float32) + rng.uniform(0.0, 1.5, (t_len, h, w)).astype(np.float32)
        p10 = p50 * 0.6
        p90 = p50 * 1.5
        return {
            "snow_p10_in": p10,
            "snow_p50_in": p50,
            "snow_p90_in": p90,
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
    )

    assert stats["resort_count"] == n_resorts
    summary_path = out_dir / "summary.json"
    assert summary_path.exists()
    raw_summary_bytes = summary_path.read_bytes()
    assert len(raw_summary_bytes) < 150 * 1024

    summary = json.loads(raw_summary_bytes)
    assert len(summary) == n_resorts
    for row in summary:
        for win in ("24h", "72h", "7d", "15d"):
            t = row["totals"][win]
            assert 0.0 <= t["p10"] <= t["p50"] <= t["p90"]
        assert row["totals"]["24h"]["p50"] <= row["totals"]["72h"]["p50"] <= row["totals"]["7d"]["p50"] <= row["totals"]["15d"]["p50"]

    resorts_dir = out_dir / "resorts"
    assert len(list(resorts_dir.glob("*.json"))) == n_resorts

    # Out-of-bounds wasatch_tetons resort falls back to conus; in-bounds uses corridor.
    oob_detail = json.loads((resorts_dir / "resort-002.json").read_text(encoding="utf-8"))
    assert oob_detail["resort"]["grid_id"] == "conus"
    sample_detail = json.loads((resorts_dir / "resort-062.json").read_text(encoding="utf-8"))
    assert sample_detail["resort"]["grid_id"] == "wasatch_tetons"
    assert sample_detail["init_time_utc"] == "2026-12-24T00:00:00Z"
    assert len(sample_detail["steps"]) == t_len
    for step in sample_detail["steps"]:
        for band in ("base", "mid", "summit"):
            b = step[band]
            assert 0.0 <= b["p10_in"] <= b["p50_in"] <= b["p90_in"]

    for row in summary:
        for win in ("24h", "72h", "7d", "15d"):
            t = row["totals"][win]
            assert "prob_6in" in t
            assert 0.0 <= t["prob_6in"] <= 1.0
    for win in ("24h", "72h", "7d", "15d"):
        for band in ("base", "mid", "summit"):
            w = sample_detail["windows"][win][band]
            assert "prob_6in" in w
            assert 0.0 <= w["prob_6in"] <= 1.0
            sigma = max(0.25, (w["p90_in"] - w["p10_in"]) / 2.5631)
            expected_prob = round(1.0 - 0.5 * (1.0 + math.erf(((6.0 - w["p50_in"]) / sigma) / math.sqrt(2.0))), 3)
            assert w["prob_6in"] == expected_prob


def test_sample_grid_nearest_preserves_categorical_ptype() -> None:
    bounds = [[40.0, -110.0], [42.0, -108.0]]
    grid = np.array([[[0.0, 85.0], [170.0, 255.0]]], dtype=np.float32)
    resorts = [
        USResort("r0", "R0", "CO", "colorado_rockies", 41.9, -109.9, 8000, 9000, 10000),
        USResort("r1", "R1", "CO", "colorado_rockies", 41.2, -108.8, 8000, 9000, 10000),
        USResort("r2", "R2", "CO", "colorado_rockies", 40.7, -109.4, 8000, 9000, 10000),
        USResort("r3", "R3", "CO", "colorado_rockies", 40.1, -108.1, 8000, 9000, 10000),
    ]
    sampled = sample_grid_at_resorts(bounds, grid, resorts, method="nearest")
    assert sampled.shape == (1, 4)
    assert set(sampled[0].tolist()).issubset({0.0, 85.0, 170.0, 255.0})
    np.testing.assert_array_equal(sampled[0], np.array([0.0, 85.0, 170.0, 255.0], dtype=np.float32))


def test_snow_level_zero_and_nan_serialization(tmp_path: Path) -> None:
    resorts = [
        USResort("sl-zero", "SL Zero", "CO", "colorado_rockies", 40.5, -109.5, 6000, 7500, 9000),
        USResort("sl-nan", "SL NaN", "CO", "colorado_rockies", 41.5, -108.5, 6000, 7500, 9000),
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
                "snow_p10_in": np.full((1, 2, 2), 1.0, dtype=np.float32),
                "snow_p50_in": np.full((1, 2, 2), 2.0, dtype=np.float32),
                "snow_p90_in": np.full((1, 2, 2), 4.0, dtype=np.float32),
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
    build_conus_resort_outputs(grids_zero, [6], ["2026-12-24T06:00:00Z"], "2026-12-24T00:00:00Z", [resorts[0]], out_zero)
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
    build_conus_resort_outputs(grids_nan, [6], ["2026-12-24T06:00:00Z"], "2026-12-24T00:00:00Z", [resorts[1]], out_nan)
    summary_nan = json.loads((out_nan / "summary.json").read_text(encoding="utf-8"))
    detail_nan = json.loads((out_nan / "resorts" / "sl-nan.json").read_text(encoding="utf-8"))
    assert summary_nan[0]["snow_level_ft"] is None
    assert detail_nan["steps"][0]["snow_level_ft"] is None
