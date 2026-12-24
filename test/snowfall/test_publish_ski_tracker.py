"""Unit tests for standalone ski-tracker Snowfall publisher."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from snowfall.catalog import load_pilot_catalog
from snowfall.serve.publish_ski_tracker import (
    build_compact_bundle,
    build_kv_put_cmd,
    compact_step,
    publish_ski_tracker,
)
from snowfall.ui.dem_grid import REGION_DEM_BOUNDS


def _write_sample_payloads(payloads_dir: Path) -> None:
    resorts_dir = payloads_dir / "resorts"
    resorts_dir.mkdir(parents=True, exist_ok=True)
    cat = load_pilot_catalog()
    alta = cat.resorts_by_slug["alta-ski-area"]
    manifest = {
        "schema_version": "1.0",
        "generated_at_utc": "2026-12-23T06:00:00+00:00",
        "init_time_utc": "2026-12-23T00:00:00+00:00",
        "degraded_resorts": [],
    }
    (payloads_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (payloads_dir / "scorecard.json").write_text(
        json.dumps({"schema_version": "1.0", "rows": []}), encoding="utf-8"
    )
    resort_payload = {
        "schema_version": "1.0",
        "resort_slug": alta.slug,
        "name": alta.name,
        "region": alta.region,
        "init_time_utc": "2026-12-23T00:00:00+00:00",
        "generated_at_utc": "2026-12-23T06:00:00+00:00",
        "metadata": {
            "feed_ages_hours": {"ncep_hrrr_conus": 2.0},
            "stale_feeds": [],
            "degraded": False,
            "n_members": 31,
        },
        "elevations": {"base": {"elevation_ft": alta.base_ft, "totals": {}}},
        "timeline": [
            {
                "valid_end_utc": "2026-12-23T06:00:00+00:00",
                "lead_hours": 6,
                "snow_level_ft": 6500,
                "slr": 12.5,
                "precip_type": "snow",
                "rime_risk": "moderate",
                "wind_gust_mph": 28.0,
                "wind_hold_risk": "low",
                "base": {"p10_in": 1.0, "p50_in": 2.5, "p90_in": 4.0, "precip_type": "snow"},
                "mid": {"p10_in": 1.5, "p50_in": 3.0, "p90_in": 5.0, "precip_type": "snow"},
                "summit": {"p10_in": 2.0, "p50_in": 4.0, "p90_in": 6.5, "precip_type": "mix"},
            }
        ],
    }
    (resorts_dir / f"{alta.slug}.json").write_text(json.dumps(resort_payload), encoding="utf-8")


def test_compact_step_and_bundle_schema(tmp_path: Path) -> None:
    payloads_dir = tmp_path / "payloads"
    _write_sample_payloads(payloads_dir)

    bundle = build_compact_bundle(payloads_dir)
    assert bundle["compact"] is True
    assert len(bundle["resorts"]) == 1
    resort = bundle["resorts"][0]
    assert "timeline" not in resort
    assert len(resort["tl"]) == 1
    row = resort["tl"][0]
    assert len(row) == 19
    assert row == compact_step(
        {
            "lead_hours": 6,
            "snow_level_ft": 6500,
            "slr": 12.5,
            "precip_type": "snow",
            "rime_risk": "moderate",
            "wind_gust_mph": 28.0,
            "wind_hold_risk": "low",
            "base": {"p10_in": 1.0, "p50_in": 2.5, "p90_in": 4.0, "precip_type": "snow"},
            "mid": {"p10_in": 1.5, "p50_in": 3.0, "p90_in": 5.0, "precip_type": "snow"},
            "summit": {"p10_in": 2.0, "p50_in": 4.0, "p90_in": 6.5, "precip_type": "mix"},
        }
    )
    assert row[:7] == [6, 6500, 12.5, 0, 1, 28.0, 0]
    assert row[7:11] == [1.0, 2.5, 4.0, 0]
    assert row[15:19] == [2.0, 4.0, 6.5, 1]


def test_publish_ski_tracker_writes_atomically_and_builds_kv_commands(tmp_path: Path) -> None:
    payloads_dir = tmp_path / "payloads"
    ski_dir = tmp_path / "ski-tracker"
    _write_sample_payloads(payloads_dir)

    # First publish without KV upload
    with patch("snowfall.serve.publish_ski_tracker.subprocess.run") as mock_run:
        written = publish_ski_tracker(
            payloads_dir,
            ski_dir,
            upload_kv=False,
            allow_fetch_dem=False,
        )
        mock_run.assert_not_called()

    expected_keys = {"snowfall:bundle-fast"} | {
        f"snowfall:dem:{region}" for region in REGION_DEM_BOUNDS
    }
    assert set(written) == expected_keys
    assert (ski_dir / "public" / "data" / "snowfall" / "bundle-fast.json").exists()
    for region in REGION_DEM_BOUNDS:
        dem_path = ski_dir / "public" / "data" / "snowfall" / "dem" / f"{region}.json"
        assert dem_path.exists()
        dem_data = json.loads(dem_path.read_text(encoding="utf-8"))
        assert dem_data["region"] == region
        assert "elev_ft_b64" in dem_data
    # No stray temp files left behind
    leftovers = list((ski_dir / "public" / "data" / "snowfall").rglob("*.tmp"))
    assert leftovers == []

    # Second publish with mocked --upload-kv
    wrangler_cfg = tmp_path / "wrangler.jsonc"
    with patch("snowfall.serve.publish_ski_tracker.subprocess.run") as mock_run:
        publish_ski_tracker(
            payloads_dir,
            ski_dir,
            upload_kv=True,
            wrangler_config=wrangler_cfg,
            allow_fetch_dem=False,
        )

    assert mock_run.call_count == len(expected_keys)
    seen_keys: set[str] = set()
    for call in mock_run.call_args_list:
        cmd = call.args[0]
        assert call.kwargs.get("check") is True
        assert cmd[1:7] == ["kv", "key", "put", "--binding", "HAZARDS", "--remote"]
        seen_keys.add(cmd[7])
        assert cmd[8] == "--path"
        assert Path(cmd[9]).exists()
        assert cmd[10:] == ["--config", str(wrangler_cfg)]
    assert seen_keys == expected_keys


def test_build_kv_put_cmd_explicit_binary(tmp_path: Path) -> None:
    cmd = build_kv_put_cmd(
        "snowfall:bundle-fast",
        tmp_path / "bundle-fast.json",
        wrangler_bin="/usr/local/bin/wrangler",
    )
    assert cmd == [
        "/usr/local/bin/wrangler",
        "kv",
        "key",
        "put",
        "--binding",
        "HAZARDS",
        "--remote",
        "snowfall:bundle-fast",
        "--path",
        str(tmp_path / "bundle-fast.json"),
    ]


def test_publish_ski_tracker_fails_without_resorts(tmp_path: Path) -> None:
    empty_payloads = tmp_path / "empty"
    empty_payloads.mkdir()
    with pytest.raises(ValueError, match="No resort payloads"):
        publish_ski_tracker(empty_payloads, tmp_path / "ski", allow_fetch_dem=False)
