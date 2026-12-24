"""Unit tests for Phase 4 split ski-tracker Snowfall publisher."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from snowfall.catalog import load_pilot_catalog
from snowfall.serve.publish_ski_tracker import (
    build_kv_bulk_put_cmd,
    build_split_payloads,
    chunk_kv_bulk_entries,
    compact_step,
    compute_snow_summary,
    publish_ski_tracker,
)


def _step(lead_hours: int, p50_mid: float, ptype: str = "snow") -> dict:
    return {
        "valid_end_utc": "2026-12-23T06:00:00+00:00",
        "lead_hours": lead_hours,
        "snow_level_ft": 6500,
        "slr": 12.5,
        "precip_type": ptype,
        "rime_risk": "moderate",
        "wind_gust_mph": 28.0,
        "wind_hold_risk": "low",
        "base": {"p10_in": 1.0, "p50_in": 2.5, "p90_in": 4.0, "precip_type": ptype},
        "mid": {"p10_in": 1.5, "p50_in": p50_mid, "p90_in": 5.0, "precip_type": ptype},
        "summit": {"p10_in": 2.0, "p50_in": 4.0, "p90_in": 6.5, "precip_type": "mix"},
    }


def _write_sample_payloads(payloads_dir: Path, *, include_second_region: bool = False) -> None:
    resorts_dir = payloads_dir / "resorts"
    resorts_dir.mkdir(parents=True, exist_ok=True)
    cat = load_pilot_catalog()
    alta = cat.resorts_by_slug["alta-ski-area"]
    manifest = {
        "schema_version": "2.0",
        "generated_at_utc": "2026-12-23T06:00:00+00:00",
        "init_time_utc": "2026-12-23T00:00:00+00:00",
        "degraded_resorts": [],
    }
    (payloads_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    alta_payload = {
        "schema_version": "2.0",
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
            _step(6, 3.0),
            _step(24, 2.0),
            _step(48, 1.5),
            _step(168, 4.0),
            _step(360, 5.5),
        ],
    }
    (resorts_dir / f"{alta.slug}.json").write_text(json.dumps(alta_payload), encoding="utf-8")

    if include_second_region:
        stowe = cat.resorts_by_slug["stowe-mountain-resort"]
        stowe_payload = {
            "schema_version": "2.0",
            "resort_slug": stowe.slug,
            "name": stowe.name,
            "region": stowe.region,
            "init_time_utc": "2026-12-23T00:00:00+00:00",
            "generated_at_utc": "2026-12-23T06:00:00+00:00",
            "metadata": {"degraded": True, "n_members": 12},
            "elevations": {"base": {"elevation_ft": stowe.base_ft, "totals": {}}},
            "timeline": [_step(12, 1.2)],
        }
        (resorts_dir / f"{stowe.slug}.json").write_text(
            json.dumps(stowe_payload), encoding="utf-8"
        )


def test_compact_step_and_snow_summary() -> None:
    step = _step(6, 3.0)
    row = compact_step(step)
    assert len(row) == 19
    assert row[:7] == [6, 6500, 12.5, 0, 1, 28.0, 0]
    assert row[7:11] == [1.0, 2.5, 4.0, 0]
    assert row[15:19] == [2.0, 4.0, 6.5, 1]

    summary = compute_snow_summary(
        [_step(6, 3.0), _step(24, 2.0), _step(48, 1.5), _step(168, 4.0), _step(360, 5.5)]
    )
    assert summary == {
        "snow24h_in": 5.0,
        "snow72h_in": 6.5,
        "snow7d_in": 10.5,
        "snow15d_in": 16.0,
    }


def test_build_split_payloads_schema(tmp_path: Path) -> None:
    payloads_dir = tmp_path / "payloads"
    _write_sample_payloads(payloads_dir, include_second_region=True)

    index_payload, region_bundles = build_split_payloads(payloads_dir)

    assert index_payload["schema_version"] == "2.0"
    assert index_payload["generated_at_utc"] == "2026-12-23T06:00:00+00:00"
    assert index_payload["init_time_utc"] == "2026-12-23T00:00:00+00:00"
    region_ids = [r["id"] for r in index_payload["regions"]]
    assert region_ids == ["green_mountains", "wasatch"]
    for region_entry in index_payload["regions"]:
        assert set(region_entry) == {
            "id",
            "name",
            "tz",
            "calibrated",
            "promoted",
            "bounds",
            "resort_count",
        }
        assert region_entry["resort_count"] == 1
        assert region_entry["calibrated"] is True
        assert region_entry["promoted"] is False

    assert index_payload["resorts"]["alta-ski-area"] == {
        "region": "wasatch",
        "calibrated": True,
        "promoted": False,
        "degraded": False,
        "snow24h_in": 5.0,
        "snow72h_in": 6.5,
        "snow7d_in": 10.5,
        "snow15d_in": 16.0,
    }
    assert index_payload["resorts"]["stowe-mountain-resort"]["degraded"] is True
    assert index_payload["resorts"]["stowe-mountain-resort"]["snow24h_in"] == 1.2

    assert set(region_bundles) == {"green_mountains", "wasatch"}
    wasatch = region_bundles["wasatch"]
    assert wasatch["schema_version"] == "2.0"
    assert wasatch["compact"] is True
    assert wasatch["region"] == "wasatch"
    assert wasatch["calibrated"] is True
    assert len(wasatch["resorts"]) == 1
    assert wasatch["resorts"][0]["resort_slug"] == "alta-ski-area"
    assert "timeline" not in wasatch["resorts"][0]
    assert len(wasatch["resorts"][0]["tl"]) == 5
    assert len(wasatch["resorts"][0]["tl"][0]) == 19


def test_publish_ski_tracker_writes_split_files_and_uploads_bulk_kv(tmp_path: Path) -> None:
    payloads_dir = tmp_path / "payloads"
    ski_dir = tmp_path / "ski-tracker"
    _write_sample_payloads(payloads_dir, include_second_region=True)

    with patch("snowfall.serve.publish_ski_tracker.subprocess.run") as mock_run:
        written = publish_ski_tracker(
            payloads_dir,
            ski_dir,
            upload_kv=False,
            allow_fetch_dem=False,
        )
        mock_run.assert_not_called()

    expected_keys = {
        "snowfall:index",
        "snowfall:region:green_mountains",
        "snowfall:region:wasatch",
        "snowfall:dem:green_mountains",
        "snowfall:dem:wasatch",
    }
    assert set(written) == expected_keys

    out_root = ski_dir / "public" / "data" / "snowfall"
    assert (out_root / "index.json").exists()
    assert not (out_root / "bundle-fast.json").exists()
    for region in ("green_mountains", "wasatch"):
        region_path = out_root / "regions" / f"{region}.json"
        dem_path = out_root / "dem" / f"{region}.json"
        assert region_path.exists()
        assert dem_path.exists()
        dem_data = json.loads(dem_path.read_text(encoding="utf-8"))
        assert dem_data["region"] == region
        assert "elev_ft_b64" in dem_data

    # No stray temp files left behind
    assert list(out_root.rglob("*.tmp")) == []

    # Second publish with mocked --upload-kv verifies wrangler kv bulk put payload
    wrangler_cfg = tmp_path / "wrangler.jsonc"
    captured_entries: dict[str, str] = {}

    def fake_run(cmd: list[str], check: bool = False) -> None:
        assert check is True
        assert cmd[1:6] == ["kv", "bulk", "put", "--binding", "HAZARDS"]
        assert cmd[6] == "--remote"
        bulk_file = Path(cmd[7])
        assert bulk_file.exists()
        assert cmd[8:] == ["--config", str(wrangler_cfg)]
        items = json.loads(bulk_file.read_text(encoding="utf-8"))
        for item in items:
            captured_entries[item["key"]] = item["value"]

    with patch("snowfall.serve.publish_ski_tracker.subprocess.run", side_effect=fake_run) as m:
        publish_ski_tracker(
            payloads_dir,
            ski_dir,
            upload_kv=True,
            wrangler_config=wrangler_cfg,
            allow_fetch_dem=False,
        )

    assert m.call_count == 1
    assert set(captured_entries) == expected_keys
    assert json.loads(captured_entries["snowfall:index"])["schema_version"] == "2.0"


def test_chunk_kv_bulk_entries_splits_by_max_bytes(tmp_path: Path) -> None:
    files = {}
    for idx in range(4):
        p = tmp_path / f"k{idx}.json"
        p.write_text(json.dumps({"v": "x" * 200}), encoding="utf-8")
        files[f"snowfall:test:{idx}"] = p

    chunks = chunk_kv_bulk_entries(files, max_bytes=350)
    assert len(chunks) == 4
    assert [c[0]["key"] for c in chunks] == [f"snowfall:test:{i}" for i in range(4)]


def test_build_kv_bulk_put_cmd_explicit_binary(tmp_path: Path) -> None:
    bulk_path = tmp_path / "bulk-0.json"
    cmd = build_kv_bulk_put_cmd(
        bulk_path,
        wrangler_bin="/usr/local/bin/wrangler",
    )
    assert cmd == [
        "/usr/local/bin/wrangler",
        "kv",
        "bulk",
        "put",
        "--binding",
        "HAZARDS",
        "--remote",
        str(bulk_path),
    ]


def test_publish_ski_tracker_propagates_scorecard_and_uploads_kv(tmp_path: Path) -> None:
    payloads_dir = tmp_path / "payloads"
    ski_dir = tmp_path / "ski-tracker"
    scorecard_path = tmp_path / "na_scorecard.json"
    _write_sample_payloads(payloads_dir, include_second_region=True)

    scorecard = {
        "schema_version": "2.0",
        "generated_at_utc": "2026-12-23T06:00:00+00:00",
        "regions": [
            {"region": "wasatch", "promoted": True},
            {"region": "green_mountains", "promoted": False},
        ],
    }
    scorecard_path.write_text(json.dumps(scorecard), encoding="utf-8")

    wrangler_cfg = tmp_path / "wrangler.jsonc"
    captured_entries: dict[str, str] = {}

    def fake_run(cmd: list[str], check: bool = False) -> None:
        assert check is True
        items = json.loads(Path(cmd[7]).read_text(encoding="utf-8"))
        for item in items:
            captured_entries[item["key"]] = item["value"]

    with patch("snowfall.serve.publish_ski_tracker.subprocess.run", side_effect=fake_run) as m:
        written = publish_ski_tracker(
            payloads_dir,
            ski_dir,
            scorecard_path=scorecard_path,
            upload_kv=True,
            wrangler_config=wrangler_cfg,
            allow_fetch_dem=False,
        )

    assert m.call_count == 1
    out_root = ski_dir / "public" / "data" / "snowfall"
    published_scorecard = out_root / "scorecard.json"
    assert published_scorecard.exists()
    assert written["snowfall:scorecard"] == published_scorecard
    assert "snowfall:scorecard" in captured_entries
    assert json.loads(captured_entries["snowfall:scorecard"]) == scorecard
    assert list(out_root.rglob("*.tmp")) == []

    index_data = json.loads((out_root / "index.json").read_text(encoding="utf-8"))
    by_region = {r["id"]: r for r in index_data["regions"]}
    assert by_region["wasatch"]["promoted"] is True
    assert by_region["green_mountains"]["promoted"] is False
    assert index_data["resorts"]["alta-ski-area"]["promoted"] is True
    assert index_data["resorts"]["stowe-mountain-resort"]["promoted"] is False


def test_publish_ski_tracker_ignores_invalid_scorecard_json(tmp_path: Path) -> None:
    payloads_dir = tmp_path / "payloads"
    ski_dir = tmp_path / "ski-tracker"
    scorecard_path = tmp_path / "bad_scorecard.json"
    _write_sample_payloads(payloads_dir, include_second_region=False)
    scorecard_path.write_text("{not valid json", encoding="utf-8")

    written = publish_ski_tracker(
        payloads_dir,
        ski_dir,
        scorecard_path=scorecard_path,
        upload_kv=False,
        allow_fetch_dem=False,
    )

    out_root = ski_dir / "public" / "data" / "snowfall"
    assert "snowfall:scorecard" not in written
    assert not (out_root / "scorecard.json").exists()
    index_data = json.loads((out_root / "index.json").read_text(encoding="utf-8"))
    assert index_data["regions"][0]["promoted"] is False
    assert index_data["resorts"]["alta-ski-area"]["promoted"] is False


def test_publish_ski_tracker_fails_without_resorts(tmp_path: Path) -> None:
    empty_payloads = tmp_path / "empty"
    empty_payloads.mkdir()
    with pytest.raises(ValueError, match="No resort payloads"):
        publish_ski_tracker(empty_payloads, tmp_path / "ski", allow_fetch_dem=False)
