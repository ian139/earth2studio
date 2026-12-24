"""Unit tests for snowfall.serve.deploy_check (R2/KV bundle inspection, launchd, and upload plan)."""

from __future__ import annotations

import gzip
import hashlib
import json
import plistlib
from pathlib import Path

import pandas as pd
import pytest

from snowfall.catalog import load_pilot_catalog
from snowfall.serve.deploy_check import (
    build_r2_upload_plan,
    check_launchd_health,
    inspect_payload_bundle,
    main,
)
from snowfall.serve.payload import (
    build_public_scorecard_payload,
    build_resort_payload,
    write_payload_bundle,
)


def _sample_stitched(resort_slug: str, region: str) -> pd.DataFrame:
    init = pd.Timestamp("2026-12-23T00:00:00Z")
    rows = []
    for lh in range(6, 366, 6):
        valid_end = init + pd.Timedelta(hours=lh)
        for m in range(7):
            qpf = 2.5 + 0.3 * m if lh <= 72 else 1.0 + 0.15 * m
            slr = 14.0 if region == "wasatch" else 10.0
            rows.append(
                {
                    "init_time_utc": init,
                    "valid_start_utc": valid_end - pd.Timedelta(hours=6),
                    "valid_end_utc": valid_end,
                    "window_hours": 6,
                    "lead_hours": lh,
                    "resort_slug": resort_slug,
                    "region": region,
                    "source": "stitched_0_15d",
                    "member_id": m,
                    "snowfall_mm": qpf * slr,
                    "qpf_mm": qpf,
                    "slr": slr,
                    "tw2m_c": -6.0 if region == "wasatch" else -2.0,
                    "snow_level_m": 1500.0 if region == "wasatch" else 600.0,
                    "wind_gust_mps": 9.5,
                }
            )
    return pd.DataFrame(rows)


def _write_sample_bundle(out_dir: Path, *, degraded_stowe: bool = True) -> list[str]:
    cat = load_pilot_catalog()
    alta = cat.resorts_by_slug["alta-ski-area"]
    stowe = cat.resorts_by_slug["stowe-mountain-resort"]

    alta_payload = build_resort_payload(
        alta,
        _sample_stitched(alta.slug, alta.region),
        init_time_utc="2026-12-23T00:00:00Z",
        model_mix_weights={"ncep_hrrr_conus": 0.5, "ecmwf_ifs025": 0.5},
        feed_ages_hours={"ncep_hrrr_conus": 0.5, "ecmwf_ifs025": 1.5},
        max_staleness_hours=12.0,
        generated_at_utc="2026-12-23T02:30:00Z",
    )
    stowe_payload = build_resort_payload(
        stowe,
        _sample_stitched(stowe.slug, stowe.region),
        init_time_utc="2026-12-23T00:00:00Z",
        model_mix_weights={"ncep_hrrr_conus": 0.5, "ecmwf_ifs025": 0.5},
        feed_ages_hours={
            "ncep_hrrr_conus": 0.5,
            "ecmwf_ifs025": 16.0 if degraded_stowe else 2.0,
        },
        max_staleness_hours=12.0,
        generated_at_utc="2026-12-23T02:30:00Z",
    )
    scorecard = build_public_scorecard_payload(
        pd.DataFrame(
            [
                {"source": "phase2_ml", "region": "wasatch", "n": 90, "qsf_crps": 17.2},
                {"source": "phase2_ml", "region": "green_mountains", "n": 85, "qsf_crps": 14.8},
            ]
        ),
        generated_at_utc="2026-12-23T02:30:00Z",
    )
    write_payload_bundle(
        out_dir,
        {alta.slug: alta_payload, stowe.slug: stowe_payload},
        scorecard,
    )
    return [alta.slug, stowe.slug]


def test_inspect_payload_bundle_valid_and_accurate_compression(tmp_path: Path) -> None:
    slugs = _write_sample_bundle(tmp_path, degraded_stowe=True)
    report = inspect_payload_bundle(tmp_path, expected_resorts=slugs)

    assert report["passed"] is True
    assert report["errors"] == []
    assert report["resort_count"] == 2
    assert report["degraded_resorts"] == ["stowe-mountain-resort"]
    assert report["missing_expected_resorts"] == []
    assert report["r2_keys"] == [
        "snowfall/v1/manifest.json",
        "snowfall/v1/scorecard.json",
        "snowfall/v1/resorts/alta-ski-area.json",
        "snowfall/v1/resorts/stowe-mountain-resort.json",
    ]

    # Verify per-file and aggregate gzip-level-6 bytes and compression ratios
    expected_raw = 0
    expected_gzip = 0
    for entry in report["files"]:
        raw = Path(entry["local_path"]).read_bytes()
        gz = gzip.compress(raw, compresslevel=6, mtime=0)
        assert entry["raw_bytes"] == len(raw)
        assert entry["gzip_bytes"] == len(gz)
        assert entry["compression_ratio"] == pytest.approx(len(raw) / len(gz), rel=1e-4)
        assert entry["valid"] is True
        expected_raw += len(raw)
        expected_gzip += len(gz)

    assert report["total_raw_bytes"] == expected_raw
    assert report["total_gzip_bytes"] == expected_gzip
    assert report["overall_compression_ratio"] == pytest.approx(
        expected_raw / expected_gzip, rel=1e-4
    )
    assert report["overall_compression_ratio"] > 1.0


def test_inspect_payload_bundle_fails_on_missing_manifest(tmp_path: Path) -> None:
    _write_sample_bundle(tmp_path)
    (tmp_path / "manifest.json").unlink()

    report = inspect_payload_bundle(tmp_path)
    assert report["passed"] is False
    assert any("manifest.json" in err for err in report["errors"])


def test_inspect_payload_bundle_fails_on_corrupted_or_non_monotonic_resort(
    tmp_path: Path,
) -> None:
    _write_sample_bundle(tmp_path)

    # Corrupt one resort with non-monotonic quantiles
    alta_path = tmp_path / "resorts" / "alta-ski-area.json"
    alta_data = json.loads(alta_path.read_text(encoding="utf-8"))
    alta_data["elevations"]["base"]["totals"]["24h"]["p10_in"] = 999.0
    alta_path.write_text(json.dumps(alta_data), encoding="utf-8")

    # Corrupt second resort with invalid JSON
    stowe_path = tmp_path / "resorts" / "stowe-mountain-resort.json"
    stowe_path.write_text("{not valid json", encoding="utf-8")

    report = inspect_payload_bundle(tmp_path)
    assert report["passed"] is False
    assert any("Non-monotonic" in err for err in report["errors"])
    assert any("Invalid JSON" in err for err in report["errors"])


def test_inspect_payload_bundle_fails_on_exceeded_size_budget_and_missing_expected(
    tmp_path: Path,
) -> None:
    _write_sample_bundle(tmp_path)

    report = inspect_payload_bundle(
        tmp_path,
        max_resort_gzip_kb=0.2,
        expected_resorts=["alta-ski-area", "stowe-mountain-resort", "snowbird"],
    )
    assert report["passed"] is False
    assert report["missing_expected_resorts"] == ["snowbird"]
    assert any("exceeds budget" in err for err in report["errors"])
    assert any("snowbird" in err for err in report["errors"])


def test_check_launchd_health_real_plist() -> None:
    result = check_launchd_health(Path("snowfall/serve/com.ski-tracker.snowfall.plist"))
    assert result["passed"] is True
    assert result["errors"] == []
    assert result["label"] == "com.ski-tracker.snowfall"
    assert "run-forecast" in result["program_arguments"]
    assert len(result["schedule"]) == 2
    assert abs(result["schedule"][1]["Hour"] - result["schedule"][0]["Hour"]) == 12
    assert isinstance(result["installed"], bool)


def test_check_launchd_health_broken_plist(tmp_path: Path) -> None:
    broken_path = tmp_path / "broken.plist"
    broken_data = {
        "Label": "",
        "WorkingDirectory": str(tmp_path / "does-not-exist"),
        "ProgramArguments": [str(tmp_path / "missing-python"), "-m", "snowfall.cli", "status"],
        "StartCalendarInterval": [{"Hour": 3, "Minute": 0}],
    }
    broken_path.write_bytes(plistlib.dumps(broken_data))

    result = check_launchd_health(broken_path)
    assert result["passed"] is False
    assert any("Label" in err for err in result["errors"])
    assert any("WorkingDirectory" in err for err in result["errors"])
    assert any("Python executable" in err for err in result["errors"])
    assert any("run-forecast" in err for err in result["errors"])
    assert any("StartCalendarInterval" in err for err in result["errors"])

    # Also verify non-12h cadence fails
    bad_cadence_path = tmp_path / "bad_cadence.plist"
    bad_cadence_data = {
        "Label": "com.ski-tracker.test",
        "WorkingDirectory": str(tmp_path),
        "ProgramArguments": [
            "/Users/ian/Projects/earth2studio/.venv/bin/python",
            "-m",
            "snowfall.cli",
            "run-forecast",
        ],
        "StartCalendarInterval": [
            {"Hour": 2, "Minute": 30},
            {"Hour": 8, "Minute": 30},
        ],
    }
    bad_cadence_path.write_bytes(plistlib.dumps(bad_cadence_data))
    cadence_result = check_launchd_health(bad_cadence_path)
    assert cadence_result["passed"] is False
    assert any("12 hours apart" in err for err in cadence_result["errors"])


def test_build_r2_upload_plan_sha256_and_cache_headers(tmp_path: Path) -> None:
    _write_sample_bundle(tmp_path, degraded_stowe=False)
    report = inspect_payload_bundle(tmp_path)
    plan = build_r2_upload_plan(report, bucket="custom-bucket", prefix="snowfall/v1")

    assert len(plan) == 4
    by_key = {item["r2_key"]: item for item in plan}
    assert set(by_key.keys()) == {
        "snowfall/v1/manifest.json",
        "snowfall/v1/scorecard.json",
        "snowfall/v1/resorts/alta-ski-area.json",
        "snowfall/v1/resorts/stowe-mountain-resort.json",
    }

    for key, item in by_key.items():
        assert item["bucket"] == "custom-bucket"
        assert item["content_type"] == "application/json"
        raw = Path(item["local_path"]).read_bytes()
        assert item["sha256"] == hashlib.sha256(raw).hexdigest()
        assert len(item["sha256"]) == 64
        assert item["raw_bytes"] == len(raw)
        assert item["gzip_bytes"] > 0
        if key.endswith("scorecard.json"):
            assert "max-age=3600" in item["cache_control"]
        else:
            assert "max-age=900" in item["cache_control"]


def test_cli_main_exit_codes_and_json_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_sample_bundle(tmp_path, degraded_stowe=False)

    rc_ok = main(["--payloads-dir", str(tmp_path), "--bucket", "ski-tracker-data", "--json"])
    assert rc_ok == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["bundle"]["passed"] is True
    assert payload["launchd"]["passed"] is True
    assert len(payload["upload_plan"]) == 4

    # Table output mode
    rc_table = main(["--payloads-dir", str(tmp_path)])
    assert rc_table == 0
    table_out = capsys.readouterr().out
    assert "Payload Bundle Check: PASS" in table_out
    assert "Launchd Health Check: PASS" in table_out

    # Failure exit code when manifest is removed
    (tmp_path / "manifest.json").unlink()
    rc_fail = main(["--payloads-dir", str(tmp_path)])
    assert rc_fail == 1
