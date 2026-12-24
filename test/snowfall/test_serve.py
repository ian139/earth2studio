"""Unit tests for Phase 4 operational JSON payload generator, scorecard, and launchd plist."""

from __future__ import annotations

import json
import plistlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from snowfall.catalog import load_pilot_catalog
from snowfall.serve.payload import (
    build_public_scorecard_payload,
    build_resort_payload,
    validate_resort_payload,
    write_payload_bundle,
)


def _sample_stitched(resort_slug: str, region: str) -> pd.DataFrame:
    init = pd.Timestamp("2026-12-23T00:00:00Z")
    rows = []
    for lh in range(6, 366, 6):
        valid_end = init + pd.Timedelta(hours=lh)
        for m in range(11):
            qpf = 3.0 + 0.4 * m if lh <= 72 else 1.0 + 0.2 * m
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
                    "wind_gust_mps": 10.0,
                }
            )
    return pd.DataFrame(rows)


def test_build_validate_and_write_resort_payload_bundle(tmp_path: Path) -> None:
    cat = load_pilot_catalog()
    alta = cat.resorts_by_slug["alta-ski-area"]
    stitched = _sample_stitched(alta.slug, alta.region)

    payload = build_resort_payload(
        alta,
        stitched,
        init_time_utc="2026-12-23T00:00:00Z",
        model_mix_weights={"ncep_hrrr_conus": 0.4, "ecmwf_ifs025": 0.35, "gfs_seamless": 0.25},
        feed_ages_hours={"ncep_hrrr_conus": 0.5, "ecmwf_ifs025": 1.5, "gfs_seamless": 15.0},
        max_staleness_hours=12.0,
    )
    validate_resort_payload(payload)
    assert payload["metadata"]["degraded"] is True
    assert payload["metadata"]["stale_feeds"] == ["gfs_seamless"]
    assert len(payload["timeline"]) == 60  # 15 days * 4 x 6h steps
    assert payload["elevations"]["summit"]["totals"]["72h"]["p50_in"] > 0.0

    # Non-monotonic quantiles must fail validation
    bad = json.loads(json.dumps(payload))
    bad["elevations"]["base"]["totals"]["24h"]["p10_in"] = 999.0
    with pytest.raises(ValueError, match="Non-monotonic"):
        validate_resort_payload(bad)

    sc_df = pd.DataFrame(
        [
            {"source": "phase2_ml", "region": "wasatch", "n": 120, "qsf_crps": 18.5, "bss_6in": 0.42},
            {"source": "phase1_physics", "region": "wasatch", "n": 120, "qsf_crps": 24.1, "bss_6in": np.nan},
        ]
    )
    sc_payload = build_public_scorecard_payload(sc_df)
    assert sc_payload["rows"][1]["bss_6in"] is None  # NaN serialized cleanly to null

    written = write_payload_bundle(tmp_path, {alta.slug: payload}, sc_payload)
    assert (tmp_path / "resorts" / "alta-ski-area.json").exists()
    assert (tmp_path / "scorecard.json").exists()
    assert (tmp_path / "manifest.json").exists()
    assert len(written) == 3


def test_launchd_plist_is_valid_xml() -> None:
    plist_path = Path("snowfall/serve/com.ski-tracker.snowfall.plist")
    data = plistlib.loads(plist_path.read_bytes())
    assert data["Label"] == "com.ski-tracker.snowfall"
    assert "run_scheduled_forecast.sh" in data["ProgramArguments"][-1]
    assert data["StartInterval"] == 3600
    assert data["EnvironmentVariables"]["SNOWFALL_DEPLOY"] == "1"
