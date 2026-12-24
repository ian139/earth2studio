"""Tests for Cloudflare Workers Static Assets bundle builder and deploy wrapper."""

from __future__ import annotations

import json
from pathlib import Path

from snowfall.serve.cloudflare import (
    CLOUDFLARE_CONFIG_PATH,
    build_cloudflare_site,
    deploy_cloudflare_site,
)


def test_build_cloudflare_site_exports_static_and_api(tmp_path: Path) -> None:
    payloads_dir = tmp_path / "payloads"
    (payloads_dir / "resorts").mkdir(parents=True)
    (payloads_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "generated_at_utc": "2026-12-23T23:00:00+00:00",
                "resorts": ["alta-ski-area"],
                "degraded_resorts": [],
            }
        ),
        encoding="utf-8",
    )
    (payloads_dir / "scorecard.json").write_text(
        json.dumps({"schema_version": "1.0", "rows": []}),
        encoding="utf-8",
    )
    (payloads_dir / "resorts" / "alta-ski-area.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "resort_slug": "alta-ski-area",
                "name": "Alta Ski Area",
                "region": "wasatch",
                "init_time_utc": "2026-12-23T18:00:00+00:00",
                "generated_at_utc": "2026-12-23T23:00:00+00:00",
                "metadata": {"degraded": False, "n_members": 31},
                "elevations": {},
                "timeline": [
                    {
                        "valid_end_utc": "2026-12-24T00:00:00+00:00",
                        "lead_hours": 6,
                        "snow_level_ft": 7000,
                        "slr": 12.0,
                        "precip_type": "snow",
                        "rime_risk": "low",
                        "wind_gust_mph": 20.0,
                        "wind_hold_risk": "low",
                        **{
                            band: {
                                "p10_in": 0.0,
                                "p50_in": 0.1,
                                "p90_in": 0.3,
                                "precip_type": "snow",
                            }
                            for band in ("base", "mid", "summit")
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    (tmp_path / "vendor").mkdir()
    for name in ("maplibre-gl.js", "maplibre-gl.css"):
        (tmp_path / "vendor" / name).write_text(name, encoding="utf-8")

    out_dir = tmp_path / "cf_dist"
    summary = build_cloudflare_site(
        payloads_dir=payloads_dir,
        store_dir=tmp_path,
        out_dir=out_dir,
        allow_dem_fetch=False,
    )

    assert summary["resorts"] == 1
    assert (out_dir / "index.html").is_file()
    assert (out_dir / "app.js").is_file()
    assert (out_dir / "map.js").is_file()
    assert (out_dir / "charts.js").is_file()
    assert (out_dir / "styles.css").is_file()

    health = json.loads((out_dir / "api" / "health.json").read_text(encoding="utf-8"))
    assert health["status"] == "ok"
    assert health["resorts"] == 1

    bundle = json.loads((out_dir / "api" / "bundle.json").read_text(encoding="utf-8"))
    assert len(bundle["resorts"]) == 1
    assert bundle["resorts"][0]["resort_slug"] == "alta-ski-area"

    fast_path = out_dir / "api" / "bundle-fast.json"
    fast = json.loads(fast_path.read_text(encoding="utf-8"))
    assert fast["compact"] is True
    assert len(fast["resorts"][0]["tl"]) == 1
    assert fast_path.stat().st_size < (out_dir / "api" / "bundle.json").stat().st_size

    for name in ("maplibre-gl.js", "maplibre-gl.css"):
        assert (out_dir / "vendor" / name).read_text(encoding="utf-8") == name
    assert "/vendor/*" in (out_dir / "_headers").read_text(encoding="utf-8")

    for region in ("green_mountains", "wasatch"):
        dem = json.loads((out_dir / "api" / "dem" / f"{region}.json").read_text(encoding="utf-8"))
        assert dem["region"] == region
        assert dem["width"] == 220
        assert dem["height"] == 180
        assert isinstance(dem["elev_ft_b64"], str) and len(dem["elev_ft_b64"]) > 100


def test_deploy_cloudflare_site_dry_run_and_config_valid(tmp_path: Path) -> None:
    assert CLOUDFLARE_CONFIG_PATH.is_file()
    cfg = json.loads(CLOUDFLARE_CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["name"] == "snowfall-studio"
    assert cfg["routes"] == [{"pattern": "snow.immemorized.com", "custom_domain": True}]

    out_dir = tmp_path / "cf_dist"
    res = deploy_cloudflare_site(
        payloads_dir=tmp_path / "missing",
        store_dir=tmp_path,
        out_dir=out_dir,
        dry_run=True,
        allow_dem_fetch=False,
    )
    assert res["dry_run"] is True
    assert res["deployed"] is False
    assert (out_dir / "api" / "health.json").is_file()
