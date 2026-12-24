"""Tests for the Cloudflare Workers Static Assets bundle builder and deploy wrapper."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from snowfall.serve.cloudflare import (
    CLOUDFLARE_CONFIG_PATH,
    build_cloudflare_site,
    deploy_cloudflare_site,
)

CYCLE_ID = "20261224T00Z"


def _make_data_dir(root: Path) -> Path:
    cycle_dir = root / "conus" / "cycles" / CYCLE_ID
    cycle_dir.mkdir(parents=True)
    (root / "conus" / "latest.json").write_text(
        json.dumps({"cycle_id": CYCLE_ID, "path": f"cycles/{CYCLE_ID}"}), encoding="utf-8"
    )
    (cycle_dir / "manifest.json").write_text(json.dumps({"cycle_id": CYCLE_ID}), encoding="utf-8")
    (cycle_dir / "summary.json").write_text(
        json.dumps([{"slug": "alta-ski-area"}, {"slug": "stowe-mountain-resort"}]), encoding="utf-8"
    )
    (root / "vendor").mkdir()
    for name in ("maplibre-gl.js", "maplibre-gl.css"):
        (root / "vendor" / name).write_text(name, encoding="utf-8")
    return root


def test_build_cloudflare_site_exports_static_vendor_and_health(tmp_path: Path) -> None:
    out_dir = tmp_path / "site"
    summary = build_cloudflare_site(_make_data_dir(tmp_path / "data"), out_dir, fetch_vendor=False)

    assert summary["resorts"] == 2
    for name in ("index.html", "app.js", "map.js", "charts.js", "styles.css"):
        assert (out_dir / name).is_file()
    for name in ("maplibre-gl.js", "maplibre-gl.css"):
        assert (out_dir / "vendor" / name).read_text(encoding="utf-8") == name
    assert "/vendor/*" in (out_dir / "_headers").read_text(encoding="utf-8")
    health = json.loads((out_dir / "api" / "health.json").read_text(encoding="utf-8"))
    assert health == {"status": "ok", "cycle_id": CYCLE_ID, "resorts": 2}


def test_build_cloudflare_site_refuses_to_publish_without_a_forecast(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No complete forecast cycle"):
        build_cloudflare_site(tmp_path, tmp_path / "site", fetch_vendor=False)


def test_deploy_cloudflare_site_dry_run_and_config_valid(tmp_path: Path) -> None:
    cfg = json.loads(CLOUDFLARE_CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["name"] == "snowfall-studio"
    assert cfg["routes"] == [{"pattern": "snow.immemorized.com", "custom_domain": True}]

    res = deploy_cloudflare_site(
        _make_data_dir(tmp_path / "data"), tmp_path / "site", dry_run=True, fetch_vendor=False
    )
    assert res["deployed"] is False
    assert (tmp_path / "site" / "api" / "health.json").is_file()
