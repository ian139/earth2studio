"""Tests for the local snowfall visualization UI server and bundle assembly."""

from __future__ import annotations

import base64
import http.client
import io
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from snowfall.catalog import load_pilot_catalog
from snowfall.ui import load_region_dem
from snowfall.ui.dem_grid import REGION_DEM_BOUNDS, fetch_terrarium_dem
from snowfall.ui.server import build_ui_bundle, create_ui_server

REPO_PAYLOADS = Path(__file__).resolve().parents[2] / "snowfall" / "data" / "payloads"
REPO_STORE = Path(__file__).resolve().parents[2] / "snowfall" / "data"


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _make_payloads(root: Path) -> Path:
    payloads = root / "payloads"
    catalog = load_pilot_catalog()
    resort = catalog.resorts[0]
    _write_json(
        payloads / "manifest.json",
        {
            "schema_version": "1.0",
            "generated_at_utc": "2026-12-23T23:00:00+00:00",
            "init_time_utc": "2026-12-23T18:00:00+00:00",
            "resorts": [resort.slug],
            "degraded_resorts": [],
        },
    )
    _write_json(
        payloads / "scorecard.json",
        {
            "schema_version": "1.0",
            "generated_at_utc": "2026-12-23T23:00:00+00:00",
            "notes": "",
            "rows": [{"source": "phase1_physics", "region": "ALL"}],
        },
    )
    _write_json(
        payloads / "resorts" / f"{resort.slug}.json",
        {
            "schema_version": "1.0",
            "resort_slug": resort.slug,
            "name": resort.name,
            "region": resort.region,
            "init_time_utc": "2026-12-23T18:00:00+00:00",
            "generated_at_utc": "2026-12-23T23:00:00+00:00",
            "metadata": {"degraded": False, "n_members": 31},
            "elevations": {
                "base": {"elevation_ft": resort.base_ft, "totals": {}},
                "mid": {"elevation_ft": resort.mid_ft, "totals": {}},
                "summit": {"elevation_ft": resort.summit_ft, "totals": {}},
            },
            "timeline": [
                {
                    "valid_end_utc": "2026-12-24T00:00:00+00:00",
                    "lead_hours": 6,
                    "snow_level_ft": 7000,
                    "precip_type": "snow",
                    "base": {"p10_in": 0.0, "p50_in": 0.1, "p90_in": 0.3},
                    "mid": {"p10_in": 0.0, "p50_in": 0.2, "p90_in": 0.5},
                    "summit": {"p10_in": 0.0, "p50_in": 0.3, "p90_in": 0.8},
                }
            ],
        },
    )
    return payloads


def test_build_ui_bundle_from_temp_payloads(tmp_path: Path) -> None:
    payloads = _make_payloads(tmp_path)
    catalog = load_pilot_catalog()
    resort = catalog.resorts[0]

    bundle = build_ui_bundle(payloads, store_dir=None)

    assert bundle["schema_version"] == "1.0"
    assert bundle["init_time_utc"] == "2026-12-23T18:00:00+00:00"
    assert bundle["generated_at_utc"] == "2026-12-23T23:00:00+00:00"
    assert len(bundle["resorts"]) == 1
    entry = bundle["resorts"][0]
    assert entry["resort_slug"] == resort.slug
    assert entry["lat"] == pytest.approx(resort.lat)
    assert entry["lon"] == pytest.approx(resort.lon)
    assert entry["base_ft"] == pytest.approx(resort.base_ft)
    assert entry["summit_ft"] == pytest.approx(resort.summit_ft)
    assert entry["terrain"] is None
    assert len(entry["timeline"]) == 1
    assert entry["timeline"][0]["lead_hours"] == 6

    assert len(bundle["stations"]) == len(catalog.stations)
    assert all(s["latest_obs"] is None for s in bundle["stations"])
    assert bundle["ablation"] == []
    assert bundle["scorecard"]["rows"]

    # Strict JSON serialization must not fail on NaN/Inf.
    json.dumps(bundle, allow_nan=False)


def test_build_ui_bundle_missing_payloads_dir_is_safe(tmp_path: Path) -> None:
    bundle = build_ui_bundle(tmp_path / "does-not-exist", store_dir=None)
    assert bundle["resorts"] == []
    assert bundle["stations"]
    assert bundle["ablation"] == []
    json.dumps(bundle, allow_nan=False)


def test_build_ui_bundle_real_payloads_if_present() -> None:
    if not REPO_PAYLOADS.exists():
        pytest.skip("real payloads directory not present")

    bundle = build_ui_bundle(REPO_PAYLOADS, store_dir=REPO_STORE)
    assert len(bundle["resorts"]) == 24
    assert bundle["stations"]

    for resort in bundle["resorts"]:
        assert -90.0 <= resort["lat"] <= 90.0
        assert -180.0 <= resort["lon"] <= 180.0
        assert resort["region"] in ("wasatch", "green_mountains")
        assert isinstance(resort["timeline"], list)

    # Every resort should have at least one timeline entry in the real bundle.
    assert all(len(r["timeline"]) > 0 for r in bundle["resorts"])

    # Strict serialization catches any stray NaN/Inf from pandas enrichment.
    encoded = json.dumps(bundle, allow_nan=False)
    assert "NaN" not in encoded


def _decode_dem(payload: dict) -> np.ndarray:
    raw = base64.b64decode(payload["elev_ft_b64"])
    return np.frombuffer(raw, dtype="<i2").reshape(payload["height"], payload["width"])


def _fake_tile_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """Serve tiles with metres = (pixel_x - 12000) + 2 * (pixel_y - 24000) at zoom 8."""

    def urlopen(url: str, timeout: float) -> io.BytesIO:
        x, y = (int(p) for p in url.removesuffix(".png").split("/")[-2:])
        cols = np.arange(256) + x * 256 - 12000
        rows = np.arange(256) + y * 256 - 24000
        encoded = cols[None, :] + 2 * rows[:, None] + 32768
        rgb = np.stack([encoded // 256, encoded % 256, np.zeros_like(encoded)], axis=-1)
        buf = io.BytesIO()
        Image.fromarray(rgb.astype(np.uint8)).save(buf, format="PNG")
        buf.seek(0)
        return buf

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)


def _go_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def urlopen(url: str, timeout: float) -> io.BytesIO:
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)


@pytest.mark.parametrize("region", sorted(REGION_DEM_BOUNDS))
def test_load_region_dem_without_fetch_uses_catalog_terrain(region: str) -> None:
    dem = load_region_dem(region, allow_fetch=False)

    (south, west), (north, east) = REGION_DEM_BOUNDS[region]
    assert dem["region"] == region
    assert dem["bounds"] == [[south, west], [north, east]]
    assert (dem["width"], dem["height"]) == (220, 180)
    assert (dem["dtype"], dem["endian"]) == ("int16", "little")
    assert dem["source"] == "synthetic"
    json.dumps(dem, allow_nan=False)

    # Summits must land at their own lat/lon (row 0 north, column 0 west).
    elev = _decode_dem(dem)
    for resort in load_pilot_catalog().resorts_for_region(region):
        row = round((north - resort.lat) / (north - south) * 179)
        col = round((resort.lon - west) / (east - west) * 219)
        assert elev[row, col] >= resort.summit_ft * 0.95, resort.slug


def test_fetch_terrarium_dem_georeferencing(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_tile_server(monkeypatch)
    elev = fetch_terrarium_dem("wasatch")

    # Tile pixel i covers [i, i + 1), so its center sits at i + 0.5.
    lats = np.radians(np.linspace(41.55, 39.85, 180))
    lons = np.linspace(-112.35, -110.85, 220)
    px = (lons + 180.0) / 360.0 * 65536 - 0.5
    py = (1.0 - np.log(np.tan(lats) + 1.0 / np.cos(lats)) / np.pi) / 2.0 * 65536 - 0.5
    expected_ft = ((px[None, :] - 12000) + 2.0 * (py[:, None] - 24000)) * 3.28084
    np.testing.assert_allclose(elev, expected_ft, atol=0.51)


def test_load_region_dem_unknown_region() -> None:
    with pytest.raises(KeyError):
        load_region_dem("unknown", allow_fetch=False)


def test_load_region_dem_offline_fallback_is_not_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _go_offline(monkeypatch)
    assert load_region_dem("wasatch", store_dir=tmp_path)["source"] == "synthetic"

    _fake_tile_server(monkeypatch)
    fetched = load_region_dem("wasatch", store_dir=tmp_path)
    assert fetched["source"] == "aws_terrarium"

    _go_offline(monkeypatch)
    assert load_region_dem("wasatch", store_dir=tmp_path) == fetched


def test_http_endpoints_and_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _go_offline(monkeypatch)
    payloads = _make_payloads(tmp_path)
    static_dir = tmp_path / "static"
    static_dir.mkdir()
    (static_dir / "index.html").write_text("<html><body>hi</body></html>", encoding="utf-8")
    (static_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")

    server = create_ui_server(
        payloads_dir=payloads,
        store_dir=None,
        host="127.0.0.1",
        port=0,
        static_dir=static_dir,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)

        conn.request("GET", "/api/health")
        resp = conn.getresponse()
        body = json.loads(resp.read())
        assert resp.status == 200
        assert body["status"] == "ok"
        assert body["resorts"] == 1
        assert body["stations"] == len(load_pilot_catalog().stations)
        assert resp.getheader("Cache-Control") == "no-store"

        conn.request("GET", "/api/bundle")
        resp = conn.getresponse()
        body = json.loads(resp.read())
        assert resp.status == 200
        assert body["schema_version"] == "1.0"
        assert len(body["resorts"]) == 1
        assert resp.getheader("Cache-Control") == "no-store"

        conn.request("GET", "/")
        resp = conn.getresponse()
        raw = resp.read()
        assert resp.status == 200
        assert b"hi" in raw
        assert resp.getheader("Content-Type", "").startswith("text/html")
        assert resp.getheader("Cache-Control") == "no-store"

        conn.request("GET", "/app.js")
        resp = conn.getresponse()
        raw = resp.read()
        assert resp.status == 200
        assert b"console.log" in raw
        assert "javascript" in resp.getheader("Content-Type", "")

        conn.request("GET", "/missing.css")
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 404

        # Traversal attempts must never escape static_dir.
        for path in ("/../etc/passwd", "/%2e%2e/etc/passwd", "/..%2fetc%2fpasswd"):
            conn.request("GET", path)
            resp = conn.getresponse()
            resp.read()
            assert resp.status in (403, 404), path

        for region in ("wasatch", "green_mountains"):
            conn.request("GET", f"/api/dem/{region}")
            resp = conn.getresponse()
            body = json.loads(resp.read())
            assert resp.status == 200
            assert body["region"] == region
            assert _decode_dem(body).shape == (180, 220)
            assert resp.getheader("Cache-Control") == "public, max-age=3600"

        conn.request("GET", "/api/dem/unknown")
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 404
        assert resp.getheader("Cache-Control") == "no-store"

        conn.request("GET", "/api/nope")
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 404

        conn.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
