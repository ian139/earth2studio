"""Tests for CONUS serving routes in the local UI server and Cloudflare export."""

from __future__ import annotations

import gzip
import http.client
import json
import threading
from pathlib import Path

from snowfall.serve.cloudflare import build_cloudflare_site
from snowfall.ui.server import create_ui_server


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _make_conus_dir(root: Path) -> tuple[Path, bytes, bytes]:
    conus_dir = root / "conus"
    cycle_id = "20261224T00Z"
    cycle_dir = conus_dir / "cycles" / cycle_id

    _write_json(
        conus_dir / "latest.json",
        {"cycle_id": cycle_id, "path": f"cycles/{cycle_id}"},
    )
    _write_json(
        cycle_dir / "manifest.json",
        {
            "cycle_id": cycle_id,
            "init_time_utc": "2026-12-24T00:00:00Z",
            "generated_at_utc": "2026-12-24T00:05:00Z",
            "lead_hours": [6],
            "valid_times_utc": ["2026-12-24T06:00:00Z"],
            "grids": {
                "conus": {
                    "width": 2,
                    "height": 2,
                    "frames": 1,
                    "bounds": [[24.0, -125.5], [50.0, -66.5]],
                    "layers": ["snow_qpf"],
                }
            },
        },
    )
    _write_json(
        cycle_dir / "summary.json",
        [
            {
                "slug": "alta-ski-area",
                "name": "Alta Ski Area",
                "total_24h_in": 6.5,
                "total_72h_in": 18.0,
                "total_7d_in": 24.0,
                "total_15d_in": 32.0,
            }
        ],
    )
    _write_json(
        cycle_dir / "resorts" / "alta-ski-area.json",
        {
            "slug": "alta-ski-area",
            "name": "Alta Ski Area",
            "totals": {"24h": 6.5},
        },
    )

    raw_blob = bytes([10, 20, 30, 40] * 4)
    gz_blob = gzip.compress(raw_blob)
    grid_path = cycle_dir / "conus" / "snow_qpf.bin.gz"
    grid_path.parent.mkdir(parents=True, exist_ok=True)
    grid_path.write_bytes(gz_blob)

    return conus_dir, raw_blob, gz_blob


def _make_minimal_payloads(root: Path) -> Path:
    payloads = root / "payloads"
    _write_json(
        payloads / "manifest.json",
        {
            "schema_version": "1.0",
            "generated_at_utc": "2026-12-23T23:00:00+00:00",
            "resorts": [],
            "degraded_resorts": [],
        },
    )
    _write_json(payloads / "scorecard.json", {"schema_version": "1.0", "rows": []})
    return payloads


def _get(
    port: int, path: str, headers: dict[str, str] | None = None
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", path, headers=headers or {})
        resp = conn.getresponse()
        body = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, body
    finally:
        conn.close()


def test_conus_endpoints_json_and_gzip_negotiation(tmp_path: Path) -> None:
    payloads_dir = _make_minimal_payloads(tmp_path)
    conus_dir, raw_blob, gz_blob = _make_conus_dir(tmp_path)
    server = create_ui_server(
        payloads_dir=payloads_dir,
        store_dir=tmp_path,
        conus_dir=conus_dir,
        port=0,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, headers, body = _get(port, "/api/conus/manifest")
        assert status == 200
        assert headers["content-type"].startswith("application/json")
        assert json.loads(body)["cycle_id"] == "20261224T00Z"

        status, headers, body = _get(port, "/api/conus/summary")
        assert status == 200
        assert headers["content-type"].startswith("application/json")
        assert json.loads(body)[0]["slug"] == "alta-ski-area"

        status, headers, body = _get(port, "/api/conus/resort/alta-ski-area")
        assert status == 200
        assert headers["content-type"].startswith("application/json")
        assert json.loads(body)["slug"] == "alta-ski-area"

        # Without Accept-Encoding: gzip -> raw bytes, no Content-Encoding header
        status, headers, body = _get(port, "/api/conus/grid/conus/snow_qpf.bin")
        assert status == 200
        assert headers["content-type"] == "application/octet-stream"
        assert "content-encoding" not in headers
        assert "immutable" in headers["cache-control"]
        assert body == raw_blob

        # With Accept-Encoding: gzip -> gzipped bytes directly
        status, headers, body = _get(
            port,
            "/api/conus/grid/conus/snow_qpf.bin",
            headers={"Accept-Encoding": "gzip, deflate"},
        )
        assert status == 200
        assert headers["content-type"] == "application/octet-stream"
        assert headers["content-encoding"] == "gzip"
        assert "immutable" in headers["cache-control"]
        assert body == gz_blob
        assert gzip.decompress(body) == raw_blob
    finally:
        server.shutdown()
        server.server_close()


def test_conus_path_traversal_rejected(tmp_path: Path) -> None:
    payloads_dir = _make_minimal_payloads(tmp_path)
    conus_dir, _, _ = _make_conus_dir(tmp_path)
    server = create_ui_server(
        payloads_dir=payloads_dir,
        store_dir=tmp_path,
        conus_dir=conus_dir,
        port=0,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for bad_path in (
            "/api/conus/grid/../../etc/passwd",
            "/api/conus/resort/../manifest",
            "/api/conus/grid/..%2F..%2Fetc/passwd",
            "/api/conus/resort/..%2Fmanifest",
        ):
            status, _, _ = _get(port, bad_path)
            assert status in (400, 404), f"Expected 400/404 for {bad_path}, got {status}"
    finally:
        server.shutdown()
        server.server_close()


def test_missing_conus_dir_returns_404_without_breaking_bundle_fast(tmp_path: Path) -> None:
    payloads_dir = _make_minimal_payloads(tmp_path)
    server = create_ui_server(
        payloads_dir=payloads_dir,
        store_dir=tmp_path,
        conus_dir=tmp_path / "does-not-exist",
        port=0,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, headers, _ = _get(port, "/api/conus/manifest")
        assert status == 404
        assert headers["content-type"].startswith("application/json")

        status, headers, _ = _get(port, "/api/conus/summary")
        assert status == 404

        status, headers, _ = _get(port, "/api/conus/resort/alta-ski-area")
        assert status == 404

        status, headers, _ = _get(port, "/api/conus/grid/conus/snow_qpf.bin")
        assert status == 404

        status, headers, body = _get(port, "/api/bundle-fast")
        assert status == 200
        assert json.loads(body)["compact"] is True
    finally:
        server.shutdown()
        server.server_close()


def test_build_cloudflare_site_copies_conus_artifacts(tmp_path: Path) -> None:
    payloads_dir = _make_minimal_payloads(tmp_path)
    conus_dir, _, gz_blob = _make_conus_dir(tmp_path)
    out_dir = tmp_path / "cf_dist"

    summary = build_cloudflare_site(
        payloads_dir=payloads_dir,
        store_dir=tmp_path,
        conus_dir=conus_dir,
        out_dir=out_dir,
        allow_dem_fetch=False,
    )

    assert summary["conus_cycle_id"] == "20261224T00Z"
    assert (out_dir / "api" / "latest.json").is_file()
    assert (out_dir / "cycles" / "20261224T00Z" / "manifest.json").is_file()
    assert (out_dir / "cycles" / "20261224T00Z" / "summary.json").is_file()
    assert (out_dir / "cycles" / "20261224T00Z" / "resorts" / "alta-ski-area.json").is_file()
    assert (out_dir / "cycles" / "20261224T00Z" / "conus" / "snow_qpf.bin.gz").read_bytes() == gz_blob
