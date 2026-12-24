"""Tests for the link previews and search files built at publish time."""

from __future__ import annotations

import gzip
import json
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from snowfall import share
from snowfall.conus.pack import decode_planar_td_sd, encode_planar_td_sd
from snowfall.serve.cloudflare import DEFAULT_STATIC_DIR, build_cloudflare_site

CYCLE_ID = "20261224T12Z"
LEADS = [6, 24, 48, 72, 168, 192]
# A coarse overview and a finer mountain corridor inside it.
GRIDS = {
    "conus": {
        "width": 23,
        "height": 17,
        "frames": len(LEADS),
        "bounds": [[24.0, -128.0], [55.0, -64.0]],
    },
    "wasatch_tetons": {
        "width": 31,
        "height": 29,
        "frames": len(LEADS),
        "bounds": [[39.0, -113.0], [45.0, -109.0]],
    },
}
RESORT = {
    "slug": "alta-ski-area",
    "name": 'Alta "<Ski>" & Co',
    "state": "UT",
    "lat": 40.5881,
    "lon": -111.6377,
}

RESORT_WINDOWS = {
    label: {
        "mid": {"p10_in": p50 / 2, "p50_in": p50, "p90_in": p50 * 2},
        "summit": {"p10_in": 90.0, "p50_in": 91.0, "p90_in": 92.0},
    }
    for label, p50 in (("24h", 0.4), ("72h", 8.0), ("7d", 14.0), ("11d", 38.0))
}


def _make_data_dir(root: Path) -> Path:
    cycle_dir = root / "conus" / "cycles" / CYCLE_ID
    cycle_dir.mkdir(parents=True)
    (root / "conus" / "latest.json").write_text(
        json.dumps({"cycle_id": CYCLE_ID, "path": f"cycles/{CYCLE_ID}"}),
        encoding="utf-8",
    )
    manifest = {
        "cycle_id": CYCLE_ID,
        "init_time_utc": "2026-12-24T12:00:00Z",
        "snow_max_in": 96.0,
        "packing": "planar_td_sd_v3",
        "lead_hours": LEADS,
        "grids": GRIDS,
    }
    (cycle_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (cycle_dir / "summary.json").write_text(json.dumps([RESORT]), encoding="utf-8")
    (cycle_dir / "resorts").mkdir()
    (cycle_dir / "resorts" / "alta-ski-area.json").write_text(
        json.dumps({"windows": RESORT_WINDOWS}), encoding="utf-8"
    )
    rng = np.random.default_rng(7)
    for grid_id, meta in GRIDS.items():
        rgba = rng.integers(
            0, 256, (len(LEADS), meta["height"], meta["width"], 4), dtype=np.uint8
        )
        (cycle_dir / grid_id).mkdir()
        (cycle_dir / grid_id / "snow_qpf.bin.gz").write_bytes(
            gzip.compress(encode_planar_td_sd(rgba))
        )
    return root


def _build(tmp_path: Path) -> Path:
    out = tmp_path / "site"
    build_cloudflare_site(_make_data_dir(tmp_path / "data"), out, fetch_vendor=False)
    return out


def _places_js(tmp_path: Path, rows: str) -> Path:
    (tmp_path / "places.js").write_text(
        f"export const US_PLACES = [\n  // Passes\n{rows}\n];\n", encoding="utf-8"
    )
    return tmp_path


def test_reads_the_shipped_place_list() -> None:
    places = {p["id"]: p for p in share.load_places(DEFAULT_STATIC_DIR)}
    assert places["smugglers-notch-vt"]["name"] == "Smugglers' Notch"
    assert places["quebec-city-qc"]["name"] == "Québec City"
    assert {p["kind"] for p in places.values()} == {"city", "pass"}


@pytest.mark.parametrize(
    "rows",
    ["", '  { "id": "a" },\n  { "id": "a" }', '  { "id": "../a" }', "  { id: 'a' }"],
    ids=["empty", "repeated", "unsafe", "not-json"],
)
def test_refuses_a_broken_place_list(tmp_path: Path, rows: str) -> None:
    with pytest.raises(ValueError):
        share.load_places(_places_js(tmp_path, rows))


@pytest.mark.skipif(
    shutil.which("node") is None, reason="needs node to run the site's sampler"
)
def test_card_values_and_rounding_match_the_site(tmp_path: Path) -> None:
    cycle_dir = _make_data_dir(tmp_path) / "conus" / "cycles" / CYCLE_ID
    manifest = json.loads((cycle_dir / "manifest.json").read_text(encoding="utf-8"))
    # In the corridor, outside it, on a corridor edge and at the overview's corner.
    points = [(40.5881, -111.6377), (47.42, -121.41), (39.0, -110.01), (55.0, -64.0)]
    amounts = [
        0,
        0.004,
        0.005,
        0.099,
        0.1,
        0.25,
        0.75,
        0.949,
        0.95,
        2.5,
        11.4999,
        12.5,
        130.5,
    ]
    for grid_id, meta in GRIDS.items():
        raw = gzip.decompress((cycle_dir / grid_id / "snow_qpf.bin.gz").read_bytes())
        decode_planar_td_sd(raw, len(LEADS), meta["height"], meta["width"]).tofile(
            tmp_path / f"{grid_id}.rgba"
        )
    script = f"""
      import {{ readFileSync }} from 'node:fs';
      import {{ ConusTextureArrayLayer }} from '{(DEFAULT_STATIC_DIR / "conus_layer.js").as_uri()}';
      import {{ TOTALS, fmtSnow, frameAt }} from '{(DEFAULT_STATIC_DIR / "charts.js").as_uri()}';
      const layer = new ConusTextureArrayLayer({{ id: 'snow', manifest: {json.dumps(manifest)} }});
      for (const [id, entry] of layer.grids) {{
        entry.snowBuf = new Uint8Array(readFileSync({json.dumps(str(tmp_path))} + '/' + id + '.rgba'));
        entry.phaseBuf = new Uint8Array(entry.snowBuf.length);
        entry.status = 'ready';
      }}
      const totals = {json.dumps(points)}.map(([lat, lon]) => {{
        const {{ frames }} = layer.samplePoint(lat, lon);
        return TOTALS.slice(0, {len(share.CARD_LEADS)}).map(({{ lead }}) => {{
          const f = frameAt(frames, lead);
          return [f.cum_p10_in, f.cum_p50_in, f.cum_p90_in];
        }});
      }});
      console.log(JSON.stringify({{ totals, text: {json.dumps(amounts)}.map(fmtSnow) }}));
    """
    run = subprocess.run(  # noqa: S603
        ["node", "--input-type=module", "-e", script],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,  # noqa: S607
    )
    site = json.loads(run.stdout)

    assert share.pick_grid(manifest, *points[0]) == "wasatch_tetons"
    assert share.pick_grid(manifest, *points[1]) == "conus"
    np.testing.assert_allclose(
        share.sample_points(cycle_dir, manifest, points), site["totals"], rtol=1e-12
    )
    assert [share.format_snow(v) for v in amounts] == site["text"]


def test_site_carries_previews_and_search_files(tmp_path: Path) -> None:
    out = _build(tmp_path)

    places = share.load_places(DEFAULT_STATIC_DIR)
    assert len(list((out / "cards" / "p").glob("*.png"))) == len(places)
    for name in ("home.png", "r/alta-ski-area.png", f"p/{places[0]['id']}.png"):
        with Image.open(out / "cards" / name) as card:
            assert card.size == (1200, 630) and card.mode == "P"

    resort = json.loads(
        (out / "share" / "r" / "alta-ski-area.json").read_text(encoding="utf-8")
    )
    # Names are stored as they are; the Worker's HTMLRewriter does the escaping.
    assert resort["title"].startswith('Alta "<Ski>" & Co, UT snow forecast | ')
    # Resorts use the ski site's mid-mountain totals, not the map grid.
    assert (
        "0.4″ (0.2″–0.8″) in 1 day, 8″ (4″–16″) in 3 days, 14″ (7″–28″) in 7 days"
        in resort["description"]
    )
    assert resort["url"] == "https://snow.immemorized.com/?r=alta-ski-area"
    assert resort["canonical"] == "https://ski.immemorized.com/resort/alta-ski-area"
    assert (
        resort["image"]
        == f"https://snow.immemorized.com/cards/r/alta-ski-area.png?v={CYCLE_ID}"
    )
    place = json.loads(
        (out / "share" / "p" / "whistler-bc.json").read_text(encoding="utf-8")
    )
    assert (
        place["canonical"]
        == place["url"]
        == "https://snow.immemorized.com/?p=whistler-bc"
    )
    assert "Forecast from Dec 24, 7 AM ET." in place["description"]

    urls = [
        el.text
        for el in ET.parse(out / "sitemap.xml").iter()  # noqa: S314 - our own file
        if el.tag.endswith("loc")
    ]
    assert len(urls) == len(places) + 2 and "https://snow.immemorized.com/about" in urls
    assert not any("?r=" in url for url in urls)
    assert "Disallow: /api/" in (out / "robots.txt").read_text(encoding="utf-8")
    assert f"cards/home.png?v={CYCLE_ID}" in (out / "index.html").read_text(
        encoding="utf-8"
    )
    assert not [p for p in out.rglob("*") if p.suffix in {".ttf", ".py"}]


def test_failed_cards_still_publish_without_broken_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object) -> None:
        raise OSError("no fonts")

    monkeypatch.setattr(share, "_draw_cards", broken)
    out = _build(tmp_path)

    assert [
        p.relative_to(out / "cards").as_posix() for p in (out / "cards").rglob("*")
    ] == ["home.png"]
    assert (out / "cards" / "home.png").read_bytes() == share.FALLBACK_CARD.read_bytes()
    tags = json.loads(
        (out / "share" / "r" / "alta-ski-area.json").read_text(encoding="utf-8")
    )
    assert "image" not in tags and tags["title"]


def test_unreadable_grids_still_publish(tmp_path: Path) -> None:
    data = _make_data_dir(tmp_path / "data")
    shutil.rmtree(data / "conus" / "cycles" / CYCLE_ID / "conus")
    out = tmp_path / "site"
    build_cloudflare_site(data, out, fetch_vendor=False)

    assert (out / "api" / "health.json").is_file() and (out / "sitemap.xml").is_file()
    assert not (out / "share").exists()
    assert (out / "cards" / "home.png").is_file()


def test_snowiest_places_skip_resorts_and_dry_ones() -> None:
    dry = ((0.0, 0.0, 0.0),) * 3
    spots = [
        share._Spot("p", "a", "Dry", "UT", None, dry),
        share._Spot("r", "b", "Resort", "UT", None, dry),
    ]
    base = Image.new("RGB", (share.CARD_W, share.CARD_H), "#faf9f7")
    empty = share._home_card(base, spots)
    wet = ((1.0, 5.0, 9.0),) * 3
    assert (
        share._home_card(
            base, [share._Spot("r", "b", "Resort", "UT", None, wet)]
        ).tobytes()
        == empty.tobytes()
    )
    assert (
        share._home_card(
            base, [share._Spot("p", "a", "Wet", "UT", None, wet)]
        ).tobytes()
        != empty.tobytes()
    )
