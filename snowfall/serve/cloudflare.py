"""Build and deploy Snowfall Studio to Cloudflare Workers Static Assets (snow.immemorized.com)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from http.client import HTTPException
from pathlib import Path
from typing import Any

from snowfall.serve.dem_tiles import ensure_dem_tiles, export_dem_tiles
from snowfall.share import SITE_URL, write_share_files

DEFAULT_STATIC_DIR = Path(__file__).resolve().parents[1] / "ui" / "static"
CLOUDFLARE_CONFIG_PATH = (
    Path(__file__).resolve().parent / "cloudflare" / "wrangler.jsonc"
)
MAX_CF_ASSET_BYTES = (
    25 * 1024 * 1024
)  # Cloudflare Workers Static Assets limit (25 MiB/file)

_MAPLIBRE_URL = "https://unpkg.com/maplibre-gl@4.7.1/dist/"
_MAPLIBRE_SHA256 = {
    "maplibre-gl.js": "be9633c4d870e26fb37f1cfe5c5a77181667114003ea16207ac7850d8da8add1",
    "maplibre-gl.css": "576b085fdd9487a65a19215328c1e086c07ce5bf6da09b666b3806d3d008dae9",
}
_VENDOR_TIMEOUT_S = 30

# Workers Static Assets answers matching files without running worker.js, so the
# long-lived cache policy for /vendor/* has to be declared here as well.
_CF_HEADERS = """/vendor/*
  Cache-Control: public, max-age=31536000, immutable

/assets/*
  Cache-Control: public, max-age=31536000, immutable

/fonts/*
  Cache-Control: public, max-age=31536000, immutable

/dem/*
  Cache-Control: public, max-age=31536000, immutable

/cycles/*
  Cache-Control: public, max-age=31536000, immutable

/api/latest.json
  Cache-Control: public, max-age=60, stale-while-revalidate=300

/app.js
  Cache-Control: public, max-age=300, stale-while-revalidate=3600

/map.js
  Cache-Control: public, max-age=300, stale-while-revalidate=3600

/charts.js
  Cache-Control: public, max-age=300, stale-while-revalidate=3600

/conus_layer.js
  Cache-Control: public, max-age=300, stale-while-revalidate=3600

/places.js
  Cache-Control: public, max-age=300, stale-while-revalidate=3600

/units.js
  Cache-Control: public, max-age=300, stale-while-revalidate=3600

/search.js
  Cache-Control: public, max-age=300, stale-while-revalidate=3600

/resorts.js
  Cache-Control: public, max-age=300, stale-while-revalidate=3600

/styles.css
  Cache-Control: public, max-age=300, stale-while-revalidate=3600

/map.css
  Cache-Control: public, max-age=300, stale-while-revalidate=3600

/search.css
  Cache-Control: public, max-age=300, stale-while-revalidate=3600

/page.css
  Cache-Control: public, max-age=300, stale-while-revalidate=3600

/*.png
  Cache-Control: public, max-age=86400, stale-while-revalidate=604800

/*.ico
  Cache-Control: public, max-age=86400, stale-while-revalidate=604800
"""


def _resolve_conus_cycle(conus_dir: Path) -> tuple[dict[str, Any], str, Path] | None:
    if not conus_dir.is_dir():
        return None
    latest_path = conus_dir / "latest.json"
    if not latest_path.is_file():
        return None
    try:
        latest = json.loads(latest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(latest, dict):
        return None
    rel = latest.get("path")
    if (not isinstance(rel, str) or not rel) and isinstance(
        latest.get("cycle_id"), str
    ):
        rel = f"cycles/{latest['cycle_id']}"
    if not isinstance(rel, str) or not rel or "\x00" in rel or "\\" in rel:
        return None
    parts = [p for p in rel.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    conus_root = conus_dir.resolve()
    cycle_dir = (conus_root / Path(*parts)).resolve()
    try:
        cycle_dir.relative_to(conus_root)
    except ValueError:
        return None
    if not cycle_dir.is_dir():
        return None
    return latest, "/".join(parts), cycle_dir


def _copy_conus_artifacts(
    conus_dir: Path, out_dir: Path
) -> tuple[dict[str, int], str, Path]:
    resolved = _resolve_conus_cycle(conus_dir)
    if resolved is None:
        raise FileNotFoundError(f"No complete forecast cycle in {conus_dir}")
    latest, cycle_rel, cycle_dir = resolved
    copied: dict[str, int] = {}

    copied["api/latest.json"] = _write_json_strict(
        out_dir / "api" / "latest.json", latest
    )
    copied["latest.json"] = _write_json_strict(out_dir / "latest.json", latest)

    # Copy manifest.json, summary.json, and all grid *.bin.gz / resort *.json artifacts
    # under the immutable cycle path.
    for name in ("manifest.json", "summary.json"):
        src = cycle_dir / name
        if src.is_file():
            dst = out_dir / cycle_rel / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied[f"{cycle_rel}/{name}"] = dst.stat().st_size
            alias = out_dir / "api" / "conus" / name
            alias.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, alias)
            copied[f"api/conus/{name}"] = alias.stat().st_size

    for src in sorted(cycle_dir.rglob("*.bin.gz")):
        if not src.is_file():
            continue
        rel = src.relative_to(cycle_dir).as_posix()
        dst = out_dir / cycle_rel / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied[f"{cycle_rel}/{rel}"] = dst.stat().st_size

    resorts_src = cycle_dir / "resorts"
    if resorts_src.is_dir():
        for src in sorted(resorts_src.glob("*.json")):
            if not src.is_file():
                continue
            rel = src.relative_to(cycle_dir).as_posix()
            dst = out_dir / cycle_rel / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied[f"{cycle_rel}/{rel}"] = dst.stat().st_size

    return copied, str(latest.get("cycle_id") or ""), cycle_dir


def _write_json_strict(path: Path, payload: Any) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    return len(raw)


def ensure_vendor_maplibre(vendor_dir: Path) -> None:
    """Download any missing MapLibre assets into ``vendor_dir``.

    An unreachable CDN is tolerated because index.html falls back to it at run
    time; content that does not match the pinned hash raises ``ValueError``.
    """
    vendor_dir = Path(vendor_dir)
    for name, expected in _MAPLIBRE_SHA256.items():
        path = vendor_dir / name
        if path.is_file():
            continue
        try:
            with urllib.request.urlopen(  # noqa: S310 - fixed https URL
                _MAPLIBRE_URL + name, timeout=_VENDOR_TIMEOUT_S
            ) as resp:
                data = resp.read()
        except (OSError, HTTPException) as exc:
            print(f"Could not download {name}; the site will load it from unpkg: {exc}")
            continue
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected content for {_MAPLIBRE_URL}{name}")
        vendor_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)


def _minify_css(text: str) -> str:
    """Strip comments and excess whitespace without altering CSS semantics."""
    no_comments = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    lines = [re.sub(r"\s{2,}", " ", ln.strip()) for ln in no_comments.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _find_esbuild() -> str | None:
    env_bin = os.environ.get("ESBUILD_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    on_path = shutil.which("esbuild")
    if on_path:
        return on_path
    wrangler = shutil.which("wrangler")
    if wrangler:
        sibling = Path(wrangler).resolve().parent / "esbuild"
        if sibling.is_file():
            return str(sibling)
    return None


def _bundle_static_assets(static_dir: Path, out_dir: Path) -> dict[str, int]:
    """Emit hashed CSS (and JS when esbuild is available) under ``/assets/``."""
    assets_dir = out_dir / "assets"
    emitted: dict[str, int] = {}
    css_names = ("styles.css", "map.css", "search.css")
    if all((static_dir / n).is_file() for n in css_names):
        merged = "\n".join(
            _minify_css((static_dir / n).read_text(encoding="utf-8")) for n in css_names
        ).encode("utf-8")
        css_hash = hashlib.sha256(merged).hexdigest()[:8]
        css_rel = f"assets/app.{css_hash}.css"
        assets_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / css_rel).write_bytes(merged)
        emitted[css_rel] = len(merged)

    js_rel: str | None = None
    esbuild = _find_esbuild()
    entry = static_dir / "app.js"
    if esbuild and entry.is_file():
        assets_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(suffix=".js", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            subprocess.run(  # noqa: S603
                [
                    esbuild,
                    str(entry),
                    "--bundle",
                    "--format=esm",
                    "--minify",
                    "--target=es2022",
                    f"--outfile={tmp_path}",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            js_bytes = tmp_path.read_bytes()
            js_hash = hashlib.sha256(js_bytes).hexdigest()[:8]
            js_rel = f"assets/app.{js_hash}.js"
            (out_dir / js_rel).write_bytes(js_bytes)
            emitted[js_rel] = len(js_bytes)
        finally:
            tmp_path.unlink(missing_ok=True)

    index_path = out_dir / "index.html"
    if index_path.is_file() and (emitted or js_rel):
        html = index_path.read_text(encoding="utf-8")
        css_rel = next((k for k in emitted if k.endswith(".css")), None)
        if css_rel:
            css_block = (
                '  <link rel="stylesheet" href="./styles.css" />\n'
                '  <link rel="stylesheet" href="./map.css" />\n'
                '  <link rel="stylesheet" href="./search.css" />'
            )
            if css_block in html:
                html = html.replace(
                    css_block, f'  <link rel="stylesheet" href="/{css_rel}" />', 1
                )
        if js_rel:
            html = re.sub(
                r'(?:  <link rel="modulepreload" href="\./[^"]+\.js" />\n)+',
                f'  <link rel="modulepreload" href="/{js_rel}" />\n',
                html,
                count=1,
            )
            html = html.replace(
                '<script type="module" src="./app.js"></script>',
                f'<script type="module" src="/{js_rel}"></script>',
                1,
            )
        index_path.write_text(html, encoding="utf-8")
        emitted["index.html"] = index_path.stat().st_size
    return emitted


def build_cloudflare_site(
    data_dir: Path,
    out_dir: Path,
    *,
    static_dir: Path = DEFAULT_STATIC_DIR,
    fetch_vendor: bool = True,
) -> dict[str, Any]:
    """Export the static UI, MapLibre, the active forecast cycle, link previews and the scorecard.

    ``data_dir`` holds ``conus/latest.json`` with its cycle, ``na_scorecard.json``
    and the ``vendor`` cache. A missing cycle raises ``FileNotFoundError``, so a
    failed forecast run can never replace the live site with an empty one.
    """
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    static_dir = Path(static_dir)
    if not static_dir.is_dir():
        raise FileNotFoundError(f"Static UI directory not found: {static_dir}")

    # Clean output directory to avoid stale artifacts
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files, cycle_id, cycle_dir = _copy_conus_artifacts(data_dir / "conus", out_dir)

    for src in sorted(static_dir.rglob("*")):
        if src.is_dir() or src.name.startswith("."):
            continue
        rel = src.relative_to(static_dir)
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        files[str(rel)] = dst.stat().st_size
    files.update(write_share_files(out_dir, cycle_dir, static_dir))
    # Crawlers cache a preview image by its address, so the home card's changes with the cycle.
    home_card = f"{SITE_URL}/cards/home.png"
    manifest_path = cycle_dir / "manifest.json"
    inline_manifest_json = ""
    if manifest_path.is_file():
        manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Escape </ so JSON strings can never close the enclosing <script> tag.
        inline_manifest_json = json.dumps(
            manifest_obj, separators=(",", ":"), allow_nan=False
        ).replace("</", "<\\/")
    for page in out_dir.glob("*.html"):
        html = page.read_text(encoding="utf-8")
        changed = False
        if home_card in html:
            html = html.replace(home_card, f"{home_card}?v={cycle_id}")
            changed = True
        if page.name == "index.html" and inline_manifest_json:
            marker = "<!--INLINE_MANIFEST-->"
            tag = f"<script>window.__INLINE_MANIFEST={inline_manifest_json};</script>"
            if marker in html:
                html = html.replace(marker, tag, 1)
                changed = True
        if changed:
            page.write_text(html, encoding="utf-8")
            files[page.name] = page.stat().st_size

    files.update(_bundle_static_assets(static_dir, out_dir))
    (out_dir / "_headers").write_text(_CF_HEADERS, encoding="utf-8")
    files["_headers"] = len(_CF_HEADERS)

    # MapLibre and low-zoom North America DEM tiles are served from the same origin.
    vendor_dir = data_dir / "vendor"
    if fetch_vendor:
        ensure_vendor_maplibre(vendor_dir)
    if all((vendor_dir / name).is_file() for name in _MAPLIBRE_SHA256):
        (out_dir / "vendor").mkdir(exist_ok=True)
        for name in _MAPLIBRE_SHA256:
            dst = out_dir / "vendor" / name
            shutil.copy2(vendor_dir / name, dst)
            files[f"vendor/{name}"] = dst.stat().st_size

    dem_dir = data_dir / "dem"
    if fetch_vendor:
        ensure_dem_tiles(dem_dir)
    files.update(export_dem_tiles(dem_dir, out_dir / "dem"))

    summary_path = out_dir / "api" / "conus" / "summary.json"
    resorts = len(json.loads(summary_path.read_text(encoding="utf-8")))
    files["api/health.json"] = _write_json_strict(
        out_dir / "api" / "health.json",
        {"status": "ok", "cycle_id": cycle_id, "resorts": resorts},
    )

    scorecard_src = data_dir / "na_scorecard.json"
    if scorecard_src.is_file():
        files["api/conus/scorecard.json"] = _write_json_strict(
            out_dir / "api" / "conus" / "scorecard.json",
            json.loads(scorecard_src.read_text(encoding="utf-8")),
        )

    oversized = [name for name, size in files.items() if size > MAX_CF_ASSET_BYTES]
    if oversized:
        raise ValueError(f"Cloudflare asset limit (25 MiB) exceeded by: {oversized}")

    return {
        "out_dir": str(out_dir),
        "n_files": len(files),
        "total_bytes": sum(files.values()),
        "resorts": resorts,
        "cycle_id": cycle_id,
    }


def deploy_cloudflare_site(
    data_dir: Path,
    out_dir: Path,
    *,
    config_path: Path = CLOUDFLARE_CONFIG_PATH,
    dry_run: bool = False,
    fetch_vendor: bool = True,
) -> dict[str, Any]:
    """Build the site and deploy it to Cloudflare Workers (snow.immemorized.com)."""
    summary = build_cloudflare_site(data_dir, out_dir, fetch_vendor=fetch_vendor)
    summary["deployed"] = False
    if dry_run:
        return summary

    wrangler = shutil.which("wrangler")
    if wrangler is None:
        raise RuntimeError(
            "wrangler CLI not found in PATH. Install wrangler and run `wrangler login`."
        )

    base_config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    base_config.setdefault("assets", {})["directory"] = str(Path(out_dir).resolve())
    if isinstance(base_config.get("main"), str):
        base_config["main"] = str(
            (Path(config_path).resolve().parent / base_config["main"]).resolve()
        )
    with tempfile.TemporaryDirectory(prefix="snowfall-wrangler-") as tmp_dir:
        deploy_config = Path(tmp_dir) / "wrangler.json"
        deploy_config.write_text(
            json.dumps(base_config, indent=2) + "\n", encoding="utf-8"
        )
        proc = subprocess.run(  # noqa: S603
            [wrangler, "deploy", "--config", str(deploy_config)],
            capture_output=True,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(
            f"wrangler deploy failed (exit {proc.returncode}):\n{proc.stderr or proc.stdout}"
        )
    summary["deployed"] = True
    return summary
