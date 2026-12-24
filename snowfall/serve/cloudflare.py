"""Build and deploy Snowfall Studio to Cloudflare Workers Static Assets (snow.immemorized.com)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import urllib.request
from http.client import HTTPException
from pathlib import Path
from typing import Any

from snowfall.ui.dem_grid import REGION_DEM_BOUNDS, load_region_dem
from snowfall.ui.server import build_ui_bundle, compact_ui_bundle

DEFAULT_STATIC_DIR = Path(__file__).resolve().parents[1] / "ui" / "static"
CLOUDFLARE_CONFIG_PATH = Path(__file__).resolve().parent / "cloudflare" / "wrangler.jsonc"
DEFAULT_CF_DIST_DIR = Path("snowfall/data/cloudflare_dist")
MAX_CF_ASSET_BYTES = 25 * 1024 * 1024  # Cloudflare Workers Static Assets limit (25 MiB/file)
DEFAULT_VENDOR_DIR = Path("snowfall/data/vendor")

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

/cycles/*
  Cache-Control: public, max-age=31536000, immutable

/api/latest.json
  Cache-Control: public, max-age=60, stale-while-revalidate=300

/*.js
  Cache-Control: public, max-age=300, stale-while-revalidate=3600

/*.css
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
    if (not isinstance(rel, str) or not rel) and isinstance(latest.get("cycle_id"), str):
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


def _copy_conus_artifacts(conus_dir: Path, out_dir: Path) -> tuple[dict[str, int], str | None]:
    resolved = _resolve_conus_cycle(conus_dir)
    if resolved is None:
        return {}, None
    latest, cycle_rel, cycle_dir = resolved
    copied: dict[str, int] = {}

    copied["api/latest.json"] = _write_json_strict(out_dir / "api" / "latest.json", latest)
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

    return copied, str(latest.get("cycle_id") or "")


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


def build_cloudflare_site(
    payloads_dir: Path,
    *,
    store_dir: Path | None = None,
    conus_dir: Path | None = None,
    out_dir: Path = DEFAULT_CF_DIST_DIR,
    static_dir: Path = DEFAULT_STATIC_DIR,
    allow_dem_fetch: bool = True,
) -> dict[str, Any]:
    """Export static UI and vendor assets plus the pre-built /api/*.json files."""
    out_dir = Path(out_dir)
    static_dir = Path(static_dir)
    if not static_dir.is_dir():
        raise FileNotFoundError(f"Static UI directory not found: {static_dir}")

    # Clean output directory to avoid stale artifacts
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files: dict[str, int] = {}

    # 1. Copy static frontend files
    for src in sorted(static_dir.rglob("*")):
        if src.is_dir():
            continue
        rel = src.relative_to(static_dir)
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        files[str(rel)] = dst.stat().st_size

    # 2. Copy MapLibre so it is served from the same origin
    vendor_dir = Path(store_dir) / "vendor" if store_dir is not None else DEFAULT_VENDOR_DIR
    if allow_dem_fetch:
        ensure_vendor_maplibre(vendor_dir)
    if all((vendor_dir / name).is_file() for name in _MAPLIBRE_SHA256):
        (out_dir / "vendor").mkdir(exist_ok=True)
        for name in _MAPLIBRE_SHA256:
            dst = out_dir / "vendor" / name
            shutil.copy2(vendor_dir / name, dst)
            files[f"vendor/{name}"] = dst.stat().st_size
        (out_dir / "_headers").write_text(_CF_HEADERS, encoding="utf-8")
        files["_headers"] = len(_CF_HEADERS)

    # 3. Export /api/bundle.json, /api/bundle-fast.json and /api/health.json
    bundle = build_ui_bundle(payloads_dir=payloads_dir, store_dir=store_dir)
    health = {
        "status": "ok",
        "resorts": len(bundle.get("resorts", [])),
        "stations": len(bundle.get("stations", [])),
        "generated_at_utc": bundle.get("generated_at_utc"),
    }
    files["api/bundle.json"] = _write_json_strict(out_dir / "api" / "bundle.json", bundle)
    files["api/bundle-fast.json"] = _write_json_strict(
        out_dir / "api" / "bundle-fast.json", compact_ui_bundle(bundle)
    )
    files["api/health.json"] = _write_json_strict(out_dir / "api" / "health.json", health)

    # 4. Export /api/dem/<region>.json
    dem_sources: dict[str, str] = {}
    for region in sorted(REGION_DEM_BOUNDS):
        dem = load_region_dem(region, store_dir=store_dir, allow_fetch=allow_dem_fetch)
        dem_sources[region] = str(dem.get("source", "unknown"))
        files[f"api/dem/{region}.json"] = _write_json_strict(
            out_dir / "api" / "dem" / f"{region}.json", dem
        )

    # 5. Optionally export CONUS latest.json + active cycle artifacts
    resolved_conus = (
        Path(conus_dir)
        if conus_dir is not None
        else (Path(store_dir) / "conus" if store_dir is not None else None)
    )
    conus_cycle_id: str | None = None
    if resolved_conus is not None:
        conus_files, conus_cycle_id = _copy_conus_artifacts(resolved_conus, out_dir)
        files.update(conus_files)

    # 6. Copy the regional verification scorecard when present.
    data_dir = Path(store_dir) if store_dir is not None else Path(payloads_dir).parent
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
        "resorts": health["resorts"],
        "stations": health["stations"],
        "dem_sources": dem_sources,
        "conus_cycle_id": conus_cycle_id,
        "files": files,
    }


def deploy_cloudflare_site(
    payloads_dir: Path,
    *,
    store_dir: Path | None = None,
    conus_dir: Path | None = None,
    out_dir: Path = DEFAULT_CF_DIST_DIR,
    config_path: Path = CLOUDFLARE_CONFIG_PATH,
    dry_run: bool = False,
    allow_dem_fetch: bool = True,
) -> dict[str, Any]:
    """Build static + API bundle and deploy to Cloudflare Workers (snow.immemorized.com)."""
    summary = build_cloudflare_site(
        payloads_dir=payloads_dir,
        store_dir=store_dir,
        conus_dir=conus_dir,
        out_dir=out_dir,
        allow_dem_fetch=allow_dem_fetch,
    )
    summary["config_path"] = str(config_path)
    summary["dry_run"] = dry_run

    if dry_run:
        summary["deployed"] = False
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
    summary["returncode"] = proc.returncode
    summary["stdout"] = proc.stdout
    summary["stderr"] = proc.stderr
    summary["deployed"] = proc.returncode == 0
    if proc.returncode != 0:
        raise RuntimeError(
            f"wrangler deploy failed (exit {proc.returncode}):\n{proc.stderr or proc.stdout}"
        )
    return summary
