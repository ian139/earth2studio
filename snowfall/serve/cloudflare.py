"""Build and deploy Snowfall Studio to Cloudflare Workers Static Assets (snow.immemorized.com)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from snowfall.ui.dem_grid import REGION_DEM_BOUNDS, load_region_dem
from snowfall.ui.server import build_ui_bundle

DEFAULT_STATIC_DIR = Path(__file__).resolve().parents[1] / "ui" / "static"
CLOUDFLARE_CONFIG_PATH = Path(__file__).resolve().parent / "cloudflare" / "wrangler.jsonc"
DEFAULT_CF_DIST_DIR = Path("snowfall/data/cloudflare_dist")
MAX_CF_ASSET_BYTES = 25 * 1024 * 1024  # Cloudflare Workers Static Assets limit (25 MiB/file)


def _write_json_strict(path: Path, payload: Any) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    return len(raw)


def build_cloudflare_site(
    payloads_dir: Path,
    *,
    store_dir: Path | None = None,
    out_dir: Path = DEFAULT_CF_DIST_DIR,
    static_dir: Path = DEFAULT_STATIC_DIR,
    allow_dem_fetch: bool = True,
) -> dict[str, Any]:
    """Export static UI assets plus pre-built /api/health, /api/bundle, and /api/dem/*.json."""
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

    # 2. Export /api/bundle.json and /api/health.json
    bundle = build_ui_bundle(payloads_dir=payloads_dir, store_dir=store_dir)
    health = {
        "status": "ok",
        "resorts": len(bundle.get("resorts", [])),
        "stations": len(bundle.get("stations", [])),
        "generated_at_utc": bundle.get("generated_at_utc"),
    }
    files["api/bundle.json"] = _write_json_strict(out_dir / "api" / "bundle.json", bundle)
    files["api/health.json"] = _write_json_strict(out_dir / "api" / "health.json", health)

    # 3. Export /api/dem/<region>.json
    dem_sources: dict[str, str] = {}
    for region in sorted(REGION_DEM_BOUNDS):
        dem = load_region_dem(region, store_dir=store_dir, allow_fetch=allow_dem_fetch)
        dem_sources[region] = str(dem.get("source", "unknown"))
        files[f"api/dem/{region}.json"] = _write_json_strict(
            out_dir / "api" / "dem" / f"{region}.json", dem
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
        "files": files,
    }


def deploy_cloudflare_site(
    payloads_dir: Path,
    *,
    store_dir: Path | None = None,
    out_dir: Path = DEFAULT_CF_DIST_DIR,
    config_path: Path = CLOUDFLARE_CONFIG_PATH,
    dry_run: bool = False,
    allow_dem_fetch: bool = True,
) -> dict[str, Any]:
    """Build static + API bundle and deploy to Cloudflare Workers (snow.immemorized.com)."""
    summary = build_cloudflare_site(
        payloads_dir=payloads_dir,
        store_dir=store_dir,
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

    proc = subprocess.run(  # noqa: S603
        [wrangler, "deploy", "--config", str(config_path)],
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
