"""Standalone publisher exporting compact Snowfall Studio bundles & DEMs for ski-tracker.

Builds the compact ``bundle-fast.json`` (19-element ``tl`` timeline array schema)
and regional DEM JSON files for all ``REGION_DEM_BOUNDS``, writes them atomically
into ``<ski-tracker-dir>/public/data/snowfall/``, and optionally uploads them to
Cloudflare KV (``HAZARDS``) via ``wrangler``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Sequence

from snowfall.catalog import load_pilot_catalog
from snowfall.ui.dem_grid import REGION_DEM_BOUNDS, load_region_dem

_PTYPE_CODES = {"snow": 0, "mix": 1, "rain": 2}
_UNKNOWN_PTYPE_CODE = 3
_RISK_CODES = {"low": 0, "moderate": 1, "high": 2}


def _clean_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _clean_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return int(out) if math.isfinite(out) else None


def sanitize_json(obj: Any) -> Any:
    """Recursively convert an object into strict JSON-safe Python primitives."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_json(v) for v in obj]
    if hasattr(obj, "item"):
        try:
            return sanitize_json(obj.item())
        except (TypeError, ValueError):
            pass
    if hasattr(obj, "isoformat"):
        try:
            return obj.isoformat()
        except (TypeError, ValueError):
            pass
    return str(obj)


def _read_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def compact_step(step: dict[str, Any]) -> list[Any]:
    """Encode one timeline step as the 19-element array decoded by ski-tracker."""
    row: list[Any] = [
        _clean_int(step.get("lead_hours"))
        if _clean_int(step.get("lead_hours")) is not None
        else step.get("lead_hours"),
        step.get("snow_level_ft"),
        step.get("slr"),
        _PTYPE_CODES.get(step.get("precip_type"), _UNKNOWN_PTYPE_CODE),
        _RISK_CODES.get(step.get("rime_risk"), 0),
        step.get("wind_gust_mph"),
        _RISK_CODES.get(step.get("wind_hold_risk"), 0),
    ]
    for name in ("base", "mid", "summit"):
        band = step.get(name) or {}
        row += [
            band.get("p10_in"),
            band.get("p50_in"),
            band.get("p90_in"),
            _PTYPE_CODES.get(band.get("precip_type"), _UNKNOWN_PTYPE_CODE),
        ]
    return row


def build_compact_bundle(payloads_dir: Path) -> dict[str, Any]:
    """Assemble and compact the Snowfall bundle directly from ``payloads_dir``."""
    payloads_dir = Path(payloads_dir)
    manifest = _read_json(payloads_dir / "manifest.json") or {}
    scorecard = _read_json(payloads_dir / "scorecard.json") or {
        "schema_version": "1.0",
        "generated_at_utc": None,
        "notes": "",
        "rows": [],
    }

    catalog = load_pilot_catalog()
    catalog_resorts = catalog.resorts_by_slug
    order = {r.slug: i for i, r in enumerate(catalog.resorts)}

    resort_payloads: list[dict[str, Any]] = []
    resorts_dir = payloads_dir / "resorts"
    if resorts_dir.is_dir():
        for path in sorted(resorts_dir.glob("*.json")):
            data = _read_json(path)
            if isinstance(data, dict):
                resort_payloads.append(data)

    resort_payloads.sort(
        key=lambda d: (
            order.get(str(d.get("resort_slug", "")), len(order)),
            str(d.get("resort_slug", "")),
        )
    )

    resorts: list[dict[str, Any]] = []
    init_time_utc: str | None = None
    for payload in resort_payloads:
        slug = str(payload.get("resort_slug") or "")
        cat_resort = catalog_resorts.get(slug)
        if init_time_utc is None and payload.get("init_time_utc"):
            init_time_utc = str(payload["init_time_utc"])

        raw_tl = payload.get("timeline")
        timeline = [s for s in raw_tl if isinstance(s, dict)] if isinstance(raw_tl, list) else []
        resorts.append(
            {
                "resort_slug": slug,
                "name": cat_resort.name if cat_resort else payload.get("name"),
                "region": cat_resort.region if cat_resort else payload.get("region"),
                "lat": _clean_float(cat_resort.lat if cat_resort else payload.get("lat")),
                "lon": _clean_float(cat_resort.lon if cat_resort else payload.get("lon")),
                "base_ft": _clean_float(
                    cat_resort.base_ft if cat_resort else payload.get("base_ft")
                ),
                "mid_ft": _clean_float(
                    cat_resort.mid_ft if cat_resort else payload.get("mid_ft")
                ),
                "summit_ft": _clean_float(
                    cat_resort.summit_ft if cat_resort else payload.get("summit_ft")
                ),
                "init_time_utc": payload.get("init_time_utc"),
                "generated_at_utc": payload.get("generated_at_utc"),
                "metadata": payload.get("metadata", {}),
                "elevations": payload.get("elevations", {}),
                "tl": [compact_step(step) for step in timeline],
            }
        )

    if init_time_utc is None:
        init_time_utc = manifest.get("init_time_utc")
    entry_dates = [r["generated_at_utc"] for r in resorts if r.get("generated_at_utc")]
    generated_at_utc = manifest.get("generated_at_utc") or (
        max(entry_dates) if entry_dates else None
    )

    stations = [
        {
            "station_id": st.station_id,
            "name": st.name,
            "network": st.network,
            "region": st.region,
            "lat": _clean_float(st.lat),
            "lon": _clean_float(st.lon),
            "elevation_ft": _clean_float(st.elevation_ft),
            "latest_obs": None,
        }
        for st in catalog.stations
    ]

    bundle = {
        "schema_version": str(manifest.get("schema_version") or "1.0"),
        "compact": True,
        "generated_at_utc": generated_at_utc,
        "init_time_utc": init_time_utc,
        "degraded_resorts": list(manifest.get("degraded_resorts") or []),
        "resorts": resorts,
        "stations": stations,
        "scorecard": scorecard,
    }
    return sanitize_json(bundle)


def atomic_write_json(payload: Any, path: Path) -> Path:
    """Write strict compact JSON atomically via temp file + ``os.replace``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(body)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def build_kv_put_cmd(
    key: str,
    file_path: Path,
    *,
    binding: str = "HAZARDS",
    wrangler_config: Path | None = None,
    wrangler_bin: str | None = None,
) -> list[str]:
    """Construct the ``wrangler kv key put`` command for remote KV upload."""
    exe = wrangler_bin or shutil.which("wrangler") or "wrangler"
    cmd = [
        exe,
        "kv",
        "key",
        "put",
        "--binding",
        binding,
        "--remote",
        key,
        "--path",
        str(file_path),
    ]
    if wrangler_config is not None:
        cmd.extend(["--config", str(wrangler_config)])
    return cmd


def publish_ski_tracker(
    payloads_dir: Path,
    ski_tracker_dir: Path,
    *,
    store_dir: Path | None = None,
    upload_kv: bool = False,
    wrangler_config: Path | None = None,
    allow_fetch_dem: bool = True,
    binding: str = "HAZARDS",
) -> dict[str, Path]:
    """Publish compact ``bundle-fast.json`` and regional DEM JSON files atomically.

    Returns a mapping of KV key names (``snowfall:bundle-fast``, ``snowfall:dem:<region>``)
    to their written file paths. When ``upload_kv`` is True, uploads every key to
    Cloudflare KV using ``wrangler kv key put --binding HAZARDS --remote``.
    """
    out_root = Path(ski_tracker_dir) / "public" / "data" / "snowfall"
    dem_dir = out_root / "dem"
    bundle_path = out_root / "bundle-fast.json"

    bundle = build_compact_bundle(payloads_dir)
    if not bundle["resorts"]:
        raise ValueError(f"No resort payloads found under {Path(payloads_dir) / 'resorts'}")

    written: dict[str, Path] = {}
    atomic_write_json(bundle, bundle_path)
    written["snowfall:bundle-fast"] = bundle_path

    for region in sorted(REGION_DEM_BOUNDS):
        dem = load_region_dem(region, store_dir=store_dir, allow_fetch=allow_fetch_dem)
        dem_path = dem_dir / f"{region}.json"
        atomic_write_json(sanitize_json(dem), dem_path)
        written[f"snowfall:dem:{region}"] = dem_path

    if upload_kv:
        for key, file_path in written.items():
            cmd = build_kv_put_cmd(
                key,
                file_path,
                binding=binding,
                wrangler_config=wrangler_config,
            )
            subprocess.run(cmd, check=True)  # noqa: S603 - explicit argv to wrangler CLI

    return written


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Publish compact Snowfall bundle-fast.json and DEMs for ski-tracker."
    )
    parser.add_argument(
        "--payloads-dir",
        type=Path,
        default=Path("snowfall/data/payloads"),
        help="Directory containing manifest.json, scorecard.json, and resorts/*.json",
    )
    parser.add_argument(
        "--ski-tracker-dir",
        type=Path,
        default=Path("/Users/ian/Projects/ski-tracker-snow-design"),
        help="Target ski-tracker checkout root (writes under public/data/snowfall/)",
    )
    parser.add_argument(
        "--store-dir",
        type=Path,
        default=None,
        help="Optional store directory containing cached ui_dem_<region>.npz files",
    )
    parser.add_argument(
        "--no-fetch-dem",
        action="store_true",
        help="Disable AWS Terrarium network fetches and use cache/synthetic DEM fallback",
    )
    parser.add_argument(
        "--upload-kv",
        action="store_true",
        help="Upload bundle-fast.json and DEM JSON files to Cloudflare KV (HAZARDS)",
    )
    parser.add_argument(
        "--wrangler-config",
        type=Path,
        default=None,
        help="Optional path to wrangler.toml / wrangler.jsonc config file",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    written = publish_ski_tracker(
        args.payloads_dir,
        args.ski_tracker_dir,
        store_dir=args.store_dir,
        upload_kv=args.upload_kv,
        wrangler_config=args.wrangler_config,
        allow_fetch_dem=not args.no_fetch_dem,
    )
    for key, path in written.items():
        size_kb = path.stat().st_size / 1024.0
        print(f"Published {key} -> {path} ({size_kb:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
