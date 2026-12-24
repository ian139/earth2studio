"""Standalone publisher exporting split Snowfall Studio bundles & DEMs for ski-tracker.

Builds the Phase 4 split layout into ``<ski-tracker-dir>/public/data/snowfall/``:
- ``index.json`` (schema v2.0 summary index + region metadata)
- ``regions/<region>.json`` (compact 19-element ``tl`` timeline array per region)
- ``dem/<region>.json`` (regional Terrarium DEM JSON for each region present)

Writes all files atomically and optionally uploads ``snowfall:index``,
``snowfall:region:<region>``, and ``snowfall:dem:<region>`` to Cloudflare KV
(``HAZARDS``) via chunked ``wrangler kv bulk put``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Sequence

from snowfall.catalog import load_pilot_catalog
from snowfall.ui.dem_grid import REGION_DEM_BOUNDS, load_region_dem

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "2.0"
_PTYPE_CODES = {"snow": 0, "mix": 1, "rain": 2}
_UNKNOWN_PTYPE_CODE = 3
_RISK_CODES = {"low": 0, "moderate": 1, "high": 2}
_DEFAULT_MAX_BULK_BYTES = 10 * 1024 * 1024  # 10 MiB, well under Cloudflare KV bulk limit

_PILOT_CALIBRATED_FALLBACK = frozenset({"wasatch", "green_mountains"})
_FALLBACK_REGION_META: dict[str, dict[str, Any]] = {
    "wasatch": {
        "name": "Wasatch",
        "tz": "America/Denver",
        "calibrated": True,
        "bounds": REGION_DEM_BOUNDS["wasatch"],
    },
    "green_mountains": {
        "name": "Green Mountains",
        "tz": "America/New_York",
        "calibrated": True,
        "bounds": REGION_DEM_BOUNDS["green_mountains"],
    },
}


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


def _get_region_spec(region_id: str) -> dict[str, Any]:
    """Return region metadata dict from ``snowfall.regions`` or pilot fallback."""
    try:
        from snowfall.regions import NA_REGIONS
    except ImportError:
        NA_REGIONS = None

    if NA_REGIONS and region_id in NA_REGIONS:
        spec = NA_REGIONS[region_id]
        return {
            "id": spec.id,
            "name": spec.name,
            "tz": spec.tz,
            "calibrated": bool(spec.calibrated),
            "bounds": [list(spec.bounds[0]), list(spec.bounds[1])],
        }

    fb = _FALLBACK_REGION_META.get(region_id)
    if fb is not None:
        return {
            "id": region_id,
            "name": fb["name"],
            "tz": fb["tz"],
            "calibrated": bool(fb["calibrated"]),
            "bounds": [list(fb["bounds"][0]), list(fb["bounds"][1])],
        }

    bounds = REGION_DEM_BOUNDS.get(region_id, ((0.0, 0.0), (0.0, 0.0)))
    return {
        "id": region_id,
        "name": region_id.replace("_", " ").title(),
        "tz": "UTC",
        "calibrated": region_id in _PILOT_CALIBRATED_FALLBACK,
        "bounds": [list(bounds[0]), list(bounds[1])],
    }


def _load_dem_for_region(
    region_id: str,
    *,
    store_dir: Path | None = None,
    allow_fetch: bool = True,
) -> dict[str, Any]:
    """Load regional DEM via ``load_na_region_dem``, falling back to pilot ``dem_grid``."""
    try:
        from snowfall.regions import load_na_region_dem
    except ImportError:
        return load_region_dem(region_id, store_dir=store_dir, allow_fetch=allow_fetch)
    return load_na_region_dem(region_id, store_dir=store_dir, allow_fetch=allow_fetch)


def compact_step(step: dict[str, Any]) -> list[Any]:
    """Encode one timeline step as the 19-element array decoded by ski-tracker."""
    lead = _clean_int(step.get("lead_hours"))
    row: list[Any] = [
        lead if lead is not None else step.get("lead_hours"),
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


def compute_snow_summary(timeline: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Compute cumulative ``mid.p50_in`` totals through 24h, 72h, 7d (168h), and 15d (360h)."""
    totals = {"snow24h_in": 0.0, "snow72h_in": 0.0, "snow7d_in": 0.0, "snow15d_in": 0.0}
    horizons = (
        ("snow24h_in", 24),
        ("snow72h_in", 72),
        ("snow7d_in", 168),
        ("snow15d_in", 360),
    )
    for step in timeline:
        lead = _clean_int(step.get("lead_hours"))
        if lead is None:
            continue
        mid = step.get("mid") or {}
        p50 = _clean_float(mid.get("p50_in")) or 0.0
        for key, max_lead in horizons:
            if lead <= max_lead:
                totals[key] += p50
    return {k: round(v, 1) for k, v in totals.items()}


def _load_promoted_regions(scorecard_data: Any) -> set[str]:
    """Extract promoted region IDs from a parsed scorecard JSON object."""
    if not isinstance(scorecard_data, dict):
        return set()
    regions = scorecard_data.get("regions")
    if not isinstance(regions, list):
        return set()
    return {
        str(r["region"])
        for r in regions
        if isinstance(r, dict) and r.get("promoted") and r.get("region")
    }


def build_split_payloads(
    payloads_dir: Path,
    *,
    promoted_regions: set[str] | frozenset[str] = frozenset(),
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Assemble ``index.json`` and per-region compact bundles from ``payloads_dir``.

    Returns ``(index_payload, region_bundles_by_id)``.
    """
    payloads_dir = Path(payloads_dir)
    manifest = _read_json(payloads_dir / "manifest.json") or {}
    manifest_degraded = {str(s) for s in (manifest.get("degraded_resorts") or [])}

    catalog = load_pilot_catalog()
    catalog_resorts = dict(catalog.resorts_by_slug)
    order = {r.slug: i for i, r in enumerate(catalog.resorts)}
    try:
        from snowfall.catalog_na import load_na_catalog

        for r in load_na_catalog(allow_elevation_fetch=False):
            catalog_resorts.setdefault(r.slug, r)
            order.setdefault(r.slug, len(order))
    except Exception:
        logger.warning(
            "Failed to load NA catalog; continuing with pilot catalog only",
            exc_info=True,
        )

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

    by_region: dict[str, list[dict[str, Any]]] = {}
    degraded_by_region: dict[str, list[str]] = {}
    resort_summaries: dict[str, dict[str, Any]] = {}
    init_time_utc: str | None = None
    entry_dates: list[str] = []

    for payload in resort_payloads:
        slug = str(payload.get("resort_slug") or "")
        if not slug:
            continue
        cat_resort = catalog_resorts.get(slug)
        region_id = str(
            (cat_resort.region if cat_resort else None) or payload.get("region") or "unknown"
        )
        region_spec = _get_region_spec(region_id)

        if init_time_utc is None and payload.get("init_time_utc"):
            init_time_utc = str(payload["init_time_utc"])
        if payload.get("generated_at_utc"):
            entry_dates.append(str(payload["generated_at_utc"]))

        raw_tl = payload.get("timeline")
        timeline = [s for s in raw_tl if isinstance(s, dict)] if isinstance(raw_tl, list) else []
        metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
        is_degraded = bool(metadata.get("degraded")) or (slug in manifest_degraded)

        compact_resort = {
            "resort_slug": slug,
            "name": cat_resort.name if cat_resort else payload.get("name"),
            "region": region_id,
            "lat": _clean_float(cat_resort.lat if cat_resort else payload.get("lat")),
            "lon": _clean_float(cat_resort.lon if cat_resort else payload.get("lon")),
            "base_ft": _clean_float(cat_resort.base_ft if cat_resort else payload.get("base_ft")),
            "mid_ft": _clean_float(cat_resort.mid_ft if cat_resort else payload.get("mid_ft")),
            "summit_ft": _clean_float(
                cat_resort.summit_ft if cat_resort else payload.get("summit_ft")
            ),
            "init_time_utc": payload.get("init_time_utc"),
            "generated_at_utc": payload.get("generated_at_utc"),
            "metadata": metadata,
            "elevations": payload.get("elevations", {}),
            "tl": [compact_step(step) for step in timeline],
        }
        by_region.setdefault(region_id, []).append(compact_resort)
        if is_degraded:
            degraded_by_region.setdefault(region_id, []).append(slug)

        summary = compute_snow_summary(timeline)
        resort_summaries[slug] = {
            "region": region_id,
            "calibrated": region_spec["calibrated"],
            "promoted": bool(region_id in promoted_regions),
            "degraded": is_degraded,
            **summary,
        }

    if init_time_utc is None:
        init_time_utc = manifest.get("init_time_utc")
    generated_at_utc = manifest.get("generated_at_utc") or (
        max(entry_dates) if entry_dates else None
    )

    regions_list: list[dict[str, Any]] = []
    region_bundles: dict[str, dict[str, Any]] = {}
    for region_id in sorted(by_region):
        spec = _get_region_spec(region_id)
        resorts = by_region[region_id]
        regions_list.append(
            {
                **spec,
                "promoted": bool(region_id in promoted_regions),
                "resort_count": len(resorts),
            }
        )
        region_bundles[region_id] = sanitize_json(
            {
                "schema_version": SCHEMA_VERSION,
                "compact": True,
                "region": region_id,
                "calibrated": spec["calibrated"],
                "generated_at_utc": generated_at_utc,
                "init_time_utc": init_time_utc,
                "degraded_resorts": degraded_by_region.get(region_id, []),
                "resorts": resorts,
            }
        )

    index_payload = sanitize_json(
        {
            "schema_version": SCHEMA_VERSION,
            "generated_at_utc": generated_at_utc,
            "init_time_utc": init_time_utc,
            "regions": regions_list,
            "resorts": resort_summaries,
        }
    )
    return index_payload, region_bundles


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


def chunk_kv_bulk_entries(
    entries: dict[str, Path],
    *,
    max_bytes: int = _DEFAULT_MAX_BULK_BYTES,
) -> list[list[dict[str, str]]]:
    """Read KV key/path pairs and split into bulk-put chunks bounded by ``max_bytes``."""
    chunks: list[list[dict[str, str]]] = []
    current: list[dict[str, str]] = []
    current_bytes = 2  # []

    for key, file_path in entries.items():
        value = file_path.read_text(encoding="utf-8")
        item = {"key": key, "value": value}
        item_bytes = len(json.dumps(item, separators=(",", ":")).encode("utf-8")) + 1
        if current and current_bytes + item_bytes > max_bytes:
            chunks.append(current)
            current = []
            current_bytes = 2
        current.append(item)
        current_bytes += item_bytes

    if current:
        chunks.append(current)
    return chunks


def build_kv_bulk_put_cmd(
    bulk_file_path: Path,
    *,
    binding: str = "HAZARDS",
    wrangler_config: Path | None = None,
    wrangler_bin: str | None = None,
) -> list[str]:
    """Construct the ``wrangler kv bulk put`` command for remote KV upload."""
    exe = wrangler_bin or shutil.which("wrangler") or "wrangler"
    cmd = [
        exe,
        "kv",
        "bulk",
        "put",
        "--binding",
        binding,
        "--remote",
        str(bulk_file_path),
    ]
    if wrangler_config is not None:
        cmd.extend(["--config", str(wrangler_config)])
    return cmd


def publish_ski_tracker(
    payloads_dir: Path,
    ski_tracker_dir: Path,
    *,
    store_dir: Path | None = None,
    scorecard_path: Path | None = None,
    upload_kv: bool = False,
    wrangler_config: Path | None = None,
    allow_fetch_dem: bool = True,
    binding: str = "HAZARDS",
    max_bulk_bytes: int = _DEFAULT_MAX_BULK_BYTES,
) -> dict[str, Path]:
    """Publish split ``index.json``, ``regions/<r>.json``, ``dem/<r>.json``, and optional ``scorecard.json`` atomically.

    Returns a mapping of KV key names (``snowfall:index``, ``snowfall:region:<region>``,
    ``snowfall:dem:<region>``, and ``snowfall:scorecard`` when present) to their written file paths.
    When ``upload_kv`` is True, uploads all keys to Cloudflare KV using chunked ``wrangler kv bulk put``.
    """
    out_root = Path(ski_tracker_dir) / "public" / "data" / "snowfall"
    regions_dir = out_root / "regions"
    dem_dir = out_root / "dem"
    index_path = out_root / "index.json"

    scorecard_data: Any | None = None
    if scorecard_path is not None:
        scorecard_data = _read_json(Path(scorecard_path))
    promoted_regions = _load_promoted_regions(scorecard_data)

    index_payload, region_bundles = build_split_payloads(
        payloads_dir,
        promoted_regions=promoted_regions,
    )
    if not region_bundles:
        raise ValueError(f"No resort payloads found under {Path(payloads_dir) / 'resorts'}")

    written: dict[str, Path] = {}
    atomic_write_json(index_payload, index_path)
    written["snowfall:index"] = index_path

    if isinstance(scorecard_data, dict):
        scorecard_out_path = out_root / "scorecard.json"
        atomic_write_json(sanitize_json(scorecard_data), scorecard_out_path)
        written["snowfall:scorecard"] = scorecard_out_path

    for region_id in sorted(region_bundles):
        region_path = regions_dir / f"{region_id}.json"
        atomic_write_json(region_bundles[region_id], region_path)
        written[f"snowfall:region:{region_id}"] = region_path

    for region_id in sorted(region_bundles):
        dem = _load_dem_for_region(region_id, store_dir=store_dir, allow_fetch=allow_fetch_dem)
        dem_path = dem_dir / f"{region_id}.json"
        atomic_write_json(sanitize_json(dem), dem_path)
        written[f"snowfall:dem:{region_id}"] = dem_path

    if upload_kv:
        chunks = chunk_kv_bulk_entries(written, max_bytes=max_bulk_bytes)
        with tempfile.TemporaryDirectory(prefix="snowfall-kv-bulk-") as tmp_dir:
            for idx, chunk in enumerate(chunks):
                bulk_path = Path(tmp_dir) / f"bulk-{idx}.json"
                atomic_write_json(chunk, bulk_path)
                cmd = build_kv_bulk_put_cmd(
                    bulk_path,
                    binding=binding,
                    wrangler_config=wrangler_config,
                )
                subprocess.run(cmd, check=True)  # noqa: S603 - explicit argv to wrangler CLI

    return written


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Publish split Snowfall index, regional bundles, and DEMs for ski-tracker."
    )
    parser.add_argument(
        "--payloads-dir",
        type=Path,
        default=Path("snowfall/data/payloads"),
        help="Directory containing manifest.json and resorts/*.json",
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
        "--scorecard-path",
        type=Path,
        default=None,
        help="Optional regional scorecard JSON to publish and use for promotion flags",
    )
    parser.add_argument(
        "--no-fetch-dem",
        action="store_true",
        help="Disable AWS Terrarium network fetches and use cache/synthetic DEM fallback",
    )
    parser.add_argument(
        "--upload-kv",
        action="store_true",
        help="Upload index, regional bundles, and DEMs to Cloudflare KV (HAZARDS) via bulk put",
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
        scorecard_path=args.scorecard_path,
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
