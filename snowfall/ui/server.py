"""Zero-build local web UI server for the snowfall forecast visualization.

Serves static assets from ``snowfall/ui/static`` and exposes these JSON endpoints:

* ``GET /api/health`` -- lightweight readiness probe.
* ``GET /api/bundle`` -- full UI bundle assembled from the latest payloads plus
  optional terrain, daily observations, and ablation artifacts.
* ``GET /api/bundle-fast`` -- the same bundle with array-encoded timelines.
* ``GET /api/dem/<region>`` -- regional elevation grid for the topographic maps.

``GET /vendor/<file>`` serves third-party assets cached in ``<store_dir>/vendor``.

The server itself uses only the Python standard library (with pandas lazily used
for optional Parquet enrichment).
"""

from __future__ import annotations

import gzip
import json
import math
import mimetypes
import re
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from snowfall.catalog import load_pilot_catalog
from snowfall.ui.dem_grid import REGION_DEM_BOUNDS, load_region_dem

# Explicit content types for the UI assets so serving works even on systems
# with a sparse /etc/mime.types.
_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".map": "application/json; charset=utf-8",
}

_ABLATION_JSON_NAMES = (
    "ablation_summary.json",
    "ablation_corrdiff_wy2025_summary.json",
    "ablation_report.json",
    "ablation_decision.json",
)
_ABLATION_PARQUET_NAMES = (
    "ablation_decision.parquet",
    "ablation_summary.parquet",
)
_CONUS_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_CONUS_ID_RE = re.compile(r"^[A-Za-z0-9_]+$")


def _clean_float(value: Any) -> float | None:
    """Convert a value to a finite float, returning None for NaN/Inf/null."""
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _clean_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return int(out)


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
    # numpy scalars / pandas timestamps and similar objects.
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


def _load_terrain(store_dir: Path | None) -> dict[str, dict[str, Any]]:
    """Load per-resort terrain metrics keyed by resort slug, if available."""
    if store_dir is None:
        return {}
    path = store_dir / "terrain_features.parquet"
    if not path.exists():
        return {}
    try:
        import pandas as pd

        df = pd.read_parquet(path)
    except Exception:
        return {}

    if "entity_id" not in df.columns:
        return {}
    if "entity_type" in df.columns:
        df = df[df["entity_type"] == "resort"]

    terrain: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        slug = str(row["entity_id"])
        shelter_m = _clean_float(row.get("shelter_m"))
        shelter_index = None
        if shelter_m is not None:
            shelter_index = max(-1.0, min(1.0, shelter_m / 100.0))
        terrain[slug] = {
            "slope_deg": _clean_float(row.get("slope_deg")),
            "aspect_deg": _clean_float(row.get("aspect_deg")),
            "shelter_index": shelter_index,
        }
    return terrain


def _load_latest_observations(store_dir: Path | None) -> dict[str, dict[str, Any]]:
    """Return latest non-null daily observation per station_id (converted to US units)."""
    if store_dir is None:
        return {}
    candidates = (
        store_dir / "observations_daily.parquet",
        store_dir / "daily_obs.parquet",
    )
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        return {}
    try:
        import pandas as pd

        df = pd.read_parquet(path)
    except Exception:
        return {}

    if df.empty or "station_id" not in df.columns:
        return {}
    if "obs_time_utc" not in df.columns:
        return {}

    df = df.sort_values("obs_time_utc")
    value_cols = [
        "snow_depth_mm",
        "swe_mm",
        "snowfall_mm",
        "precip_accum_mm",
        "temp_obs_c",
        "temp_avg_c",
    ]
    present_cols = [c for c in value_cols if c in df.columns]
    if not present_cols:
        return {}

    has_any = df[present_cols].notna().any(axis=1)
    df = df[has_any]
    if df.empty:
        return {}

    # Last non-null row per station after sorting ascending by timestamp.
    latest = df.groupby("station_id", sort=False).tail(1)

    out: dict[str, dict[str, Any]] = {}
    for _, row in latest.iterrows():
        ts = row["obs_time_utc"]
        obs_date = str(ts)[:10] if ts is not None else None

        snow_depth_mm = _clean_float(row.get("snow_depth_mm"))
        swe_mm = _clean_float(row.get("swe_mm"))
        snowfall_mm = _clean_float(row.get("snowfall_mm"))
        temp_c = _clean_float(row.get("temp_obs_c"))
        if temp_c is None:
            temp_c = _clean_float(row.get("temp_avg_c"))

        out[str(row["station_id"])] = {
            "obs_date": obs_date,
            "snow_depth_in": snow_depth_mm / 25.4 if snow_depth_mm is not None else None,
            "swe_in": swe_mm / 25.4 if swe_mm is not None else None,
            "new_snow_24h_in": snowfall_mm / 25.4 if snowfall_mm is not None else None,
            "temp_f": temp_c * 9.0 / 5.0 + 32.0 if temp_c is not None else None,
        }
    return out


def _normalize_ablation_row(row: dict[str, Any]) -> dict[str, Any]:
    """Map a raw ablation row into the compact UI schema."""
    model = row.get("model") or row.get("source") or row.get("name")
    decision = row.get("decision") or row.get("recommendation")
    if decision is None and "earns_blend_weight" in row:
        decision = "INCLUDE" if bool(row.get("earns_blend_weight")) else "EXCLUDE"
    fair_crps = row.get("fair_crps_mm")
    if fair_crps is None:
        fair_crps = row.get("qsf_crps")
    baseline_crps = row.get("baseline_crps_mm")
    if baseline_crps is None:
        baseline_crps = row.get("baseline_qsf_crps")
    return {
        "model": str(model) if model is not None else None,
        "region": str(row["region"]) if row.get("region") is not None else None,
        "n": _clean_int(row.get("n")),
        "fair_crps_mm": _clean_float(fair_crps),
        "baseline_crps_mm": _clean_float(baseline_crps),
        "delta_crps_mm": _clean_float(row.get("delta_crps_mm")),
        "bss_6in": _clean_float(row.get("bss_6in")),
        "decision": str(decision) if decision is not None else None,
    }


def _load_ablation(store_dir: Path | None) -> list[dict[str, Any]]:
    if store_dir is None:
        return []
    for name in _ABLATION_JSON_NAMES:
        data = _read_json(store_dir / name)
        if data is None:
            continue
        rows = data.get("rows", data) if isinstance(data, dict) else data
        if isinstance(rows, list) and rows:
            return [
                _normalize_ablation_row(r) for r in rows if isinstance(r, dict)
            ]
    for name in _ABLATION_PARQUET_NAMES:
        path = store_dir / name
        if not path.exists():
            continue
        try:
            import pandas as pd

            df = pd.read_parquet(path)
        except Exception:  # noqa: S112 - optional enrichment, skip unreadable artifacts
            continue
        if df.empty:
            continue
        return [_normalize_ablation_row(r) for r in df.to_dict(orient="records")]
    return []


def _enrich_timeline(timeline: Any) -> list[dict[str, Any]]:
    """Sanitize timeline entries, tolerating unexpected payload shapes."""
    if not isinstance(timeline, list):
        return []
    out: list[dict[str, Any]] = []
    for entry in timeline:
        if not isinstance(entry, dict):
            continue
        item = dict(entry)
        lead = item.get("lead_hours")
        if lead is not None and _clean_int(lead) is not None:
            item["lead_hours"] = _clean_int(lead)
        out.append(item)
    return out


def build_ui_bundle(
    payloads_dir: Path,
    store_dir: Path | None = None,
) -> dict[str, Any]:
    """Assemble the complete JSON bundle consumed by the UI.

    Reads ``manifest.json``, ``scorecard.json``, and ``resorts/*.json`` from
    ``payloads_dir`` and joins them with the pilot catalog. When ``store_dir``
    is provided, optional terrain features, latest daily observations, and
    ablation summaries are merged during the build.
    """
    payloads_dir = Path(payloads_dir)
    store_dir = Path(store_dir) if store_dir is not None else None

    manifest = _read_json(payloads_dir / "manifest.json") or {}
    scorecard = _read_json(payloads_dir / "scorecard.json") or {
        "schema_version": "1.0",
        "generated_at_utc": None,
        "notes": "",
        "rows": [],
    }

    catalog = load_pilot_catalog()
    catalog_resorts = catalog.resorts_by_slug
    terrain = _load_terrain(store_dir)

    resort_payloads: list[dict[str, Any]] = []
    resorts_dir = payloads_dir / "resorts"
    if resorts_dir.is_dir():
        for path in sorted(resorts_dir.glob("*.json")):
            data = _read_json(path)
            if isinstance(data, dict):
                resort_payloads.append(data)

    # Deterministic resort order: catalog order first, then any extras sorted.
    order = {r.slug: i for i, r in enumerate(catalog.resorts)}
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

        entry: dict[str, Any] = {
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
            "terrain": terrain.get(slug),
            "init_time_utc": payload.get("init_time_utc"),
            "generated_at_utc": payload.get("generated_at_utc"),
            "metadata": payload.get("metadata", {}),
            "elevations": payload.get("elevations", {}),
            "timeline": _enrich_timeline(payload.get("timeline", [])),
        }
        resorts.append(entry)

    if init_time_utc is None:
        init_time_utc = manifest.get("init_time_utc")

    entry_dates = [r["generated_at_utc"] for r in resorts if r.get("generated_at_utc")]
    generated_at_utc = manifest.get("generated_at_utc") or (
        max(entry_dates) if entry_dates else None
    )

    latest_obs = _load_latest_observations(store_dir)
    stations: list[dict[str, Any]] = [
        {
            "station_id": st.station_id,
            "name": st.name,
            "network": st.network,
            "region": st.region,
            "lat": _clean_float(st.lat),
            "lon": _clean_float(st.lon),
            "elevation_ft": _clean_float(st.elevation_ft),
            "latest_obs": latest_obs.get(st.station_id),
        }
        for st in catalog.stations
    ]

    bundle = {
        "schema_version": str(manifest.get("schema_version") or "1.0"),
        "generated_at_utc": generated_at_utc,
        "init_time_utc": init_time_utc,
        "degraded_resorts": list(manifest.get("degraded_resorts") or []),
        "resorts": resorts,
        "stations": stations,
        "scorecard": scorecard,
        "ablation": _load_ablation(store_dir),
    }
    return sanitize_json(bundle)


# Codes used in the compact timeline; app.js holds the matching decode tables.
_PTYPE_CODES = {"snow": 0, "mix": 1, "rain": 2}
_UNKNOWN_PTYPE_CODE = 3
_RISK_CODES = {"low": 0, "moderate": 1, "high": 2}


def _compact_step(step: dict[str, Any]) -> list[Any]:
    """Encode one timeline step as the 19-element array decoded by app.js."""
    row = [
        step.get("lead_hours"),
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


def compact_ui_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    """Shrink a UI bundle by replacing each verbose ``timeline`` with ``tl`` arrays.

    ``valid_end_utc`` is dropped because it equals ``init_time_utc`` plus
    ``lead_hours``.
    """
    resorts = []
    for resort in bundle["resorts"]:
        entry = {k: v for k, v in resort.items() if k != "timeline"}
        entry["tl"] = [_compact_step(step) for step in resort["timeline"]]
        resorts.append(entry)
    return {**bundle, "compact": True, "resorts": resorts}


def _content_type_for(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in _CONTENT_TYPES:
        return _CONTENT_TYPES[suffix]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


class _UIServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        payloads_dir: Path,
        store_dir: Path | None,
        static_dir: Path,
        conus_dir: Path | None = None,
    ) -> None:
        super().__init__(server_address, _UIRequestHandler)
        self.payloads_dir = Path(payloads_dir)
        self.store_dir = Path(store_dir) if store_dir is not None else None
        self.vendor_dir = (
            (self.store_dir / "vendor").resolve() if self.store_dir is not None else None
        )
        if conus_dir is not None:
            self.conus_dir: Path | None = Path(conus_dir).resolve()
        elif self.store_dir is not None:
            self.conus_dir = (self.store_dir / "conus").resolve()
        else:
            self.conus_dir = (self.payloads_dir.parent / "conus").resolve()
        self.static_dir = Path(static_dir).resolve()
        self.bundle_lock = threading.Lock()


class _UIRequestHandler(BaseHTTPRequestHandler):
    server: _UIServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep the console quiet; serve_ui prints the URL once.
        return

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        head_only: bool = False,
        cache_control: str = "no-store",
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        if not head_only:
            self.wfile.write(body)

    def _send_json(
        self,
        status: int,
        payload: Any,
        *,
        head_only: bool = False,
        cache_control: str = "no-store",
    ) -> None:
        body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
        self._send_bytes(
            status,
            body,
            "application/json; charset=utf-8",
            head_only=head_only,
            cache_control=cache_control,
        )

    def _route_path(self) -> str:
        raw = urlsplit(self.path).path
        return unquote(raw)

    def _accepts_gzip(self) -> bool:
        header = self.headers.get("Accept-Encoding", "")
        for part in header.split(","):
            tokens = part.strip().lower().split(";")
            if tokens[0].strip() != "gzip":
                continue
            for param in tokens[1:]:
                param = param.strip()
                if param.startswith("q="):
                    try:
                        return float(param[2:]) > 0.0
                    except ValueError:
                        return False
            return True
        return False

    def _resolve_conus_cycle_dir(self) -> Path | None:
        conus_dir = self.server.conus_dir
        if conus_dir is None or not conus_dir.is_dir():
            return None
        latest = _read_json(conus_dir / "latest.json")
        if not isinstance(latest, dict):
            return None
        rel = latest.get("path")
        if (not isinstance(rel, str) or not rel) and isinstance(latest.get("cycle_id"), str):
            rel = f"cycles/{latest['cycle_id']}"
        if not isinstance(rel, str) or not rel:
            return None
        status, cycle_dir = self._resolve_under(conus_dir, rel)
        if status != HTTPStatus.OK or cycle_dir is None or not cycle_dir.is_dir():
            return None
        return cycle_dir

    def _serve_conus_json(
        self,
        cycle_dir: Path,
        rel_path: str,
        *,
        head_only: bool,
        cache_control: str = "public, max-age=60, stale-while-revalidate=300",
    ) -> None:
        status, target = self._resolve_under(cycle_dir, rel_path)
        if status != HTTPStatus.OK or target is None:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_path"},
                head_only=head_only,
            )
            return
        if not target.is_file():
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "not_found", "path": rel_path},
                head_only=head_only,
            )
            return
        try:
            body = target.read_bytes()
        except OSError:
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "not_found", "path": rel_path},
                head_only=head_only,
            )
            return
        self._send_bytes(
            HTTPStatus.OK,
            body,
            "application/json; charset=utf-8",
            head_only=head_only,
            cache_control=cache_control,
        )

    def _handle_conus_api(self, route: str, *, head_only: bool) -> bool:
        if not route.startswith("/api/conus/"):
            return False
        sub = route.removeprefix("/api/conus/")

        if sub == "scorecard":
            store_dir = self.server.store_dir
            scorecard_path = Path(store_dir) / "na_scorecard.json" if store_dir is not None else None
            if scorecard_path is None or not scorecard_path.is_file():
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "not_found", "path": "na_scorecard.json"},
                    head_only=head_only,
                )
                return True
            try:
                body = scorecard_path.read_bytes()
            except OSError:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "not_found", "path": "na_scorecard.json"},
                    head_only=head_only,
                )
                return True
            self._send_bytes(
                HTTPStatus.OK,
                body,
                "application/json; charset=utf-8",
                head_only=head_only,
                cache_control="public, max-age=60, stale-while-revalidate=300",
            )
            return True

        if sub in ("manifest", "summary"):
            cycle_dir = self._resolve_conus_cycle_dir()
            if cycle_dir is None:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "conus_unavailable"},
                    head_only=head_only,
                )
                return True
            self._serve_conus_json(cycle_dir, f"{sub}.json", head_only=head_only)
            return True

        if sub.startswith("resort/"):
            slug = sub.removeprefix("resort/")
            if (
                "/" in slug
                or "\\" in slug
                or "\x00" in slug
                or ".." in slug
                or not _CONUS_SLUG_RE.match(slug)
            ):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "invalid_resort_slug"},
                    head_only=head_only,
                )
                return True
            cycle_dir = self._resolve_conus_cycle_dir()
            if cycle_dir is None:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "conus_unavailable"},
                    head_only=head_only,
                )
                return True
            self._serve_conus_json(cycle_dir, f"resorts/{slug}.json", head_only=head_only)
            return True

        if sub.startswith("grid/"):
            tail = sub.removeprefix("grid/")
            parts = tail.split("/")
            if len(parts) != 2 or not parts[1].endswith(".bin"):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "invalid_grid_path"},
                    head_only=head_only,
                )
                return True
            grid_id, layer_bin = parts
            layer = layer_bin.removesuffix(".bin")
            if not _CONUS_ID_RE.match(grid_id) or not _CONUS_ID_RE.match(layer):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "invalid_grid_path"},
                    head_only=head_only,
                )
                return True
            cycle_dir = self._resolve_conus_cycle_dir()
            if cycle_dir is None:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "conus_unavailable"},
                    head_only=head_only,
                )
                return True
            status, target = self._resolve_under(cycle_dir, f"{grid_id}/{layer}.bin.gz")
            if status != HTTPStatus.OK or target is None:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "invalid_grid_path"},
                    head_only=head_only,
                )
                return True
            if not target.is_file():
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "not_found", "path": route},
                    head_only=head_only,
                )
                return True
            try:
                gz_bytes = target.read_bytes()
            except OSError:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "not_found", "path": route},
                    head_only=head_only,
                )
                return True
            cache_control = "public, max-age=86400, immutable"
            if self._accepts_gzip():
                self._send_bytes(
                    HTTPStatus.OK,
                    gz_bytes,
                    "application/octet-stream",
                    head_only=head_only,
                    cache_control=cache_control,
                    extra_headers={
                        "Content-Encoding": "gzip",
                        "Vary": "Accept-Encoding",
                    },
                )
            else:
                try:
                    raw_bytes = gzip.decompress(gz_bytes)
                except OSError:
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"error": "corrupt_grid_blob"},
                        head_only=head_only,
                    )
                    return True
                self._send_bytes(
                    HTTPStatus.OK,
                    raw_bytes,
                    "application/octet-stream",
                    head_only=head_only,
                    cache_control=cache_control,
                    extra_headers={"Vary": "Accept-Encoding"},
                )
            return True

        self._send_json(
            HTTPStatus.NOT_FOUND,
            {"error": "not_found", "path": route},
            head_only=head_only,
        )
        return True

    def _handle_api(self, route: str, *, head_only: bool) -> bool:
        if route == "/api/health":
            with self.server.bundle_lock:
                bundle = build_ui_bundle(
                    self.server.payloads_dir, self.server.store_dir
                )
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "resorts": len(bundle.get("resorts", [])),
                    "stations": len(bundle.get("stations", [])),
                    "generated_at_utc": bundle.get("generated_at_utc"),
                },
                head_only=head_only,
            )
            return True
        if route in ("/api/bundle", "/api/bundle-fast"):
            with self.server.bundle_lock:
                bundle = build_ui_bundle(
                    self.server.payloads_dir, self.server.store_dir
                )
            if route == "/api/bundle-fast":
                bundle = compact_ui_bundle(bundle)
            self._send_json(HTTPStatus.OK, bundle, head_only=head_only)
            return True
        prefix, _, region = route.rpartition("/")
        if prefix == "/api/dem" and region in REGION_DEM_BOUNDS:
            self._send_json(
                HTTPStatus.OK,
                load_region_dem(region, store_dir=self.server.store_dir),
                head_only=head_only,
                cache_control="public, max-age=3600",
            )
            return True
        if route.startswith("/api/dem/"):
            parts = route[len("/api/dem/") :].split("/")
            if len(parts) == 3 and all(p.isdigit() for p in parts):
                z, x, y = (int(p) for p in parts)
                if 0 <= z <= 12 and 0 <= x < (1 << z) and 0 <= y < (1 << z):
                    self.send_response(HTTPStatus.FOUND)
                    self.send_header(
                        "Location",
                        f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png",
                    )
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.end_headers()
                    return True
        if self._handle_conus_api(route, head_only=head_only):
            return True
        if route.startswith("/api/"):
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "not_found", "path": route},
                head_only=head_only,
            )
            return True
        return False

    @staticmethod
    def _resolve_under(root: Path, rel: str) -> tuple[int, Path | None]:
        """Resolve a relative URL path safely inside the resolved directory ``root``."""
        if "\x00" in rel or "\\" in rel:
            return HTTPStatus.FORBIDDEN, None
        parts = [p for p in rel.split("/") if p not in ("", ".")]
        if any(p == ".." for p in parts):
            return HTTPStatus.FORBIDDEN, None
        candidate = (root / Path(*parts)).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            return HTTPStatus.FORBIDDEN, None
        return HTTPStatus.OK, candidate

    def _serve_static(self, route: str, *, head_only: bool) -> None:
        rel = route.lstrip("/") or "index.html"
        root = self.server.static_dir
        cache_control = "no-store"
        if self.server.vendor_dir is not None and rel.startswith("vendor/"):
            rel = rel.removeprefix("vendor/")
            root = self.server.vendor_dir
            cache_control = "public, max-age=31536000, immutable"
        status, path = self._resolve_under(root, rel)
        if path is None:
            body = b"Forbidden\n" if status == HTTPStatus.FORBIDDEN else b"Not Found\n"
            self._send_bytes(status, body, "text/plain; charset=utf-8", head_only=head_only)
            return
        if not path.is_file():
            self._send_bytes(
                HTTPStatus.NOT_FOUND,
                b"Not Found\n",
                "text/plain; charset=utf-8",
                head_only=head_only,
            )
            return
        try:
            body = path.read_bytes()
        except OSError:
            self._send_bytes(
                HTTPStatus.NOT_FOUND,
                b"Not Found\n",
                "text/plain; charset=utf-8",
                head_only=head_only,
            )
            return
        self._send_bytes(
            HTTPStatus.OK,
            body,
            _content_type_for(path),
            head_only=head_only,
            cache_control=cache_control,
        )

    def _dispatch(self, *, head_only: bool) -> None:
        route = self._route_path()
        if self._handle_api(route, head_only=head_only):
            return
        self._serve_static(route, head_only=head_only)

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch(head_only=False)

    def do_HEAD(self) -> None:  # noqa: N802
        self._dispatch(head_only=True)


def create_ui_server(
    payloads_dir: Path,
    store_dir: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    static_dir: Path | None = None,
    conus_dir: Path | None = None,
) -> ThreadingHTTPServer:
    """Create (but do not start) the threaded UI HTTP server."""
    resolved_static = (
        Path(static_dir).resolve()
        if static_dir is not None
        else Path(__file__).resolve().parent / "static"
    )
    return _UIServer(
        (host, port),
        payloads_dir=Path(payloads_dir),
        store_dir=store_dir,
        static_dir=resolved_static,
        conus_dir=conus_dir,
    )


def serve_ui(
    payloads_dir: Path,
    store_dir: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    static_dir: Path | None = None,
    open_browser: bool = False,
    conus_dir: Path | None = None,
) -> None:
    """Start the UI server and block until interrupted."""
    server = create_ui_server(
        payloads_dir=payloads_dir,
        store_dir=store_dir,
        host=host,
        port=port,
        static_dir=static_dir,
        conus_dir=conus_dir,
    )
    bound_host, bound_port = server.server_address[:2]
    display_host = "127.0.0.1" if bound_host in ("0.0.0.0", "") else bound_host  # noqa: S104
    url = f"http://{display_host}:{bound_port}/"
    print(f"Serving snowfall UI at {url} (payloads: {payloads_dir})")
    if open_browser:
        threading.Timer(0.2, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
