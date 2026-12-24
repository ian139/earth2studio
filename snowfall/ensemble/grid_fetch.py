"""Direct NOAA GRIB2 .idx byte-range multi-model grid fetcher for North American resorts.

Fetches NBM 2.5 km (0-240 h), HRRR 3 km (0-48 h), and GEFS 0.5 deg ensemble (0-360 h)
directly from public NOAA AWS S3 buckets via HTTP Range requests against `.idx` sidecars,
with zero Open-Meteo API calls.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import httpx
import numpy as np
import pandas as pd
import pygrib
from scipy.spatial import cKDTree

from snowfall.catalog import PilotResort, load_pilot_catalog
from snowfall.ensemble.calibrate import EMOSCalibrator, apply_live_calibration
from snowfall.ensemble.elevation import FT_TO_M
from snowfall.ensemble.stitch import STALE_FEED_AGE_H, stitch_ensembles
from snowfall.serve.payload import (
    SCHEMA_VERSION,
    build_resort_payload,
    validate_resort_payload,
)

try:
    from snowfall.regions import PILOT_CALIBRATED_REGIONS
except ImportError:  # pragma: no cover - fallback when regions.py is absent
    PILOT_CALIBRATED_REGIONS = frozenset({"wasatch", "green_mountains"})

log = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6371.0088
SYNOPTIC_CYCLE_HOURS: tuple[int, ...] = (0, 6, 12, 18)

NBM_MODEL_KEY = "ncep_nbm_conus"
HRRR_MODEL_KEY = "ncep_hrrr_conus"
GEFS_MODEL_KEY = "gefs_0p5"

NBM_LEAD_HOURS: tuple[int, ...] = tuple(range(6, 241, 6))
HRRR_LEAD_HOURS: tuple[int, ...] = tuple(range(6, 49, 6))
GEFS_LEAD_HOURS: tuple[int, ...] = tuple(range(6, 361, 6))


# ---------------------------------------------------------------------------
# URL builders
# ---------------------------------------------------------------------------


def nbm_url(cycle_utc: pd.Timestamp, lead_hour: int) -> str:
    ymd = cycle_utc.strftime("%Y%m%d")
    hh = cycle_utc.strftime("%H")
    return (
        f"https://noaa-nbm-grib2-pds.s3.amazonaws.com/"
        f"blend.{ymd}/{hh}/core/blend.t{hh}z.core.f{lead_hour:03d}.co.grib2"
    )


def hrrr_url(cycle_utc: pd.Timestamp, lead_hour: int) -> str:
    ymd = cycle_utc.strftime("%Y%m%d")
    hh = cycle_utc.strftime("%H")
    return (
        f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/"
        f"hrrr.{ymd}/conus/hrrr.t{hh}z.wrfsfcf{lead_hour:02d}.grib2"
    )


def gefs_url(cycle_utc: pd.Timestamp, member: str, lead_hour: int) -> str:
    ymd = cycle_utc.strftime("%Y%m%d")
    hh = cycle_utc.strftime("%H")
    return (
        f"https://noaa-gefs-pds.s3.amazonaws.com/"
        f"gefs.{ymd}/{hh}/atmos/pgrb2ap5/ge{member}.t{hh}z.pgrb2a.0p50.f{lead_hour:03d}"
    )


def gefs_member_names(n_gefs_members: int = 11) -> list[str]:
    """Return GEFS member prefixes: `c00` plus `p01..p{N-1}`."""
    n = max(1, min(31, int(n_gefs_members)))
    return ["c00", *(f"p{i:02d}" for i in range(1, n))]


# ---------------------------------------------------------------------------
# GRIB2 .idx parsing & field selection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IdxEntry:
    """Single message entry parsed from a NOAA GRIB2 `.idx` inventory file."""

    msg_num: int
    start_byte: int
    end_byte: int | None
    date_str: str
    var: str
    level: str
    forecast: str
    raw_line: str


def parse_grib_idx(idx_text: str) -> list[IdxEntry]:
    """Parse a NOAA GRIB2 `.idx` sidecar into byte-range `IdxEntry` records."""
    raw_rows: list[tuple[int, int, str, str, str, str, str]] = []
    for line in idx_text.splitlines():
        s = line.strip()
        if not s:
            continue
        parts = s.split(":")
        if len(parts) < 6:
            continue
        try:
            msg_num = int(parts[0])
            start_byte = int(parts[1])
        except ValueError:
            continue
        date_str = parts[2]
        var = parts[3]
        level = parts[4]
        forecast = parts[5]
        raw_rows.append((msg_num, start_byte, date_str, var, level, forecast, s))

    entries: list[IdxEntry] = []
    for i, (msg_num, start_byte, date_str, var, level, forecast, raw) in enumerate(raw_rows):
        end_byte: int | None = None
        if i + 1 < len(raw_rows):
            next_start = raw_rows[i + 1][1]
            if next_start > start_byte:
                end_byte = next_start - 1
        entries.append(
            IdxEntry(
                msg_num=msg_num,
                start_byte=start_byte,
                end_byte=end_byte,
                date_str=date_str,
                var=var,
                level=level,
                forecast=forecast,
                raw_line=raw,
            )
        )
    return entries


def _is_prob_or_std(entry: IdxEntry) -> bool:
    raw = entry.raw_line.lower()
    return ("prob" in raw) or ("std" in raw) or ("%" in raw) or ("ens std" in raw)


def select_nbm_entries(entries: Sequence[IdxEntry], lead_hour: int) -> dict[str, IdxEntry]:
    """Select NBM 2.5 km fields (`qpf`, `snow`, `t2m`, `rh2m`, `gust`, `snowlvl`)."""
    selected: dict[str, IdxEntry] = {}
    scores: dict[str, int] = {}

    def _consider(key: str, entry: IdxEntry, score: int) -> None:
        if score > scores.get(key, 0):
            scores[key] = score
            selected[key] = entry

    step_re = re.compile(rf"\b{max(0, lead_hour - 6)}-{lead_hour} hour acc\b", re.IGNORECASE)
    for e in entries:
        if _is_prob_or_std(e):
            continue
        fc = e.forecast
        if e.var == "APCP" and e.level == "surface":
            if step_re.search(fc):
                _consider("qpf", e, 100)
            elif "6 hour acc" in fc.lower():
                _consider("qpf", e, 80)
            elif "hour acc" in fc.lower():
                _consider("qpf", e, 40)
        elif e.var == "ASNOW" and e.level == "surface":
            if step_re.search(fc):
                _consider("snow", e, 100)
            elif "6 hour acc" in fc.lower():
                _consider("snow", e, 80)
            elif "hour acc" in fc.lower():
                _consider("snow", e, 40)
        elif e.var == "TMP" and e.level == "2 m above ground":
            _consider("t2m", e, 100 if "fcst" in fc.lower() else 60)
        elif e.var == "RH" and e.level == "2 m above ground":
            _consider("rh2m", e, 100 if "fcst" in fc.lower() else 60)
        elif e.var == "GUST" and e.level == "surface":
            _consider("gust", e, 100 if "fcst" in fc.lower() else 60)
        elif e.var == "SNOWLVL":
            _consider("snowlvl", e, 100 if "fcst" in fc.lower() else 60)
    return selected


def select_hrrr_entries(entries: Sequence[IdxEntry], lead_hour: int) -> dict[str, IdxEntry]:
    """Select HRRR 3 km fields (`qpf`, `snow`, `t2m`, `rh2m`, `gust`)."""
    selected: dict[str, IdxEntry] = {}
    scores: dict[str, int] = {}

    def _consider(key: str, entry: IdxEntry, score: int) -> None:
        if score > scores.get(key, 0):
            scores[key] = score
            selected[key] = entry

    cum_re = re.compile(rf"\b0-{lead_hour} hour acc\b", re.IGNORECASE)
    for e in entries:
        fc = e.forecast
        if e.var == "APCP" and e.level == "surface":
            if cum_re.search(fc):
                _consider("qpf", e, 100)
            elif "hour acc" in fc.lower():
                _consider("qpf", e, 50)
        elif e.var == "ASNOW" and e.level == "surface":
            if cum_re.search(fc):
                _consider("snow", e, 100)
            elif "hour acc" in fc.lower():
                _consider("snow", e, 50)
        elif e.var == "TMP" and e.level == "2 m above ground":
            _consider("t2m", e, 100)
        elif e.var == "RH" and e.level == "2 m above ground":
            _consider("rh2m", e, 100)
        elif e.var == "GUST" and e.level == "surface":
            _consider("gust", e, 100)
    return selected


def select_gefs_entries(entries: Sequence[IdxEntry], lead_hour: int) -> dict[str, IdxEntry]:
    """Select GEFS 0.5 deg fields (`qpf`, `t2m`, `rh2m`, `weasd`)."""
    selected: dict[str, IdxEntry] = {}
    scores: dict[str, int] = {}

    def _consider(key: str, entry: IdxEntry, score: int) -> None:
        if score > scores.get(key, 0):
            scores[key] = score
            selected[key] = entry

    step_re = re.compile(rf"\b{max(0, lead_hour - 6)}-{lead_hour} hour acc\b", re.IGNORECASE)
    for e in entries:
        fc = e.forecast
        if e.var == "APCP" and e.level == "surface":
            if step_re.search(fc):
                _consider("qpf", e, 100)
            elif "6 hour acc" in fc.lower():
                _consider("qpf", e, 80)
            elif "hour acc" in fc.lower():
                _consider("qpf", e, 40)
        elif e.var == "TMP" and e.level == "2 m above ground":
            _consider("t2m", e, 100)
        elif e.var == "RH" and e.level == "2 m above ground":
            _consider("rh2m", e, 100)
        elif e.var == "WEASD" and e.level == "surface":
            _consider("weasd", e, 100)
    return selected


def _is_cumulative_forecast(entry: IdxEntry, lead_hour: int) -> bool:
    """Return True if an `.idx` entry is a `0-{lead_hour} hour acc` cumulative field."""
    if lead_hour <= 6:
        return False
    return bool(re.search(rf"\b0-{lead_hour}\s+hour\s+acc\b", entry.forecast, re.IGNORECASE))


# ---------------------------------------------------------------------------
# Cycle auto-discovery & real feed age computation
# ---------------------------------------------------------------------------


def compute_cycle_age_hours(
    cycle_time_utc: pd.Timestamp | str,
    now_utc: pd.Timestamp | str | None = None,
) -> float:
    """Compute real cycle age in hours as `(now_utc - cycle_time_utc) / 3600`."""
    cyc = pd.to_datetime(cycle_time_utc, utc=True)
    now_ts = (
        pd.Timestamp.now(tz="UTC")
        if now_utc is None
        else pd.to_datetime(now_utc, utc=True)
    )
    return max(0.0, (now_ts - cyc).total_seconds() / 3600.0)


def _candidate_cycles(
    now_utc: pd.Timestamp,
    max_lookback_hours: int = 24,
    cycle_hours: Sequence[int] = SYNOPTIC_CYCLE_HOURS,
) -> list[pd.Timestamp]:
    anchor = now_utc.floor("6h")
    allowed = set(cycle_hours)
    candidates: list[pd.Timestamp] = []
    for back_h in range(0, max_lookback_hours + 1, 6):
        ts = anchor - pd.Timedelta(hours=back_h)
        if ts.hour in allowed:
            candidates.append(ts)
    return candidates


def discover_latest_cycle(
    client: httpx.Client,
    url_fn: Callable[[pd.Timestamp], str],
    *,
    now_utc: pd.Timestamp | str | None = None,
    max_lookback_hours: int = 24,
    cycle_hours: Sequence[int] = SYNOPTIC_CYCLE_HOURS,
) -> tuple[pd.Timestamp, float] | None:
    """Probe synoptic cycles newest-first and return `(cycle_time_utc, feed_age_hours)`."""
    now_ts = (
        pd.Timestamp.now(tz="UTC")
        if now_utc is None
        else pd.to_datetime(now_utc, utc=True)
    )
    for cyc in _candidate_cycles(now_ts, max_lookback_hours=max_lookback_hours, cycle_hours=cycle_hours):
        idx_url = f"{url_fn(cyc)}.idx"
        try:
            resp = client.head(idx_url)
            if resp.status_code == 200:
                return cyc, compute_cycle_age_hours(cyc, now_ts)
            if resp.status_code in (403, 405):
                get_resp = client.get(idx_url, headers={"Range": "bytes=0-63"})
                if get_resp.status_code in (200, 206):
                    return cyc, compute_cycle_age_hours(cyc, now_ts)
        except httpx.HTTPError:
            continue
    return None


# ---------------------------------------------------------------------------
# Precomputed grid sampling (regular lat/lon & projected Lambert conformal)
# ---------------------------------------------------------------------------


def _latlon_to_unit_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    cos_lat = np.cos(lat)
    return np.column_stack((cos_lat * np.cos(lon), cos_lat * np.sin(lon), np.sin(lat)))


def _is_regular_latlon_grid(lats: np.ndarray, lons: np.ndarray, tol: float = 1e-4) -> bool:
    if lats.ndim != 2 or lons.ndim != 2 or lats.shape != lons.shape:
        return False
    ny, nx = lats.shape
    if ny < 2 or nx < 2:
        return False
    lat_col_var = float(np.nanmax(np.abs(lats - lats[:, :1])))
    lon_row_var = float(np.nanmax(np.abs(lons - lons[:1, :])))
    return lat_col_var <= tol and lon_row_var <= tol


@dataclass(frozen=True)
class GridSampler:
    """Precomputed point sampler for a 2D meteorological grid."""

    mode: str  # "regular" | "kdtree"
    grid_shape: tuple[int, int]
    in_domain: np.ndarray  # (N,) bool
    # Regular bilinear fields
    i0: np.ndarray | None = None
    i1: np.ndarray | None = None
    j0: np.ndarray | None = None
    j1: np.ndarray | None = None
    fy: np.ndarray | None = None
    fx: np.ndarray | None = None
    # Projected / curvilinear nearest-neighbor fields
    flat_idx: np.ndarray | None = None

    def sample(self, values_2d: np.ndarray) -> np.ndarray:
        """Sample a 2D grid (supporting MaskedArray) onto resort points; NaN out-of-domain."""
        if np.ma.isMaskedArray(values_2d):
            arr = np.ma.filled(values_2d.astype(np.float64), np.nan)
        else:
            arr = np.asarray(values_2d, dtype=np.float64)
        if arr.shape != self.grid_shape:
            raise ValueError(f"Expected grid shape {self.grid_shape}, got {arr.shape}")

        out = np.full(len(self.in_domain), np.nan, dtype=np.float64)
        if not np.any(self.in_domain):
            return out

        valid = self.in_domain
        if self.mode == "regular":
            if (
                self.i0 is None
                or self.i1 is None
                or self.j0 is None
                or self.j1 is None
                or self.fy is None
                or self.fx is None
            ):
                raise RuntimeError("Regular GridSampler is missing interpolation index arrays")
            i0, i1 = self.i0[valid], self.i1[valid]
            j0, j1 = self.j0[valid], self.j1[valid]
            fy, fx = self.fy[valid], self.fx[valid]
            v00 = arr[i0, j0]
            v01 = arr[i0, j1]
            v10 = arr[i1, j0]
            v11 = arr[i1, j1]
            interp = (
                (1.0 - fy) * (1.0 - fx) * v00
                + (1.0 - fy) * fx * v01
                + fy * (1.0 - fx) * v10
                + fy * fx * v11
            )
            # Fall back to nearest corner if any bilinear corner is masked/NaN
            nan_mask = ~np.isfinite(interp)
            if np.any(nan_mask):
                ni = np.where(fy[nan_mask] >= 0.5, i1[nan_mask], i0[nan_mask])
                nj = np.where(fx[nan_mask] >= 0.5, j1[nan_mask], j0[nan_mask])
                interp[nan_mask] = arr[ni, nj]
            out[valid] = interp
        else:
            if self.flat_idx is None:
                raise RuntimeError("KDTree GridSampler is missing flat_idx array")
            out[valid] = arr.ravel()[self.flat_idx[valid]]
        return out


def build_grid_sampler(
    lats: np.ndarray,
    lons: np.ndarray,
    target_lats: Sequence[float],
    target_lons: Sequence[float],
    *,
    max_dist_km: float = 25.0,
) -> GridSampler:
    """Build a reusable `GridSampler` for either regular lat/lon or projected 2D grids."""
    lat2d = np.asarray(lats, dtype=np.float64)
    lon2d = np.asarray(lons, dtype=np.float64)
    t_lats = np.asarray(target_lats, dtype=np.float64)
    t_lons = np.asarray(target_lons, dtype=np.float64)
    ny, nx = lat2d.shape
    n = len(t_lats)

    if _is_regular_latlon_grid(lat2d, lon2d):
        lat_vec = lat2d[:, 0]
        lon_vec = lon2d[0, :]
        lat_asc = bool(lat_vec[-1] >= lat_vec[0])
        lat_search = lat_vec if lat_asc else lat_vec[::-1]
        lat_min, lat_max = float(lat_search[0]), float(lat_search[-1])

        # Normalize longitudes to match grid convention (0..360 vs -180..180)
        uses_360 = float(np.nanmax(lon_vec)) > 180.0
        if uses_360:
            lon_search = np.mod(lon_vec, 360.0)
            q_lons = np.mod(t_lons, 360.0)
        else:
            lon_search = ((lon_vec + 180.0) % 360.0) - 180.0
            q_lons = ((t_lons + 180.0) % 360.0) - 180.0

        is_global_lon = (nx >= 4) and (abs((lon_search[-1] - lon_search[0]) - (360.0 - 360.0 / nx)) < 2.0)
        lon_min, lon_max = float(lon_search[0]), float(lon_search[-1])
        in_lat = (t_lats >= lat_min - 1e-6) & (t_lats <= lat_max + 1e-6)
        in_lon = np.ones(n, dtype=bool) if is_global_lon else ((q_lons >= lon_min - 1e-6) & (q_lons <= lon_max + 1e-6))
        in_domain = in_lat & in_lon

        i0 = np.zeros(n, dtype=np.int64)
        i1 = np.zeros(n, dtype=np.int64)
        j0 = np.zeros(n, dtype=np.int64)
        j1 = np.zeros(n, dtype=np.int64)
        fy = np.zeros(n, dtype=np.float64)
        fx = np.zeros(n, dtype=np.float64)

        if np.any(in_domain):
            ql = np.clip(t_lats[in_domain], lat_min, lat_max)
            pos_y = np.searchsorted(lat_search, ql, side="right") - 1
            pos_y = np.clip(pos_y, 0, ny - 2)
            y_lo = lat_search[pos_y]
            y_hi = lat_search[pos_y + 1]
            frac_y = np.where(np.abs(y_hi - y_lo) > 1e-12, (ql - y_lo) / (y_hi - y_lo), 0.0)
            if lat_asc:
                i0[in_domain] = pos_y
                i1[in_domain] = pos_y + 1
                fy[in_domain] = np.clip(frac_y, 0.0, 1.0)
            else:
                i0[in_domain] = (ny - 1) - pos_y
                i1[in_domain] = (ny - 1) - (pos_y + 1)
                fy[in_domain] = np.clip(frac_y, 0.0, 1.0)

            qx = q_lons[in_domain]
            if is_global_lon:
                dlon = float(lon_search[1] - lon_search[0])
                offset = np.mod(qx - lon_search[0], 360.0) / dlon
                pos_x = np.floor(offset).astype(np.int64) % nx
                j0[in_domain] = pos_x
                j1[in_domain] = (pos_x + 1) % nx
                fx[in_domain] = offset - np.floor(offset)
            else:
                qx = np.clip(qx, lon_min, lon_max)
                pos_x = np.searchsorted(lon_search, qx, side="right") - 1
                pos_x = np.clip(pos_x, 0, nx - 2)
                x_lo = lon_search[pos_x]
                x_hi = lon_search[pos_x + 1]
                frac_x = np.where(np.abs(x_hi - x_lo) > 1e-12, (qx - x_lo) / (x_hi - x_lo), 0.0)
                j0[in_domain] = pos_x
                j1[in_domain] = pos_x + 1
                fx[in_domain] = np.clip(frac_x, 0.0, 1.0)

        return GridSampler(
            mode="regular",
            grid_shape=(ny, nx),
            in_domain=in_domain,
            i0=i0,
            i1=i1,
            j0=j0,
            j1=j1,
            fy=fy,
            fx=fx,
        )

    # Projected / curvilinear grid: unit-sphere cKDTree once
    grid_xyz = _latlon_to_unit_xyz(lat2d.ravel(), lon2d.ravel())
    query_xyz = _latlon_to_unit_xyz(t_lats, t_lons)
    tree = cKDTree(grid_xyz)
    chord_max = 2.0 * math.sin(min(math.pi, max_dist_km / EARTH_RADIUS_KM) * 0.5)
    dists, idxs = tree.query(query_xyz, k=1, distance_upper_bound=chord_max)
    in_domain = np.isfinite(dists) & (idxs < grid_xyz.shape[0])
    flat_idx = np.where(in_domain, idxs, 0).astype(np.int64)
    return GridSampler(
        mode="kdtree",
        grid_shape=(ny, nx),
        in_domain=in_domain,
        flat_idx=flat_idx,
    )


# ---------------------------------------------------------------------------
# Unit conversion & physics helpers
# ---------------------------------------------------------------------------


def _convert_units(field_name: str, arr: np.ndarray, units: str | None) -> np.ndarray:
    u = (units or "").strip().lower()
    if field_name == "t2m":
        if u == "k" or (np.any(np.isfinite(arr)) and float(np.nanmedian(arr)) > 150.0):
            return arr - 273.15
        return arr
    if field_name in ("snow", "qpf", "weasd"):
        if u in ("m", "m**1"):
            return arr * 1000.0
        if u == "cm":
            return arr * 10.0
        return arr
    if field_name == "rh2m":
        return np.clip(arr, 0.0, 100.0)
    if field_name == "gust":
        return np.maximum(arr, 0.0)
    if field_name == "snowlvl":
        return np.maximum(arr, 0.0)
    return arr


def _wet_bulb_approx_c(t2m_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    return t2m_c - (100.0 - np.clip(rh_pct, 0.0, 100.0)) / 18.0


def _estimate_slr_from_tw(tw_c: np.ndarray) -> np.ndarray:
    # Smooth cold-snow SLR curve (~10:1 near 0 C, ~15:1 at -8 C, ~20:1 at -16 C)
    slr = 10.0 + np.clip(-tw_c, -4.0, 16.0) * 0.65
    return np.clip(slr, 1.0, 35.0)


def _snow_fraction_from_tw(tw_c: np.ndarray) -> np.ndarray:
    z = np.clip((tw_c - 0.5) / 0.6, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(z))


def _estimate_snow_level_m(tw_c: np.ndarray, elev_m: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, elev_m + (tw_c / 0.0065))


# ---------------------------------------------------------------------------
# HTTP byte-range GRIB2 fetching
# ---------------------------------------------------------------------------


def _fetch_idx(client: httpx.Client, url: str) -> list[IdxEntry] | None:
    try:
        resp = client.get(f"{url}.idx")
        if resp.status_code != 200:
            return None
        return parse_grib_idx(resp.text)
    except httpx.HTTPError:
        return None


def _fetch_byte_range(client: httpx.Client, url: str, start: int, end: int | None) -> bytes | None:
    rng = f"bytes={start}-" if end is None else f"bytes={start}-{end}"
    try:
        resp = client.get(url, headers={"Range": rng})
        if resp.status_code not in (200, 206):
            return None
        return resp.content
    except httpx.HTTPError:
        return None


def _decode_grib_message(raw: bytes) -> tuple[np.ndarray, str, np.ndarray | None, np.ndarray | None]:
    """Decode a single GRIB2 message buffer via `pygrib.fromstring`."""
    grb = pygrib.fromstring(raw)
    vals = grb.values
    units = str(getattr(grb, "units", "") or "")
    lats: np.ndarray | None = None
    lons: np.ndarray | None = None
    return vals, units, lats, lons


def _decode_grib_message_with_latlons(raw: bytes) -> tuple[np.ndarray, str, np.ndarray, np.ndarray]:
    grb = pygrib.fromstring(raw)
    lats, lons = grb.latlons()
    units = str(getattr(grb, "units", "") or "")
    return grb.values, units, np.asarray(lats, dtype=np.float64), np.asarray(lons, dtype=np.float64)


def _fetch_model_step(
    client: httpx.Client,
    url: str,
    lead_hour: int,
    selector: Callable[[Sequence[IdxEntry], int], dict[str, IdxEntry]],
    resorts: Sequence[PilotResort],
    sampler_box: dict[str, GridSampler],
    sampler_lock: threading.Lock,
    *,
    max_dist_km: float = 25.0,
) -> tuple[int, dict[str, np.ndarray], dict[str, bool]]:
    """Fetch and sample selected GRIB2 fields for a single forecast file."""
    entries = _fetch_idx(client, url)
    if not entries:
        return lead_hour, {}, {}
    chosen = selector(entries, lead_hour)
    if not chosen:
        return lead_hour, {}, {}

    t_lats = [r.lat for r in resorts]
    t_lons = [r.lon for r in resorts]
    sampled: dict[str, np.ndarray] = {}
    is_cum: dict[str, bool] = {}

    for field_name, entry in chosen.items():
        raw = _fetch_byte_range(client, url, entry.start_byte, entry.end_byte)
        if not raw:
            continue
        try:
            with sampler_lock:
                sampler = sampler_box.get("sampler")
            if sampler is None:
                vals, units, lats, lons = _decode_grib_message_with_latlons(raw)
                new_sampler = build_grid_sampler(
                    lats, lons, t_lats, t_lons, max_dist_km=max_dist_km
                )
                with sampler_lock:
                    sampler = sampler_box.setdefault("sampler", new_sampler)
            else:
                vals, units, _, _ = _decode_grib_message(raw)
            vec = sampler.sample(vals)
            sampled[field_name] = _convert_units(field_name, vec, units)
            is_cum[field_name] = _is_cumulative_forecast(entry, lead_hour)
        except Exception as exc:
            log.debug("Failed decoding %s f%03d %s: %s", url, lead_hour, field_name, exc)
            continue
    return lead_hour, sampled, is_cum


# ---------------------------------------------------------------------------
# Frame assembly & NBM terrain anchor
# ---------------------------------------------------------------------------


def _build_model_frame(
    resorts: Sequence[PilotResort],
    step_data: Mapping[int, Mapping[str, np.ndarray]],
    step_is_cum: Mapping[int, Mapping[str, bool]],
    *,
    source: str,
    init_time_utc: pd.Timestamp,
    member_id: int = 0,
) -> pd.DataFrame:
    """Convert sampled 6h grid arrays into canonical rows for `stitch_ensembles()`."""
    if not step_data:
        return pd.DataFrame()
    n = len(resorts)
    elevs_m = np.array([r.mid_ft * FT_TO_M for r in resorts], dtype=np.float64)
    leads = sorted(step_data.keys())

    prev_cum: dict[str, np.ndarray] = {}
    prev_weasd: np.ndarray | None = None
    rows: list[dict[str, Any]] = []

    for lh in leads:
        fields = step_data[lh]
        cum_flags = step_is_cum.get(lh, {})

        qpf = np.asarray(fields.get("qpf", np.full(n, np.nan)), dtype=np.float64)
        if cum_flags.get("qpf", False):
            if "qpf" in prev_cum:
                qpf_step = np.maximum(qpf - prev_cum["qpf"], 0.0)
            else:
                qpf_step = np.maximum(qpf, 0.0)
        else:
            qpf_step = np.maximum(qpf, 0.0)
        prev_cum["qpf"] = qpf.copy()

        t2m = np.asarray(fields.get("t2m", np.full(n, -2.0)), dtype=np.float64)
        rh2m = np.asarray(fields.get("rh2m", np.full(n, 85.0)), dtype=np.float64)
        gust = np.asarray(fields.get("gust", np.full(n, 5.0)), dtype=np.float64)
        tw = _wet_bulb_approx_c(np.where(np.isfinite(t2m), t2m, -2.0), np.where(np.isfinite(rh2m), rh2m, 85.0))
        slr_est = _estimate_slr_from_tw(tw)

        if "snow" in fields:
            snow_raw = np.asarray(fields["snow"], dtype=np.float64)
            if cum_flags.get("snow", False):
                if "snow" in prev_cum:
                    snow_step = np.maximum(snow_raw - prev_cum["snow"], 0.0)
                else:
                    snow_step = np.maximum(snow_raw, 0.0)
            else:
                snow_step = np.maximum(snow_raw, 0.0)
            prev_cum["snow"] = snow_raw.copy()
        elif "weasd" in fields:
            weasd = np.asarray(fields["weasd"], dtype=np.float64)
            if prev_weasd is not None:
                swe_step = np.maximum(weasd - prev_weasd, 0.0)
            else:
                swe_step = np.zeros(n, dtype=np.float64)
            prev_weasd = weasd.copy()
            # Blend SWE-derived snow with wet-bulb rain/snow fraction of QPF
            snow_frac = _snow_fraction_from_tw(tw)
            snow_step = np.maximum(swe_step * slr_est, np.nan_to_num(qpf_step, nan=0.0) * snow_frac * slr_est)
        else:
            snow_frac = _snow_fraction_from_tw(tw)
            snow_step = np.nan_to_num(qpf_step, nan=0.0) * snow_frac * slr_est

        sl_arr = (
            np.asarray(fields["snowlvl"], dtype=np.float64)
            if "snowlvl" in fields
            else _estimate_snow_level_m(tw, elevs_m)
        )

        # Require at least qpf or t2m finite for a resort to be in-domain at this step
        in_dom = np.isfinite(qpf) | np.isfinite(t2m)
        valid_end = init_time_utc + pd.Timedelta(hours=lh)

        for i in range(n):
            if not in_dom[i]:
                continue
            r = resorts[i]
            q_val = float(qpf_step[i]) if math.isfinite(qpf_step[i]) else 0.0
            s_val = float(snow_step[i]) if math.isfinite(snow_step[i]) else 0.0
            tw_val = float(tw[i]) if math.isfinite(tw[i]) else -2.5
            t_val = float(t2m[i]) if math.isfinite(t2m[i]) else -2.0
            rh_val = float(rh2m[i]) if math.isfinite(rh2m[i]) else 85.0
            g_val = float(gust[i]) if math.isfinite(gust[i]) else 5.0
            sl_val = float(sl_arr[i]) if math.isfinite(sl_arr[i]) else 1500.0
            slr_val = (
                float(np.clip(s_val / max(q_val, 0.2), 1.0, 35.0))
                if q_val > 0.2 and s_val > 0.0
                else float(slr_est[i])
            )
            rows.append(
                {
                    "init_time_utc": init_time_utc,
                    "valid_end_utc": valid_end,
                    "lead_hours": lh,
                    "resort_slug": r.slug,
                    "region": r.region,
                    "source": source,
                    "member_id": member_id,
                    "qpf_mm": q_val,
                    "snowfall_mm": s_val,
                    "t2m_c": t_val,
                    "tw2m_c": tw_val,
                    "r2m": rh_val,
                    "wind_gust_mps": g_val,
                    "snow_level_m": sl_val,
                    "slr": slr_val,
                }
            )
    return pd.DataFrame(rows)


def apply_nbm_anchor(
    glb_6h: pd.DataFrame,
    nbm_6h: pd.DataFrame,
    *,
    nbm_weight: float = 0.75,
    max_scale_ratio: float = 5.0,
) -> pd.DataFrame:
    """Anchor global ensemble medians toward 2.5 km NBM terrain QPF/snowfall (75% weight).

    Mirrors the outlier-guarded scaling in `snowfall.ensemble.stitch`: when
    `med > 1.0` and `target_med / med <= max_scale_ratio`, scales members
    multiplicatively to preserve relative spread.
    """
    if nbm_6h.empty:
        return glb_6h.copy()
    if glb_6h.empty:
        return nbm_6h.copy()

    out = glb_6h.copy()
    nbm_map = nbm_6h.set_index("lead_hours")
    w = float(nbm_weight)

    for lh, idx in out.groupby("lead_hours").groups.items():
        if lh not in nbm_map.index:
            continue
        nbm_row = nbm_map.loc[lh]
        if isinstance(nbm_row, pd.DataFrame):
            nbm_row = nbm_row.iloc[0]
        for col in ("snowfall_mm", "qpf_mm"):
            nbm_val = float(nbm_row[col])
            vals = out.loc[idx, col].to_numpy(dtype=np.float64)
            med = float(np.median(vals))
            target_med = w * nbm_val + (1.0 - w) * med
            if med > 1.0 and (target_med / med) <= max_scale_ratio:
                scaled = vals * (target_med / med)
            elif target_med > 0.0:
                ranks = np.linspace(0.65, 1.35, len(vals))
                order = np.argsort(vals, kind="mergesort")
                scaled = np.empty_like(vals)
                scaled[order] = target_med * ranks
            else:
                scaled = vals
            out.loc[idx, col] = np.maximum(scaled, 0.0)
        out.loc[idx, "snow_level_m"] = float(nbm_row["snow_level_m"])
        if float(nbm_row["slr"]) > 1.0:
            out.loc[idx, "slr"] = w * float(nbm_row["slr"]) + (1.0 - w) * out.loc[idx, "slr"]
    return out


# ---------------------------------------------------------------------------
# Full multi-model continent fetch
# ---------------------------------------------------------------------------


def fetch_na_grids(
    resorts: Sequence[PilotResort],
    *,
    n_gefs_members: int = 11,
    max_workers: int = 16,
    timeout: float = 30.0,
    now_utc: pd.Timestamp | str | None = None,
    client: httpx.Client | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float], pd.Timestamp]:
    """Fetch NBM 2.5 km, HRRR 3 km, and GEFS 0.5 deg ensembles for all given resorts.

    Returns `(reg_6h, nbm_6h, glb_6h, feed_ages_hours, init_time_utc)`.
    """
    now_ts = (
        pd.Timestamp.now(tz="UTC")
        if now_utc is None
        else pd.to_datetime(now_utc, utc=True)
    )
    owns_client = client is None
    http = client or httpx.Client(
        timeout=timeout,
        limits=httpx.Limits(max_connections=max_workers * 2, max_keepalive_connections=max_workers),
    )

    feed_ages: dict[str, float] = {
        NBM_MODEL_KEY: STALE_FEED_AGE_H,
        HRRR_MODEL_KEY: STALE_FEED_AGE_H,
        GEFS_MODEL_KEY: STALE_FEED_AGE_H,
    }
    nbm_6h = pd.DataFrame()
    reg_6h = pd.DataFrame()
    glb_frames: list[pd.DataFrame] = []
    discovered_cycles: list[pd.Timestamp] = []

    try:
        # 1. NBM 2.5 km (0-240 h)
        nbm_disc = discover_latest_cycle(http, lambda c: nbm_url(c, 6), now_utc=now_ts)
        if nbm_disc is not None:
            nbm_cyc, nbm_age = nbm_disc
            feed_ages[NBM_MODEL_KEY] = nbm_age
            discovered_cycles.append(nbm_cyc)
            nbm_sampler: dict[str, GridSampler] = {}
            nbm_lock = threading.Lock()
            nbm_steps: dict[int, dict[str, np.ndarray]] = {}
            nbm_cums: dict[int, dict[str, bool]] = {}
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = {
                    pool.submit(
                        _fetch_model_step,
                        http,
                        nbm_url(nbm_cyc, lh),
                        lh,
                        select_nbm_entries,
                        resorts,
                        nbm_sampler,
                        nbm_lock,
                        max_dist_km=15.0,
                    ): lh
                    for lh in NBM_LEAD_HOURS
                }
                for fut in as_completed(futs):
                    lh, data, cums = fut.result()
                    if data:
                        nbm_steps[lh] = data
                        nbm_cums[lh] = cums
            nbm_6h = _build_model_frame(
                resorts, nbm_steps, nbm_cums, source=NBM_MODEL_KEY, init_time_utc=nbm_cyc
            )

        # 2. HRRR 3 km (0-48 h)
        hrrr_disc = discover_latest_cycle(http, lambda c: hrrr_url(c, 6), now_utc=now_ts)
        if hrrr_disc is not None:
            hrrr_cyc, hrrr_age = hrrr_disc
            feed_ages[HRRR_MODEL_KEY] = hrrr_age
            discovered_cycles.append(hrrr_cyc)
            hrrr_sampler: dict[str, GridSampler] = {}
            hrrr_lock = threading.Lock()
            hrrr_steps: dict[int, dict[str, np.ndarray]] = {}
            hrrr_cums: dict[int, dict[str, bool]] = {}
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = {
                    pool.submit(
                        _fetch_model_step,
                        http,
                        hrrr_url(hrrr_cyc, lh),
                        lh,
                        select_hrrr_entries,
                        resorts,
                        hrrr_sampler,
                        hrrr_lock,
                        max_dist_km=15.0,
                    ): lh
                    for lh in HRRR_LEAD_HOURS
                }
                for fut in as_completed(futs):
                    lh, data, cums = fut.result()
                    if data:
                        hrrr_steps[lh] = data
                        hrrr_cums[lh] = cums
            reg_6h = _build_model_frame(
                resorts, hrrr_steps, hrrr_cums, source=HRRR_MODEL_KEY, init_time_utc=hrrr_cyc
            )

        # 3. GEFS 0.5 deg ensemble (0-360 h)
        gefs_disc = discover_latest_cycle(http, lambda c: gefs_url(c, "c00", 6), now_utc=now_ts)
        if gefs_disc is not None:
            gefs_cyc, gefs_age = gefs_disc
            feed_ages[GEFS_MODEL_KEY] = gefs_age
            discovered_cycles.append(gefs_cyc)
            members = gefs_member_names(n_gefs_members)
            gefs_sampler: dict[str, GridSampler] = {}
            gefs_lock = threading.Lock()
            mem_steps: dict[str, dict[int, dict[str, np.ndarray]]] = {m: {} for m in members}
            mem_cums: dict[str, dict[int, dict[str, bool]]] = {m: {} for m in members}
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = {
                    pool.submit(
                        _fetch_model_step,
                        http,
                        gefs_url(gefs_cyc, mem, lh),
                        lh,
                        select_gefs_entries,
                        resorts,
                        gefs_sampler,
                        gefs_lock,
                        max_dist_km=80.0,
                    ): (mem, lh)
                    for mem in members
                    for lh in GEFS_LEAD_HOURS
                }
                for fut in as_completed(futs):
                    mem, _ = futs[fut]
                    lh, data, cums = fut.result()
                    if data:
                        mem_steps[mem][lh] = data
                        mem_cums[mem][lh] = cums
            for m_idx, mem in enumerate(members):
                frame = _build_model_frame(
                    resorts,
                    mem_steps[mem],
                    mem_cums[mem],
                    source=GEFS_MODEL_KEY,
                    init_time_utc=gefs_cyc,
                    member_id=m_idx,
                )
                if not frame.empty:
                    glb_frames.append(frame)
    finally:
        if owns_client:
            http.close()

    glb_6h = pd.concat(glb_frames, ignore_index=True) if glb_frames else pd.DataFrame()
    init_ts = max(discovered_cycles) if discovered_cycles else now_ts.floor("6h")
    return reg_6h, nbm_6h, glb_6h, feed_ages, init_ts


# ---------------------------------------------------------------------------
# Calibration & atomic bundle writing
# ---------------------------------------------------------------------------


def _load_calibration_artifacts(
    store_dir: Path,
) -> tuple[Any | None, EMOSCalibrator | None, dict[str, dict[str, Any]]]:
    ml_bundle: Any | None = None
    emos: EMOSCalibrator | None = None
    terrain_by_entity: dict[str, dict[str, Any]] = {}
    ml_path = store_dir / "phase2_ml_bundle.joblib"
    emos_path = store_dir / "phase3_emos.joblib"
    terrain_path = store_dir / "terrain_features.parquet"

    if ml_path.exists():
        from snowfall.ml.models import SnowfallMLBundle

        ml_bundle = SnowfallMLBundle.load(ml_path)
    if emos_path.exists():
        emos = EMOSCalibrator.load(emos_path)
    if terrain_path.exists():
        tdf = pd.read_parquet(terrain_path)
        for _, row in tdf.iterrows():
            terrain_by_entity[str(row["entity_id"])] = row.to_dict()
    return ml_bundle, emos, terrain_by_entity


def _atomic_write_json(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def build_payloads_from_grids(
    resorts: Sequence[PilotResort],
    reg_6h: pd.DataFrame,
    nbm_6h: pd.DataFrame,
    glb_6h: pd.DataFrame,
    feed_ages: Mapping[str, float],
    init_time_utc: pd.Timestamp,
    *,
    n_target_members: int = 31,
    ml_bundle: Any | None = None,
    emos: EMOSCalibrator | None = None,
    terrain_by_entity: Mapping[str, Mapping[str, Any]] | None = None,
    generated_at_utc: pd.Timestamp | None = None,
) -> dict[str, dict[str, Any]]:
    """Anchor, stitch, selectively calibrate pilot regions, and build resort payloads."""
    gen_ts = pd.Timestamp.now(tz="UTC") if generated_at_utc is None else generated_at_utc
    active = [k for k, age in feed_ages.items() if float(age) <= 12.0]
    weights = {k: (1.0 / len(active) if k in active and active else 0.0) for k in feed_ages}

    reg_by_slug = {s: g for s, g in reg_6h.groupby("resort_slug")} if not reg_6h.empty else {}
    nbm_by_slug = {s: g for s, g in nbm_6h.groupby("resort_slug")} if not nbm_6h.empty else {}
    glb_by_slug = {s: g for s, g in glb_6h.groupby("resort_slug")} if not glb_6h.empty else {}
    terrain_map = terrain_by_entity or {}

    payloads: dict[str, dict[str, Any]] = {}
    for resort in resorts:
        r_df = reg_by_slug.get(resort.slug, pd.DataFrame())
        n_df = nbm_by_slug.get(resort.slug, pd.DataFrame())
        g_df = glb_by_slug.get(resort.slug, pd.DataFrame())

        anchored_glb = apply_nbm_anchor(g_df, n_df, nbm_weight=0.75, max_scale_ratio=5.0)
        stitched = stitch_ensembles(r_df, anchored_glb, n_target_members=n_target_members)
        if stitched.empty:
            continue

        if resort.region in PILOT_CALIBRATED_REGIONS and (ml_bundle is not None or emos is not None):
            stitched_cal, cal_applied = apply_live_calibration(
                stitched,
                terrain_row=terrain_map.get(resort.slug),
                ml_bundle=ml_bundle,
                emos=emos,
            )
        else:
            stitched_cal = stitched
            cal_applied = {"phase2_ml": False, "phase3_emos": False}

        payloads[resort.slug] = build_resort_payload(
            resort,
            stitched_cal,
            init_time_utc=init_time_utc,
            model_mix_weights=weights,
            feed_ages_hours=feed_ages,
            generated_at_utc=gen_ts,
            calibration_applied=cal_applied,
        )
    return payloads


def write_grid_payloads(
    out_dir: Path | str,
    resort_payloads: Mapping[str, Mapping[str, Any]],
    *,
    init_time_utc: pd.Timestamp | str | None = None,
    generated_at_utc: pd.Timestamp | str | None = None,
) -> list[Path]:
    """Atomically write `resorts/<slug>.json` and `manifest.json`."""
    root = Path(out_dir)
    resorts_dir = root / "resorts"
    written: list[Path] = []
    gen_ts = (
        pd.Timestamp.now(tz="UTC")
        if generated_at_utc is None
        else pd.to_datetime(generated_at_utc, utc=True)
    )

    for slug, payload in sorted(resort_payloads.items()):
        validate_resort_payload(payload)
        p = resorts_dir / f"{slug}.json"
        _atomic_write_json(payload, p)
        written.append(p)

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": gen_ts.isoformat(),
        "init_time_utc": pd.to_datetime(init_time_utc, utc=True).isoformat()
        if init_time_utc is not None
        else None,
        "resorts": sorted(resort_payloads.keys()),
        "degraded_resorts": sorted(
            slug for slug, p in resort_payloads.items() if p["metadata"]["degraded"]
        ),
    }
    manifest_path = root / "manifest.json"
    _atomic_write_json(manifest, manifest_path)
    written.append(manifest_path)
    return written


def _load_resorts(
    regions: Sequence[str] | None,
    *,
    ski_tracker: Path | None,
    store_dir: Path,
) -> list[PilotResort]:
    try:
        from snowfall.catalog_na import load_na_catalog

        reg_path = (ski_tracker / "scraper" / "registry.json") if ski_tracker else None
        resorts = load_na_catalog(
            registry_path=reg_path if (reg_path and reg_path.exists()) else None,
            store_dir=store_dir,
        )
    except Exception:
        cat = load_pilot_catalog(ski_tracker if (ski_tracker and ski_tracker.exists()) else None)
        resorts = list(cat.resorts)

    if regions:
        wanted = set(regions)
        resorts = [r for r in resorts if r.region in wanted]
    return resorts


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fetch multi-model GRIB2 byte-range forecasts for North American resorts."
    )
    p.add_argument("--out-dir", type=Path, default=Path("snowfall/data/payloads_na"))
    p.add_argument("--store", type=Path, default=Path("snowfall/data/store"))
    p.add_argument("--ski-tracker", type=Path, default=Path("/Users/ian/Projects/ski-tracker"))
    p.add_argument("--regions", nargs="*", default=None, help="Optional region slug filter.")
    p.add_argument("--n-gefs-members", type=int, default=11)
    p.add_argument("--max-workers", type=int, default=16)
    p.add_argument("--timeout", type=float, default=30.0)
    p.add_argument("--no-calibration", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    resorts = _load_resorts(args.regions, ski_tracker=args.ski_tracker, store_dir=args.store)
    if not resorts:
        log.warning("No resorts matched filter.")
        return 1

    log.info("Fetching GRIB2 byte-range forecasts for %d resorts...", len(resorts))
    reg_6h, nbm_6h, glb_6h, feed_ages, init_ts = fetch_na_grids(
        resorts,
        n_gefs_members=args.n_gefs_members,
        max_workers=args.max_workers,
        timeout=args.timeout,
    )
    ml_bundle, emos, terrain_by_entity = (
        (None, None, {})
        if args.no_calibration
        else _load_calibration_artifacts(args.store)
    )
    payloads = build_payloads_from_grids(
        resorts,
        reg_6h,
        nbm_6h,
        glb_6h,
        feed_ages,
        init_ts,
        ml_bundle=ml_bundle,
        emos=emos,
        terrain_by_entity=terrain_by_entity,
    )
    written = write_grid_payloads(args.out_dir, payloads, init_time_utc=init_ts)
    log.info(
        "Wrote %d resort payloads (%d files) to %s | feed_ages=%s",
        len(payloads),
        len(written),
        args.out_dir,
        {k: round(v, 2) for k, v in feed_ages.items()},
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
