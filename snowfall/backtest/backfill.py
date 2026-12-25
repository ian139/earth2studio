"""Issue-time-causal historical baseline backfill using .idx byte-range pulls.

Sources cached under snowfall/data/backtest/forecasts/:
  - nbm.parquet   (AWS noaa-nbm-grib2-pds 12Z core, 24h windows f024..f264)
  - hrrr.parquet  (AWS noaa-hrrr-bdp-pds 12Z wrfsfc, f024 and f048)
  - gfs.parquet   (AWS noaa-gfs-bdp-pds 12Z pgrb2.0p25, f024..f360)
  - ifs.parquet   (GCS ecmwf-open-data 12Z ifs/0p25 oper f024..f240 + enfo cf f264..f360)
  - grid_elevations.parquet (static model HGT:surface at each pilot station)
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
import pygrib
import urllib3

from snowfall.backtest.truth import BACKTEST_DATA_DIR, load_truth

_POOL = urllib3.PoolManager(
    num_pools=8,
    maxsize=64,
    retries=urllib3.Retry(total=3, backoff_factor=0.3, status_forcelist=[429, 500, 502, 503, 504]),
)

FORECASTS_DIR = BACKTEST_DATA_DIR / "forecasts"
STATIC_ELEV_PARQUET = FORECASTS_DIR / "grid_elevations.parquet"

M_TO_IN = 39.3700787
MM_TO_IN = 1.0 / 25.4
M_TO_FT = 3.28084
MPS_TO_MPH = 2.23694
G0 = 9.80665

_USER_AGENT = "earth2studio-snowfall-backtest/1.0"
_HTTP_TIMEOUT = 25
_RETRIES = 3

# Files and fields that could not be read. Several fetchers add up 6-hour steps and would
# count a failed one as no snow, so a caller that needs complete data must check this.
DOWNLOAD_FAILURES: list[str] = []

# 12Z init dates every 3 days across Nov 1 - Apr 30 for WY2024, WY2025, WY2026.
WINTER_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2023-10-31", "2024-04-30"),
    ("2024-10-31", "2025-04-30"),
    ("2025-10-31", "2026-04-30"),
)

NBM_LEADS_24H: tuple[int, ...] = (24, 48, 72, 96, 120, 144, 168, 192, 216, 240, 264)
HRRR_LEADS_24H: tuple[int, ...] = (24, 48)
GFS_LEADS_24H: tuple[int, ...] = tuple(range(24, 361, 24))
IFS_OPER_LEADS: tuple[int, ...] = tuple(range(24, 241, 24))
IFS_ENFO_LEADS: tuple[int, ...] = (264,)


def build_init_dates(stride_days: int = 3) -> list[str]:
    """Return sorted YYYYMMDD 12Z init dates covering all 3 winters."""
    dates: list[str] = []
    for start_s, end_s in WINTER_WINDOWS:
        cur = datetime.strptime(start_s, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        end = datetime.strptime(end_s, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        while cur <= end:
            dates.append(cur.strftime("%Y%m%d"))
            cur += timedelta(days=stride_days)
    return dates


def _http_get(url: str, *, byte_range: str | None = None, timeout: int = _HTTP_TIMEOUT) -> bytes | None:
    headers = {"User-Agent": _USER_AGENT}
    if byte_range is not None:
        headers["Range"] = byte_range
    for attempt in range(_RETRIES):
        try:
            resp = _POOL.request("GET", url, headers=headers, timeout=timeout, preload_content=True)
            if resp.status in (200, 206):
                return resp.data
            if resp.status in (404, 403):
                return None
            if attempt == _RETRIES - 1:
                return None
            time.sleep(0.4 * (attempt + 1))
        except Exception:
            if attempt == _RETRIES - 1:
                return None
            time.sleep(0.4 * (attempt + 1))
    return None


def _parse_noaa_idx(url: str) -> list[tuple[int, int, int | None, str, str, str, str]] | None:
    raw = _http_get(url, timeout=15)
    if not raw:
        DOWNLOAD_FAILURES.append(url)
        return None
    entries: list[tuple[int, int, str, str, str, str]] = []
    for line in raw.decode("utf-8", errors="ignore").splitlines():
        parts = line.split(":")
        if len(parts) < 6:
            continue
        try:
            mnum = int(parts[0])
            start = int(parts[1])
        except ValueError:
            continue
        entries.append((mnum, start, parts[3], parts[4], parts[5], ":".join(parts[6:])))
    out: list[tuple[int, int, int | None, str, str, str, str]] = []
    n = len(entries)
    for i, (mnum, start, var, lvl, fcst, extra) in enumerate(entries):
        end = entries[i + 1][1] - 1 if i + 1 < n else None
        out.append((mnum, start, end, var, lvl, fcst, extra))
    return out


class _GridSampler:
    """Reusable nearest/bilinear sampler built lazily from the first GRIB message."""

    def __init__(self, lats_target: np.ndarray, lons_target: np.ndarray) -> None:
        self.lats_t = lats_target
        self.lons_t = lons_target
        self._lock = threading.Lock()
        self._iy: np.ndarray | None = None
        self._ix: np.ndarray | None = None
        self._bilinear: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._is_regular: bool = False

    def _init_from_grb(self, g: pygrib.gribmessage) -> None:
        lats, lons = g.latlons()
        lons_n = np.where(lons > 180.0, lons - 360.0, lons)
        # Check if regular lat/lon grid (GFS / IFS) for exact bilinear interpolation.
        if (
            lats.ndim == 2
            and np.allclose(lats[:, 0:1], lats, atol=1e-4)
            and np.allclose(lons_n[0:1, :], lons_n, atol=1e-4)
        ):
            lat1d = lats[:, 0]
            lon1d = lons_n[0, :]
            lat_desc = lat1d[0] > lat1d[-1]
            lat_asc = lat1d[::-1] if lat_desc else lat1d
            lon_order = np.argsort(lon1d)
            lon_sorted = lon1d[lon_order]

            fy = np.interp(self.lats_t, lat_asc, np.arange(len(lat_asc)))
            fx = np.interp(self.lons_t, lon_sorted, np.arange(len(lon_sorted)))
            y0a = np.clip(np.floor(fy).astype(np.intp), 0, len(lat_asc) - 1)
            y1a = np.clip(y0a + 1, 0, len(lat_asc) - 1)
            x0s = np.clip(np.floor(fx).astype(np.intp), 0, len(lon_sorted) - 1)
            x1s = np.clip(x0s + 1, 0, len(lon_sorted) - 1)
            wy = fy - y0a
            wx = fx - x0s
            y0 = (len(lat_asc) - 1 - y0a) if lat_desc else y0a
            y1 = (len(lat_asc) - 1 - y1a) if lat_desc else y1a
            x0 = lon_order[x0s]
            x1 = lon_order[x1s]
            self._bilinear = (
                y0,
                y1,
                x0,
                x1,
                (1 - wy) * (1 - wx),
                (1 - wy) * wx,
                wy * (1 - wx),
                wy * wx,
            )
            self._is_regular = True
            return

        h, w = lats.shape
        iy_list = np.empty(len(self.lats_t), dtype=np.intp)
        ix_list = np.empty(len(self.lats_t), dtype=np.intp)
        for k, (lt, ln) in enumerate(zip(self.lats_t, self.lons_t)):
            mask = (np.abs(lats - lt) < 0.15) & (np.abs(lons_n - ln) < 0.2)
            ys, xs = np.nonzero(mask)
            if len(ys) == 0:
                d2 = (lats - lt) ** 2 + ((lons_n - ln) * np.cos(np.radians(lt))) ** 2
                iy, ix = np.unravel_index(int(np.argmin(d2)), (h, w))
            else:
                d2 = (lats[ys, xs] - lt) ** 2 + ((lons_n[ys, xs] - ln) * np.cos(np.radians(lt))) ** 2
                best = int(np.argmin(d2))
                iy, ix = int(ys[best]), int(xs[best])
            iy_list[k] = iy
            ix_list[k] = ix
        self._iy = iy_list
        self._ix = ix_list
        self._is_regular = False

    def sample(self, g: pygrib.gribmessage) -> np.ndarray:
        if self._iy is None and self._bilinear is None:
            with self._lock:
                if self._iy is None and self._bilinear is None:
                    self._init_from_grb(g)
        vals = g.values
        if np.ma.isMaskedArray(vals):
            arr = np.ma.filled(vals.astype(np.float64), np.nan)
        else:
            arr = np.asarray(vals, dtype=np.float64)
        if self._is_regular and self._bilinear is not None:
            y0, y1, x0, x1, w00, w01, w10, w11 = self._bilinear
            v00 = arr[y0, x0]
            v01 = arr[y0, x1]
            v10 = arr[y1, x0]
            v11 = arr[y1, x1]
            f00 = np.isfinite(v00)
            f01 = np.isfinite(v01)
            f10 = np.isfinite(v10)
            f11 = np.isfinite(v11)
            ew00 = np.where(f00, w00, 0.0)
            ew01 = np.where(f01, w01, 0.0)
            ew10 = np.where(f10, w10, 0.0)
            ew11 = np.where(f11, w11, 0.0)
            wsum = ew00 + ew01 + ew10 + ew11
            num = (
                np.where(f00, v00, 0.0) * ew00
                + np.where(f01, v01, 0.0) * ew01
                + np.where(f10, v10, 0.0) * ew10
                + np.where(f11, v11, 0.0) * ew11
            )
            return np.where(wsum > 0, num / np.where(wsum > 0, wsum, 1.0), np.nan)
        assert self._iy is not None and self._ix is not None
        return arr[self._iy, self._ix]


_PYGRIB_LOCK = threading.Lock()


def _decode_ranges(
    grib_url: str,
    ranges: list[tuple[str, int, int | None]],
    sampler: _GridSampler,
) -> dict[str, np.ndarray]:
    """Fetch multiple GRIB2 byte ranges concurrently; serialize eccodes C calls via lock."""
    out: dict[str, np.ndarray] = {}
    if not ranges:
        return out

    def _fetch(item: tuple[str, int, int | None]) -> tuple[str, bytes | None]:
        key, start, end = item
        rng = f"bytes={start}-{end}" if end is not None else f"bytes={start}-"
        return key, _http_get(grib_url, byte_range=rng, timeout=_HTTP_TIMEOUT)

    if len(ranges) <= 2:
        blobs = [_fetch(item) for item in ranges]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(ranges))) as pool:
            blobs = list(pool.map(_fetch, ranges))

    for key, data in blobs:
        if not data:
            continue
        with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as tf:
            tf.write(data)
            tmp_path = tf.name
        try:
            with _PYGRIB_LOCK:
                with pygrib.open(tmp_path) as grbs:
                    g = grbs.message(1)
                    out[key] = sampler.sample(g)
        except Exception:
            continue
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    DOWNLOAD_FAILURES.extend(f"{grib_url} {key}" for key, _, _ in ranges if key not in out)
    return out


def _pick_first(
    idx: list[tuple[int, int, int | None, str, str, str, str]],
    pred: Callable[[tuple[int, int, int | None, str, str, str, str]], bool],
) -> tuple[int, int | None] | None:
    for r in idx:
        if pred(r):
            return r[1], r[2]
    return None


def _fetch_nbm_cycle(
    init_ymd: str,
    stations_df: pd.DataFrame,
    sampler: _GridSampler,
) -> list[dict[str, object]]:
    """Fetch one 12Z NBM cycle aggregated into 24h windows ending at f024..f264."""
    init_ts = pd.Timestamp(f"{init_ymd[:4]}-{init_ymd[4:6]}-{init_ymd[6:8]} 12:00:00", tz="UTC")
    n_st = len(stations_df)
    sids = stations_df["station_id"].tolist()
    regs = stations_df["region"].tolist()

    # Fetch 6h chunks f006..f264 in parallel and aggregate into 24h windows.
    def _one_fh(fh: int) -> tuple[int, dict[str, np.ndarray]]:
        base = f"https://noaa-nbm-grib2-pds.s3.amazonaws.com/blend.{init_ymd}/12/core/blend.t12z.core.f{fh:03d}.co.grib2"
        idx = _parse_noaa_idx(base + ".idx")
        if not idx:
            return fh, {}
        f_str = f"{fh - 6}-{fh} hour acc fcst"
        ranges: list[tuple[str, int, int | None]] = []
        hit = _pick_first(idx, lambda r, fs=f_str: r[3] == "ASNOW" and r[4] == "surface" and r[5] == fs and r[6] == "")
        if hit:
            ranges.append(("asnow_det", hit[0], hit[1]))
        hit = _pick_first(idx, lambda r, fs=f_str: r[3] == "APCP" and r[4] == "surface" and r[5] == fs and r[6] == "")
        if hit:
            ranges.append(("apcp", hit[0], hit[1]))
        if fh <= 48:
            for pct, name in (("10% level", "asnow_p10"), ("50% level", "asnow_p50"), ("90% level", "asnow_p90")):
                h = _pick_first(
                    idx,
                    lambda r, fh=fh, pct=pct: r[3] == "ASNOW"
                    and r[4] == "surface"
                    and f"{fh - 6}-{fh} hour acc" in r[5]
                    and r[6] == pct,
                )
                if h:
                    ranges.append((name, h[0], h[1]))
        if fh % 24 == 0:
            hit = _pick_first(idx, lambda r: r[3] == "TMP" and r[4] == "2 m above ground" and r[6] == "")
            if hit:
                ranges.append(("t2m_k", hit[0], hit[1]))
            hit = _pick_first(idx, lambda r: r[3] == "SNOWLR" and r[4] == "surface" and r[6] == "")
            if hit:
                ranges.append(("slr", hit[0], hit[1]))
            hit = _pick_first(idx, lambda r: r[3] == "SNOWLVL" and "0 m above mean sea level" in r[4] and r[6] == "")
            if hit:
                ranges.append(("snowlvl_m", hit[0], hit[1]))
            hit = _pick_first(idx, lambda r: r[3] == "GUST" and r[4] == "10 m above ground" and r[6] == "")
            if hit:
                ranges.append(("gust_ms", hit[0], hit[1]))
        return fh, _decode_ranges(base, ranges, sampler)

    step_cache: dict[int, dict[str, np.ndarray]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as fh_pool:
        for fh, d in fh_pool.map(_one_fh, range(6, 265, 6)):
            if d:
                step_cache[fh] = d

    rows: list[dict[str, object]] = []
    for lead_h in NBM_LEADS_24H:
        sub_fhs = (lead_h - 18, lead_h - 12, lead_h - 6, lead_h)
        if not all(fh in step_cache and "asnow_det" in step_cache[fh] for fh in sub_fhs):
            continue
        asnow_det = np.zeros(n_st, dtype=np.float64)
        apcp_mm = np.zeros(n_st, dtype=np.float64)
        has_apcp = True
        has_q = all("asnow_p10" in step_cache[fh] and "asnow_p50" in step_cache[fh] and "asnow_p90" in step_cache[fh] for fh in sub_fhs)
        p10_m = np.zeros(n_st, dtype=np.float64)
        p50_m = np.zeros(n_st, dtype=np.float64)
        p90_m = np.zeros(n_st, dtype=np.float64)
        # Track step-wise spread with rho=0.75 matching production resorts.py
        step_sigma_sum = np.zeros(n_st, dtype=np.float64)
        step_sigma_sq = np.zeros(n_st, dtype=np.float64)
        t2m_list = []
        slr_list = []
        sl_list = []
        for fh in sub_fhs:
            d = step_cache[fh]
            asnow_det += np.nan_to_num(d["asnow_det"], nan=0.0)
            if "apcp" in d:
                apcp_mm += np.nan_to_num(d["apcp"], nan=0.0)
            else:
                has_apcp = False
            if has_q:
                s10 = np.nan_to_num(d["asnow_p10"], nan=0.0)
                s50 = np.nan_to_num(d["asnow_p50"], nan=0.0)
                s90 = np.nan_to_num(d["asnow_p90"], nan=0.0)
                p50_m += s50
                sig = np.maximum(0.0, (s90 - s10) / 2.5631)
                step_sigma_sum += sig
                step_sigma_sq += sig * sig
            if "t2m_k" in d:
                t2m_list.append(d["t2m_k"])
            if "slr" in d:
                slr_list.append(d["slr"])
            if "snowlvl_m" in d:
                sl_list.append(d["snowlvl_m"])

        if has_q:
            cum_sig = np.sqrt(0.75 * step_sigma_sum * step_sigma_sum + 0.25 * step_sigma_sq)
            p10_m = np.where(p50_m <= 0.0, 0.0, np.maximum(0.0, p50_m - 1.28155 * cum_sig))
            p90_m = np.where(p50_m <= 0.0, 0.0, p50_m + 1.28155 * cum_sig)
        else:
            p10_m[:] = np.nan
            p50_m[:] = np.nan
            p90_m[:] = np.nan

        t2m_c = np.nanmean(np.vstack(t2m_list), axis=0) - 273.15 if t2m_list else np.full(n_st, np.nan)
        slr_mean = np.nanmean(np.vstack(slr_list), axis=0) if slr_list else np.full(n_st, np.nan)
        sl_ft = np.nanmean(np.vstack(sl_list), axis=0) * M_TO_FT if sl_list else np.full(n_st, np.nan)
        gust_mph = step_cache[lead_h].get("gust_ms", np.full(n_st, np.nan)) * MPS_TO_MPH

        valid_end = init_ts + pd.Timedelta(hours=lead_h)
        for i in range(n_st):
            rows.append(
                {
                    "init_time_utc": init_ts,
                    "valid_end_utc": valid_end,
                    "lead_hours": int(lead_h),
                    "station_id": sids[i],
                    "region": regs[i],
                    "source": "nbm",
                    "snow_in": float(np.maximum(asnow_det[i] * M_TO_IN, 0.0)),
                    "snow_p10_in": float(p10_m[i] * M_TO_IN) if has_q else np.nan,
                    "snow_p50_in": float(p50_m[i] * M_TO_IN) if has_q else np.nan,
                    "snow_p90_in": float(p90_m[i] * M_TO_IN) if has_q else np.nan,
                    "qpf_in": float(np.maximum(apcp_mm[i] * MM_TO_IN, 0.0)) if has_apcp else np.nan,
                    "t2m_c": float(t2m_c[i]),
                    "slr": float(slr_mean[i]),
                    "snow_level_ft": float(sl_ft[i]),
                    "gust_mph": float(gust_mph[i]),
                }
            )
    return rows


def _fetch_hrrr_cycle(
    init_ymd: str,
    stations_df: pd.DataFrame,
    sampler: _GridSampler,
) -> list[dict[str, object]]:
    """Fetch 12Z HRRR f024 and f048 (0-1d and 0-2d differenced for day 2)."""
    init_ts = pd.Timestamp(f"{init_ymd[:4]}-{init_ymd[4:6]}-{init_ymd[6:8]} 12:00:00", tz="UTC")
    n_st = len(stations_df)
    sids = stations_df["station_id"].tolist()
    regs = stations_df["region"].tolist()

    fetched: dict[int, dict[str, np.ndarray]] = {}
    for fh, day_lbl in ((24, "0-1 day acc fcst"), (48, "0-2 day acc fcst")):
        base = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{init_ymd}/conus/hrrr.t12z.wrfsfcf{fh:02d}.grib2"
        idx = _parse_noaa_idx(base + ".idx")
        if not idx:
            continue
        ranges: list[tuple[str, int, int | None]] = []
        for var, key in (("ASNOW", "asnow_m"), ("APCP", "apcp_mm"), ("WEASD", "weasd_mm")):
            h = _pick_first(idx, lambda r, v=var, dl=day_lbl: r[3] == v and r[4] == "surface" and r[5] == dl)
            if h:
                ranges.append((key, h[0], h[1]))
        h = _pick_first(idx, lambda r: r[3] == "TMP" and r[4] == "2 m above ground")
        if h:
            ranges.append(("t2m_k", h[0], h[1]))
        h = _pick_first(idx, lambda r: r[3] == "DPT" and r[4] == "2 m above ground")
        if h:
            ranges.append(("d2m_k", h[0], h[1]))
        h = _pick_first(idx, lambda r: r[3] == "CSNOW" and r[4] == "surface")
        if h:
            ranges.append(("csnow", h[0], h[1]))
        fetched[fh] = _decode_ranges(base, ranges, sampler)

    rows: list[dict[str, object]] = []
    if 24 in fetched and "asnow_m" in fetched[24]:
        d24 = fetched[24]
        valid_end = init_ts + pd.Timedelta(hours=24)
        for i in range(n_st):
            rows.append(
                {
                    "init_time_utc": init_ts,
                    "valid_end_utc": valid_end,
                    "lead_hours": 24,
                    "station_id": sids[i],
                    "region": regs[i],
                    "source": "hrrr",
                    "snow_in": float(np.maximum(d24["asnow_m"][i] * M_TO_IN, 0.0)),
                    "qpf_in": float(np.maximum(d24["apcp_mm"][i] * MM_TO_IN, 0.0)) if "apcp_mm" in d24 else np.nan,
                    "weasd_in": float(np.maximum(d24["weasd_mm"][i] * MM_TO_IN, 0.0)) if "weasd_mm" in d24 else np.nan,
                    "t2m_c": float(d24["t2m_k"][i] - 273.15) if "t2m_k" in d24 else np.nan,
                    "d2m_c": float(d24["d2m_k"][i] - 273.15) if "d2m_k" in d24 else np.nan,
                    "csnow": float(d24["csnow"][i]) if "csnow" in d24 else np.nan,
                }
            )
    if 24 in fetched and 48 in fetched and "asnow_m" in fetched[24] and "asnow_m" in fetched[48]:
        d24, d48 = fetched[24], fetched[48]
        snow24 = np.maximum((d48["asnow_m"] - d24["asnow_m"]) * M_TO_IN, 0.0)
        qpf24 = (
            np.maximum((d48["apcp_mm"] - d24["apcp_mm"]) * MM_TO_IN, 0.0)
            if "apcp_mm" in d24 and "apcp_mm" in d48
            else np.full(n_st, np.nan)
        )
        weasd24 = (
            np.maximum((d48["weasd_mm"] - d24["weasd_mm"]) * MM_TO_IN, 0.0)
            if "weasd_mm" in d24 and "weasd_mm" in d48
            else np.full(n_st, np.nan)
        )
        valid_end = init_ts + pd.Timedelta(hours=48)
        for i in range(n_st):
            rows.append(
                {
                    "init_time_utc": init_ts,
                    "valid_end_utc": valid_end,
                    "lead_hours": 48,
                    "station_id": sids[i],
                    "region": regs[i],
                    "source": "hrrr",
                    "snow_in": float(snow24[i]),
                    "qpf_in": float(qpf24[i]),
                    "weasd_in": float(weasd24[i]),
                    "t2m_c": float(d48["t2m_k"][i] - 273.15) if "t2m_k" in d48 else np.nan,
                    "d2m_c": float(d48["d2m_k"][i] - 273.15) if "d2m_k" in d48 else np.nan,
                    "csnow": float(d48["csnow"][i]) if "csnow" in d48 else np.nan,
                }
            )
    return rows


def _simple_temp_snow(apcp_in: np.ndarray, t2m_c: np.ndarray, csnow: np.ndarray | None = None) -> np.ndarray:
    """Simple physical baseline for global models without ASNOW: 10:1 gated by CSNOW or T2m<=1C."""
    if csnow is not None and np.any(np.isfinite(csnow)):
        frac = np.where(np.isfinite(csnow), np.clip(csnow, 0.0, 1.0), (t2m_c <= 1.0).astype(float))
    else:
        # Smooth ramp from 0C (1.0) to 2.5C (0.0)
        frac = np.clip((2.0 - t2m_c) / 2.5, 0.0, 1.0)
    return np.maximum(apcp_in * frac * 10.0, 0.0)


def _fetch_gfs_cycle(
    init_ymd: str,
    stations_df: pd.DataFrame,
    sampler: _GridSampler,
) -> list[dict[str, object]]:
    """Fetch 12Z GFS 24h steps f024..f360 plus upper-air 850/700/500 hPa fields."""
    init_ts = pd.Timestamp(f"{init_ymd[:4]}-{init_ymd[4:6]}-{init_ymd[6:8]} 12:00:00", tz="UTC")
    n_st = len(stations_df)
    sids = stations_df["station_id"].tolist()
    regs = stations_df["region"].tolist()

    def _one_fh(fh: int) -> tuple[int, dict[str, np.ndarray]]:
        base = f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{init_ymd}/12/atmos/gfs.t12z.pgrb2.0p25.f{fh:03d}"
        idx = _parse_noaa_idx(base + ".idx")
        if not idx:
            return fh, {}
        day_n = fh // 24
        ranges: list[tuple[str, int, int | None]] = []
        h = _pick_first(idx, lambda r, d=day_n: r[3] == "APCP" and r[4] == "surface" and r[5] == f"0-{d} day acc fcst")
        if h:
            ranges.append(("apcp_cum_mm", h[0], h[1]))
        h = _pick_first(idx, lambda r: r[3] == "WEASD" and r[4] == "surface" and "acc" not in r[5])
        if h:
            ranges.append(("weasd_mm", h[0], h[1]))
        h = _pick_first(idx, lambda r: r[3] == "CSNOW" and r[4] == "surface" and "ave fcst" in r[5])
        if h:
            ranges.append(("csnow_ave", h[0], h[1]))
        h = _pick_first(idx, lambda r: r[3] == "TMP" and r[4] == "2 m above ground")
        if h:
            ranges.append(("t2m_k", h[0], h[1]))
        h = _pick_first(idx, lambda r: r[3] == "DPT" and r[4] == "2 m above ground")
        if h:
            ranges.append(("d2m_k", h[0], h[1]))
        h = _pick_first(idx, lambda r: r[3] == "RH" and r[4] == "2 m above ground")
        if h:
            ranges.append(("rh2m", h[0], h[1]))
        for var, lvl, kname in (
            ("TMP", 850, "t850"),
            ("TMP", 700, "t700"),
            ("RH", 700, "rh700"),
            ("UGRD", 700, "u700"),
            ("VGRD", 700, "v700"),
            ("VVEL", 700, "w700"),
        ):
            h = _pick_first(idx, lambda r, v=var, l=lvl: r[3] == v and r[4] == f"{l} mb")
            if h:
                ranges.append((kname, h[0], h[1]))
        return fh, _decode_ranges(base, ranges, sampler)

    fetched: dict[int, dict[str, np.ndarray]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as fh_pool:
        for fh, d in fh_pool.map(_one_fh, GFS_LEADS_24H):
            if d:
                fetched[fh] = d

    rows: list[dict[str, object]] = []
    prev_apcp = np.zeros(n_st, dtype=np.float64)
    prev_weasd = np.full(n_st, np.nan, dtype=np.float64)
    # Grab f000 WEASD only if needed (optional; first day uses CSNOW/T2m baseline)
    for fh in GFS_LEADS_24H:
        if fh not in fetched or "apcp_cum_mm" not in fetched[fh]:
            continue
        d = fetched[fh]
        apcp_cum = d["apcp_cum_mm"]
        apcp_24_mm = np.maximum(apcp_cum - prev_apcp, 0.0)
        prev_apcp = apcp_cum
        apcp_24_in = apcp_24_mm * MM_TO_IN
        t2m_c = d["t2m_k"] - 273.15 if "t2m_k" in d else np.full(n_st, np.nan)
        csnow = d.get("csnow_ave")
        snow_in = _simple_temp_snow(apcp_24_in, t2m_c, csnow)
        dweasd_in = np.full(n_st, np.nan)
        if "weasd_mm" in d:
            if np.any(np.isfinite(prev_weasd)):
                dweasd_in = np.maximum(d["weasd_mm"] - prev_weasd, 0.0) * MM_TO_IN
            prev_weasd = d["weasd_mm"]

        valid_end = init_ts + pd.Timedelta(hours=fh)
        for i in range(n_st):
            rec: dict[str, object] = {
                "init_time_utc": init_ts,
                "valid_end_utc": valid_end,
                "lead_hours": int(fh),
                "station_id": sids[i],
                "region": regs[i],
                "source": "gfs",
                "snow_in": float(snow_in[i]),
                "qpf_in": float(apcp_24_in[i]),
                "dweasd_in": float(dweasd_in[i]),
                "csnow": float(csnow[i]) if csnow is not None else np.nan,
                "t2m_c": float(t2m_c[i]),
                "d2m_c": float(d["d2m_k"][i] - 273.15) if "d2m_k" in d else np.nan,
                "rh2m": float(d["rh2m"][i]) if "rh2m" in d else np.nan,
            }
            for lvl in (850, 700, 500):
                for kpre in ("t", "rh", "u", "v", "w"):
                    col = f"{kpre}{lvl}"
                    rec[col] = float(d[col][i]) if col in d else np.nan
            rows.append(rec)
    return rows


def _parse_ifs_index(url: str) -> list[dict[str, object]] | None:
    raw = _http_get(url, timeout=15)
    if not raw:
        return None
    recs: list[dict[str, object]] = []
    for line in raw.decode("utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return recs


def _fetch_ifs_cycle(
    init_ymd: str,
    stations_df: pd.DataFrame,
    sampler: _GridSampler,
) -> list[dict[str, object]]:
    """Fetch 12Z ECMWF IFS Open Data from GCS (oper f024..f240, enfo cf f264..f360)."""
    # GCS ECMWF open-data 0p25 archive starts 2024-02-29.
    if init_ymd < "20240229":
        return []
    init_ts = pd.Timestamp(f"{init_ymd[:4]}-{init_ymd[4:6]}-{init_ymd[6:8]} 12:00:00", tz="UTC")
    n_st = len(stations_df)
    sids = stations_df["station_id"].tolist()
    regs = stations_df["region"].tolist()

    specs: list[tuple[int, str, str, str | None]] = [
        (fh, "oper", "fc", None) for fh in IFS_OPER_LEADS
    ] + [
        (fh, "enfo", "ef", "cf") for fh in IFS_ENFO_LEADS
    ]

    def _one_spec(spec: tuple[int, str, str, str | None]) -> tuple[int, dict[str, np.ndarray]]:
        fh, stream, ext, ftype = spec
        base = f"https://storage.googleapis.com/ecmwf-open-data/{init_ymd}/12z/ifs/0p25/{stream}/{init_ymd}120000-{fh}h-{stream}-{ext}"
        idx = _parse_ifs_index(base + ".index")
        if ftype is not None:
            idx = [r for r in idx or [] if r.get("type") == ftype]
            if not idx:
                # Since mid-2026 ECMWF publishes the control run only in the oper stream.
                base = f"https://storage.googleapis.com/ecmwf-open-data/{init_ymd}/12z/ifs/0p25/oper/{init_ymd}120000-{fh}h-oper-fc"
                idx = _parse_ifs_index(base + ".index")
        if not idx:
            return fh, {}
        ranges: list[tuple[str, int, int | None]] = []
        for r in idx:
            param = r.get("param")
            lt = r.get("levtype")
            lvl = str(r.get("levelist", ""))
            off = int(r["_offset"])
            length = int(r["_length"])
            end = off + length - 1
            if lt == "sfc" and param in ("tp", "2t", "2d", "10u", "10v"):
                ranges.append((str(param), off, end))
            elif stream == "oper" and lt == "pl" and (
                (lvl == "850" and param == "t")
                or (lvl == "700" and param in ("t", "r", "u", "v", "w"))
            ):
                ranges.append((f"{param}{lvl}", off, end))
        if not ranges:
            return fh, {}
        return fh, _decode_ranges(base + ".grib2", ranges, sampler)

    fetched: dict[int, dict[str, np.ndarray]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as fh_pool:
        for fh, d in fh_pool.map(_one_spec, specs):
            if d:
                fetched[fh] = d

    rows: list[dict[str, object]] = []
    prev_tp_m = np.zeros(n_st, dtype=np.float64)
    for fh, stream, _, _ in specs:
        if fh not in fetched or "tp" not in fetched[fh]:
            continue
        d = fetched[fh]
        tp_m = d["tp"]
        tp_24_m = np.maximum(tp_m - prev_tp_m, 0.0)
        prev_tp_m = tp_m
        apcp_24_in = tp_24_m * M_TO_IN
        t2m_c = d["2t"] - 273.15 if "2t" in d else np.full(n_st, np.nan)
        snow_in = _simple_temp_snow(apcp_24_in, t2m_c, None)

        valid_end = init_ts + pd.Timedelta(hours=fh)
        for i in range(n_st):
            rec: dict[str, object] = {
                "init_time_utc": init_ts,
                "valid_end_utc": valid_end,
                "lead_hours": int(fh),
                "station_id": sids[i],
                "region": regs[i],
                "source": "ifs",
                "stream": stream,
                "snow_in": float(snow_in[i]),
                "qpf_in": float(apcp_24_in[i]),
                "t2m_c": float(t2m_c[i]),
                "d2m_c": float(d["2d"][i] - 273.15) if "2d" in d else np.nan,
                "u10m": float(d["10u"][i]) if "10u" in d else np.nan,
                "v10m": float(d["10v"][i]) if "10v" in d else np.nan,
            }
            for lvl in (850, 700, 500):
                for kpre in ("t", "r", "u", "v", "w"):
                    col = f"{kpre}{lvl}"
                    rec[col] = float(d[col][i]) if col in d else np.nan
            rows.append(rec)
    return rows


def fetch_static_elevations(
    stations_df: pd.DataFrame,
    *,
    force: bool = False,
    out_path: Path | None = None,
    sampler: type[_GridSampler] = _GridSampler,
) -> pd.DataFrame:
    """Fetch model surface elevation (HGT:surface) once per source at target stations."""
    target = out_path if out_path is not None else STATIC_ELEV_PARQUET
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not force:
        return pd.read_parquet(target)

    lats = stations_df["lat"].to_numpy(dtype=np.float64)
    lons = stations_df["lon"].to_numpy(dtype=np.float64)
    out = stations_df[["station_id", "region", "elevation_ft"]].copy()

    # HRRR HGT:surface (m -> ft)
    hrrr_base = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.20250115/conus/hrrr.t12z.wrfsfcf00.grib2"
    idx = _parse_noaa_idx(hrrr_base + ".idx")
    if idx:
        h = _pick_first(idx, lambda r: r[3] == "HGT" and r[4] == "surface")
        if h:
            d = _decode_ranges(hrrr_base, [("hgt", h[0], h[1])], sampler(lats, lons))
            if "hgt" in d:
                out["hrrr_elev_ft"] = np.round(d["hgt"] * M_TO_FT, 1)

    # GFS HGT:surface (m -> ft)
    gfs_base = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.20250115/12/atmos/gfs.t12z.pgrb2.0p25.f000"
    idx = _parse_noaa_idx(gfs_base + ".idx")
    if idx:
        h = _pick_first(idx, lambda r: r[3] == "HGT" and r[4] == "surface")
        if h:
            d = _decode_ranges(gfs_base, [("hgt", h[0], h[1])], sampler(lats, lons))
            if "hgt" in d:
                out["gfs_elev_ft"] = np.round(d["hgt"] * M_TO_FT, 1)

    # IFS orography (z at sfc, m^2/s^2 -> ft)
    ifs_base = "https://storage.googleapis.com/ecmwf-open-data/20250115/12z/ifs/0p25/oper/20250115120000-0h-oper-fc"
    iidx = _parse_ifs_index(ifs_base + ".index")
    if iidx:
        for r in iidx:
            if r.get("levtype") == "sfc" and r.get("param") == "z":
                off, length = int(r["_offset"]), int(r["_length"])
                d = _decode_ranges(ifs_base + ".grib2", [("z", off, off + length - 1)], sampler(lats, lons))
                if "z" in d:
                    out["ifs_elev_ft"] = np.round((d["z"] / G0) * M_TO_FT, 1)
                break

    # NBM: check HGT or fallback to HRRR 2.5/3km DEM (note NBM core omits HGT:sfc; record explicitly)
    out["nbm_elev_ft"] = out.get("hrrr_elev_ft", np.nan)
    out.to_parquet(target, index=False)
    return out


def _run_source_backfill(
    source_name: str,
    init_dates: Sequence[str],
    stations_df: pd.DataFrame,
    fetch_fn: Callable[[str, pd.DataFrame, _GridSampler], list[dict[str, object]]],
    *,
    out_dir: Path | None = None,
    max_workers: int = 8,
    save_every: int = 12,
) -> pd.DataFrame:
    target_dir = out_dir if out_dir is not None else FORECASTS_DIR
    out_path = target_dir / f"{source_name}.parquet"
    target_dir.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        existing = pd.read_parquet(out_path)
        done_dates = set(
            pd.to_datetime(existing["init_time_utc"], utc=True).dt.strftime("%Y%m%d").unique()
        )
    else:
        existing = pd.DataFrame()
        done_dates = set()

    todo = [d for d in init_dates if d not in done_dates]
    print(f"[{source_name}] total={len(init_dates)} already_done={len(done_dates)} todo={len(todo)}", flush=True)
    if not todo:
        return existing

    lats = stations_df["lat"].to_numpy(dtype=np.float64)
    lons = stations_df["lon"].to_numpy(dtype=np.float64)
    sampler = _GridSampler(lats, lons)

    new_rows: list[dict[str, object]] = []
    t0 = time.time()
    done_count = 0
    nonempty_count = 0

    def _flush() -> pd.DataFrame:
        nonlocal existing, new_rows
        if not new_rows:
            return existing
        chunk = pd.DataFrame(new_rows)
        new_rows = []
        existing = pd.concat([existing, chunk], ignore_index=True) if not existing.empty else chunk
        existing = existing.drop_duplicates(
            subset=["station_id", "init_time_utc", "valid_end_utc", "source"], keep="last"
        ).sort_values(["init_time_utc", "lead_hours", "station_id"]).reset_index(drop=True)
        existing.to_parquet(out_path, index=False)
        return existing

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(fetch_fn, ymd, stations_df, sampler): ymd for ymd in todo}
        for fut in concurrent.futures.as_completed(futs):
            done_count += 1
            try:
                rows = fut.result()
                if rows:
                    new_rows.extend(rows)
                    nonempty_count += 1
            except Exception as exc:
                print(f"[{source_name}] {futs[fut]} error: {exc}", flush=True)
            if done_count % save_every == 0 or done_count == len(todo):
                _flush()
                elapsed = time.time() - t0
                print(
                    f"[{source_name}] {done_count}/{len(todo)} (ok={nonempty_count}) "
                    f"rows={len(existing)} elapsed={elapsed:.1f}s",
                    flush=True,
                )

    return existing


def run_backfill_custom(
    stations_df: pd.DataFrame,
    out_dir: Path,
    *,
    sources: Sequence[str] = ("nbm", "hrrr", "gfs", "ifs"),
    stride_days: int = 6,
    max_workers: int = 4,
    limit_cycles: int | None = None,
) -> dict[str, int]:
    """Run resumable historical backfill for any station table into out_dir."""
    init_dates = build_init_dates(stride_days=stride_days)
    if limit_cycles is not None:
        init_dates = init_dates[:limit_cycles]

    fetch_static_elevations(stations_df, out_path=out_dir / "grid_elevations.parquet")

    dispatch = {
        "nbm": (_fetch_nbm_cycle, min(max_workers, 4)),
        "hrrr": (_fetch_hrrr_cycle, max_workers),
        "gfs": (_fetch_gfs_cycle, min(max_workers, 4)),
        "ifs": (_fetch_ifs_cycle, min(max_workers, 4)),
    }
    counts: dict[str, int] = {}
    for src in sources:
        if src not in dispatch:
            raise ValueError(f"Unknown backfill source: {src}")
        fn, mw = dispatch[src]
        df = _run_source_backfill(src, init_dates, stations_df, fn, out_dir=out_dir, max_workers=mw)
        counts[src] = int(len(df))
    return counts


def run_backfill(
    sources: Sequence[str] = ("nbm", "hrrr", "gfs", "ifs"),
    *,
    stride_days: int = 3,
    max_workers: int = 8,
    limit_cycles: int | None = None,
) -> dict[str, int]:
    """Run resumable historical backfill for all requested baseline sources."""
    stations_df, _ = load_truth()
    return run_backfill_custom(
        stations_df,
        FORECASTS_DIR,
        sources=sources,
        stride_days=stride_days,
        max_workers=max_workers,
        limit_cycles=limit_cycles,
    )
