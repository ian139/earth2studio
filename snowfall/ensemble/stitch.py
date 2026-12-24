"""Stitched 0-15 day multi-model ensemble alignment (HRRR/HRDPS + GEFS/IFS-ENS/AIFS-ENS)."""

from __future__ import annotations

import math
import time
from email.utils import parsedate_to_datetime
from typing import Any, Mapping

import httpx
import numpy as np
import pandas as pd

from snowfall.catalog import PilotResort

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
OPEN_METEO_META_URL = "https://api.open-meteo.com/data/{domain}/static/meta.json"

# Verified Open-Meteo /data/<domain>/static/meta.json domain paths per API model name.
OPEN_METEO_META_DOMAINS: dict[str, str] = {
    "ncep_hrrr_conus": "ncep_hrrr_conus",
    "ncep_nbm_conus": "ncep_nbm_conus",
    "gem_hrdps_continental": "cmc_gem_hrdps",
    "gfs_seamless": "ncep_gefs025",
    "ecmwf_ifs025": "ecmwf_ifs025_ensemble",
}

# Minimum expected forecast lead horizon (hours) per model; shorter responses are treated as stale.
EXPECTED_MIN_HORIZON_H: dict[str, int] = {
    "ncep_hrrr_conus": 18,
    "gem_hrdps_continental": 24,
    "ncep_nbm_conus": 120,
    "gfs_seamless": 168,
    "ecmwf_ifs025": 168,
}

STALE_FEED_AGE_H = 999.0
_META_TTL_S = 300.0
_META_CACHE: dict[str, tuple[float, float | None]] = {}


def clear_meta_cache() -> None:
    """Clear the process-local Open-Meteo metadata cache."""
    _META_CACHE.clear()


def _parse_http_datetime(value: str | None) -> pd.Timestamp | None:
    if not value:
        return None
    try:
        dt = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    ts = pd.Timestamp(dt)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _fetch_model_init_epoch(
    http: httpx.Client,
    model: str,
    *,
    meta_cache: dict[str, float | None] | None = None,
) -> float | None:
    """Fetch and cache `last_run_initialisation_time` (Unix seconds) for a model."""
    domain = OPEN_METEO_META_DOMAINS.get(model)
    if domain is None:
        return None

    if meta_cache is not None and domain in meta_cache:
        return meta_cache[domain]
    if meta_cache is None and domain in _META_CACHE:
        fetched_at, cached_epoch = _META_CACHE[domain]
        if (time.monotonic() - fetched_at) < _META_TTL_S:
            return cached_epoch

    init_epoch: float | None = None
    try:
        resp = http.get(OPEN_METEO_META_URL.format(domain=domain))
        if resp.status_code == 200:
            raw = resp.json().get("last_run_initialisation_time")
            if raw is not None:
                val = float(raw)
                if math.isfinite(val):
                    init_epoch = val
    except (httpx.HTTPError, ValueError, TypeError, AttributeError):
        init_epoch = None

    if meta_cache is not None:
        meta_cache[domain] = init_epoch
    else:
        _META_CACHE[domain] = (time.monotonic(), init_epoch)
    return init_epoch


def compute_feed_age_hours(
    model: str,
    df_h: pd.DataFrame,
    *,
    now_utc: pd.Timestamp,
    meta_init_epoch: float | None = None,
    response_headers: Mapping[str, str] | None = None,
) -> float:
    """Compute real feed age in hours from Open-Meteo metadata, HTTP headers, or horizon.

    Returns `STALE_FEED_AGE_H` (`999.0`) when data is empty or shorter than the model's
    expected minimum forecast horizon.
    """
    if df_h.empty or "lead_hours" not in df_h.columns:
        return STALE_FEED_AGE_H

    max_lead = float(pd.to_numeric(df_h["lead_hours"], errors="coerce").max())
    min_horizon = float(EXPECTED_MIN_HORIZON_H.get(model, 12))
    if not math.isfinite(max_lead) or max_lead < min_horizon:
        return STALE_FEED_AGE_H

    now_ts = pd.to_datetime(now_utc, utc=True)
    if meta_init_epoch is not None and math.isfinite(float(meta_init_epoch)):
        return round(max((now_ts.timestamp() - float(meta_init_epoch)) / 3600.0, 0.0), 2)

    lower_headers = {k.lower(): v for k, v in (response_headers or {}).items()}
    last_mod = _parse_http_datetime(lower_headers.get("last-modified"))
    if last_mod is not None:
        return round(max((now_ts - last_mod).total_seconds() / 3600.0, 0.0), 2)

    if "valid_end_utc" in df_h.columns:
        first_valid = pd.to_datetime(df_h["valid_end_utc"], utc=True).min()
        if pd.notna(first_valid):
            date_hdr = _parse_http_datetime(lower_headers.get("date"))
            ref_ts = date_hdr if date_hdr is not None else now_ts
            return round(max((ref_ts - first_valid).total_seconds() / 3600.0, 0.0), 2)

    return STALE_FEED_AGE_H


def handoff_weight(
    lead_hours: np.ndarray | float,
    *,
    center_h: float = 48.0,
    width_h: float = 12.0,
) -> np.ndarray:
    """Smooth cosine blend weight for regional (HRRR/HRDPS) models across the 48 h handoff.

    Returns `1.0` for `lead_hours <= center_h - width_h` (<= 36 h), smoothly transitions
    via half-cosine to `0.0` at `lead_hours >= center_h + width_h` (>= 60 h).
    Global ensemble weight is `1.0 - handoff_weight(lead_hours)`.
    """
    lh = np.asarray(lead_hours, dtype=np.float64)
    lo = center_h - width_h
    hi = center_h + width_h
    t = np.clip((lh - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * t))


def align_accumulation_to_6h(
    df: pd.DataFrame,
    *,
    native_step_hours: int,
    sum_cols: tuple[str, ...] = ("snowfall_mm", "qpf_mm"),
    mean_cols: tuple[str, ...] = ("t2m_c", "tw2m_c", "r2m", "wind_gust_mps", "slr", "snow_level_m"),
) -> pd.DataFrame:
    """Align 1 h (HRRR/HRDPS), 3 h (GEFS), or 6 h (IFS/AIFS) accumulations to 6 h blocks.

    Groups by `(resort_slug, source, member_id, init_time_utc)` and 6-hour lead buckets
    `bucket_lead = ceil(lead_hours / 6) * 6`, summing accumulation variables (`snowfall_mm`,
    `qpf_mm`) so total precipitation is strictly conserved across all cadences.
    """
    if df.empty:
        return df.copy()
    if native_step_hours not in (1, 3, 6):
        raise ValueError(f"Unsupported native_step_hours={native_step_hours}; expected 1, 3, or 6")

    work = df.copy()
    work["init_time_utc"] = pd.to_datetime(work["init_time_utc"], utc=True)
    work["lead_hours"] = pd.to_numeric(work["lead_hours"], errors="coerce").astype(int)
    work = work[work["lead_hours"] > 0]
    work["bucket_lead"] = ((work["lead_hours"] - 1) // 6 + 1) * 6

    key_cols = [
        c for c in ("resort_slug", "region", "source", "member_id", "init_time_utc", "bucket_lead")
        if c in work.columns
    ]
    agg: dict[str, str] = {}
    for c in sum_cols:
        if c in work.columns:
            agg[c] = "sum"
    for c in mean_cols:
        if c in work.columns:
            agg[c] = "mean"

    grouped = work.groupby(key_cols, sort=True, as_index=False).agg(agg)
    grouped = grouped.rename(columns={"bucket_lead": "lead_hours"})
    grouped["valid_end_utc"] = grouped["init_time_utc"] + pd.to_timedelta(
        grouped["lead_hours"], unit="h"
    )
    grouped["valid_start_utc"] = grouped["valid_end_utc"] - pd.Timedelta(hours=6)
    grouped["window_hours"] = 6
    return grouped


def _resample_sorted_members(values: np.ndarray, n_target: int) -> np.ndarray:
    """Quantile-preserving resampling of a 1D ensemble array to `n_target` sorted members."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.zeros(n_target, dtype=np.float64)
    if arr.size == 1:
        return np.full(n_target, arr[0], dtype=np.float64)
    src_q = np.linspace(0.0, 1.0, arr.size)
    dst_q = np.linspace(0.0, 1.0, n_target)
    return np.interp(dst_q, src_q, arr)


def stitch_ensembles(
    regional_df: pd.DataFrame,
    global_df: pd.DataFrame,
    *,
    n_target_members: int = 31,
    handoff_center_h: float = 48.0,
    handoff_width_h: float = 12.0,
    source_name: str = "stitched_0_15d",
) -> pd.DataFrame:
    """Stitch 0-48h regional (HRRR/HRDPS) and 0-15d global ensembles preserving distributions.

    At each `(resort_slug, lead_hours)` step, resamples regional and global member
    distributions onto `n_target_members` ordered quantiles and blends them with
    `w_reg = handoff_weight(lead_hours)` so the 48 h handoff has zero jump and
    preserves full ensemble spread rather than collapsing to a mean.
    """
    reg = regional_df.copy() if not regional_df.empty else pd.DataFrame()
    glb = global_df.copy() if not global_df.empty else pd.DataFrame()
    if reg.empty and glb.empty:
        return pd.DataFrame()

    all_keys_frames = []
    for frame in (reg, glb):
        if not frame.empty:
            cols = [c for c in ("resort_slug", "region", "init_time_utc", "lead_hours") if c in frame.columns]
            all_keys_frames.append(frame[cols].drop_duplicates())
    keys_df = pd.concat(all_keys_frames, ignore_index=True).drop_duplicates(
        subset=["resort_slug", "lead_hours"]
    ).sort_values(["resort_slug", "lead_hours"])

    rows: list[dict[str, Any]] = []
    for _, key in keys_df.iterrows():
        slug = str(key["resort_slug"])
        region = str(key.get("region", "unknown"))
        init_ts = pd.to_datetime(key["init_time_utc"], utc=True)
        lh = int(key["lead_hours"])
        valid_end = init_ts + pd.Timedelta(hours=lh)
        valid_start = valid_end - pd.Timedelta(hours=6)

        r_sub = (
            reg[(reg["resort_slug"] == slug) & (reg["lead_hours"] == lh)]
            if not reg.empty
            else pd.DataFrame()
        )
        g_sub = (
            glb[(glb["resort_slug"] == slug) & (glb["lead_hours"] == lh)]
            if not glb.empty
            else pd.DataFrame()
        )

        w_reg = float(handoff_weight(lh, center_h=handoff_center_h, width_h=handoff_width_h))
        if r_sub.empty:
            w_reg = 0.0
        elif g_sub.empty:
            w_reg = 1.0
        w_glb = 1.0 - w_reg

        def _blend_dist(col: str, default: float = 0.0) -> np.ndarray:
            r_arr = (
                _resample_sorted_members(r_sub[col].to_numpy(), n_target_members)
                if (not r_sub.empty and col in r_sub.columns)
                else np.full(n_target_members, default)
            )
            g_arr = (
                _resample_sorted_members(g_sub[col].to_numpy(), n_target_members)
                if (not g_sub.empty and col in g_sub.columns)
                else np.full(n_target_members, default)
            )
            return w_reg * r_arr + w_glb * g_arr

        qsf_m = np.maximum(_blend_dist("snowfall_mm", 0.0), 0.0)
        qpf_m = np.maximum(_blend_dist("qpf_mm", 0.0), 0.0)
        slr_m = np.clip(_blend_dist("slr", 10.0), 1.0, 35.0)
        tw_m = _blend_dist("tw2m_c", -2.0)
        sl_m = np.maximum(_blend_dist("snow_level_m", 1500.0), 0.0)
        gust_m = np.maximum(_blend_dist("wind_gust_mps", 5.0), 0.0)

        rows.extend(
            {
                "init_time_utc": init_ts,
                "valid_start_utc": valid_start,
                "valid_end_utc": valid_end,
                "window_hours": 6,
                "lead_hours": lh,
                "resort_slug": slug,
                "region": region,
                "source": source_name,
                "member_id": m,
                "snowfall_mm": float(qsf_m[m]),
                "qpf_mm": float(qpf_m[m]),
                "slr": float(slr_m[m]),
                "tw2m_c": float(tw_m[m]),
                "snow_level_m": float(sl_m[m]),
                "wind_gust_mps": float(gust_m[m]),
                "regional_weight": w_reg,
            }
            for m in range(n_target_members)
        )

    return pd.DataFrame(rows)


def parse_open_meteo_hourly(
    payload: Mapping[str, Any],
    resort: PilotResort,
    *,
    source: str,
    init_time_utc: pd.Timestamp,
) -> pd.DataFrame:
    """Parse an Open-Meteo hourly forecast or ensemble JSON payload into canonical rows."""
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    if not times:
        return pd.DataFrame()

    valid_times = pd.to_datetime(times, utc=True)
    lead_hours = ((valid_times - init_time_utc).total_seconds() / 3600.0).round().astype(int)

    # Detect ensemble member suffixes (`precipitation_member01`, ...) vs deterministic
    precip_keys = [k for k in hourly if k == "precipitation" or k.startswith("precipitation_member")]
    if not precip_keys:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for m_idx, p_key in enumerate(sorted(precip_keys)):
        suffix = p_key.removeprefix("precipitation")
        p_vals = np.asarray([np.nan if v is None else float(v) for v in hourly[p_key]], dtype=np.float64)
        s_key = f"snowfall{suffix}" if f"snowfall{suffix}" in hourly else "snowfall"
        t_key = f"temperature_2m{suffix}" if f"temperature_2m{suffix}" in hourly else "temperature_2m"
        r_key = f"relative_humidity_2m{suffix}" if f"relative_humidity_2m{suffix}" in hourly else "relative_humidity_2m"
        g_key = f"wind_gusts_10m{suffix}" if f"wind_gusts_10m{suffix}" in hourly else "wind_gusts_10m"
        fl_key = f"freezing_level_height{suffix}" if f"freezing_level_height{suffix}" in hourly else "freezing_level_height"

        # Open-Meteo snowfall is in cm -> convert to mm (* 10.0)
        s_vals = (
            np.asarray([0.0 if v is None else float(v) * 10.0 for v in hourly[s_key]], dtype=np.float64)
            if s_key in hourly
            else np.zeros_like(p_vals)
        )
        t_vals = (
            np.asarray([np.nan if v is None else float(v) for v in hourly[t_key]], dtype=np.float64)
            if t_key in hourly
            else np.full_like(p_vals, -2.0)
        )
        r_vals = (
            np.asarray([85.0 if v is None else float(v) for v in hourly[r_key]], dtype=np.float64)
            if r_key in hourly
            else np.full_like(p_vals, 85.0)
        )
        # Open-Meteo wind_gusts_10m default is km/h unless wind_speed_unit=ms; caller requests ms
        g_vals = (
            np.asarray([5.0 if v is None else float(v) for v in hourly[g_key]], dtype=np.float64)
            if g_key in hourly
            else np.full_like(p_vals, 5.0)
        )
        fl_vals = (
            np.asarray([1500.0 if v is None else float(v) for v in hourly[fl_key]], dtype=np.float64)
            if fl_key in hourly
            else np.full_like(p_vals, 1500.0)
        )

        # Approximate wet-bulb from T, RH for hourly fast path (refined in elevation profile)
        tw_vals = t_vals - (100.0 - np.clip(r_vals, 0.0, 100.0)) / 18.0
        slr_vals = np.where(p_vals > 0.2, np.clip(s_vals / np.maximum(p_vals, 0.2), 1.0, 30.0), 10.0)

        for i in range(len(valid_times)):
            lh = int(lead_hours[i])
            if lh <= 0 or lh > 360:
                continue
            rows.append(
                {
                    "init_time_utc": init_time_utc,
                    "valid_end_utc": valid_times[i],
                    "lead_hours": lh,
                    "resort_slug": resort.slug,
                    "region": resort.region,
                    "source": source,
                    "member_id": m_idx,
                    "qpf_mm": float(np.nan_to_num(p_vals[i], nan=0.0)),
                    "snowfall_mm": float(np.nan_to_num(s_vals[i], nan=0.0)),
                    "t2m_c": float(np.nan_to_num(t_vals[i], nan=-2.0)),
                    "tw2m_c": float(np.nan_to_num(tw_vals[i], nan=-2.5)),
                    "r2m": float(np.nan_to_num(r_vals[i], nan=85.0)),
                    "wind_gust_mps": float(np.nan_to_num(g_vals[i], nan=5.0)),
                    "snow_level_m": float(np.nan_to_num(fl_vals[i], nan=1500.0)),
                    "slr": float(slr_vals[i]),
                }
            )
    return pd.DataFrame(rows)


def fetch_live_multimodel_point(
    resort: PilotResort,
    *,
    init_time_utc: pd.Timestamp | None = None,
    timeout: float = 30.0,
    client: httpx.Client | None = None,
    now_utc: pd.Timestamp | None = None,
    meta_cache: dict[str, float | None] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Fetch live 0-48h regional (HRRR/HRDPS) and 0-15d global ensemble (GEFS+IFS) feeds.

    Uses public CC-BY-4.0 / public-domain Open-Meteo endpoints on M5 Ultra with zero
    GRIB download overhead, returning `(regional_6h, global_6h, feed_ages_hours)`.
    """
    now_ts = (
        pd.Timestamp.now(tz="UTC")
        if now_utc is None
        else pd.to_datetime(now_utc, utc=True)
    )
    init_ts = (
        now_ts.floor("6h")
        if init_time_utc is None
        else pd.to_datetime(init_time_utc, utc=True)
    )
    elev_m = round(resort.mid_ft * 0.3048, 1)
    hourly_vars = "precipitation,snowfall,temperature_2m,relative_humidity_2m,wind_gusts_10m,freezing_level_height"

    owns_client = client is None
    http = client or httpx.Client(timeout=timeout)
    regional_frames: list[pd.DataFrame] = []
    global_frames: list[pd.DataFrame] = []
    feed_ages: dict[str, float] = {}

    def _get_with_retry(
        url: str, params: dict[str, Any], retries: int = 3
    ) -> tuple[dict[str, Any], httpx.Headers]:
        last_exc: Exception | None = None
        for attempt in range(retries):
            try:
                resp = http.get(url, params=params)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                return resp.json(), resp.headers
            except (httpx.TimeoutException, httpx.HTTPError) as exc:
                last_exc = exc
                if attempt < retries - 1:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"Open-Meteo request failed for {url}") from last_exc

    try:
        # 1. Regional 0-48h: HRRR CONUS (+ HRDPS for northern Green Mountains)
        reg_models = ["ncep_hrrr_conus"]
        if resort.region == "green_mountains":
            reg_models.append("gem_hrdps_continental")
        for model in reg_models:
            try:
                data, headers = _get_with_retry(
                    OPEN_METEO_FORECAST_URL,
                    {
                        "latitude": resort.lat,
                        "longitude": resort.lon,
                        "elevation": elev_m,
                        "hourly": hourly_vars,
                        "models": model,
                        "forecast_days": 3,
                        "wind_speed_unit": "ms",
                        "timezone": "UTC",
                    },
                )
                df_h = parse_open_meteo_hourly(
                    data, resort, source=model, init_time_utc=init_ts
                )
                if not df_h.empty:
                    regional_frames.append(align_accumulation_to_6h(df_h, native_step_hours=1))
                    meta_epoch = _fetch_model_init_epoch(http, model, meta_cache=meta_cache)
                    feed_ages[model] = compute_feed_age_hours(
                        model,
                        df_h,
                        now_utc=now_ts,
                        meta_init_epoch=meta_epoch,
                        response_headers=headers,
                    )
                else:
                    feed_ages[model] = STALE_FEED_AGE_H
            except (httpx.HTTPError, RuntimeError):
                feed_ages[model] = STALE_FEED_AGE_H

        # 2. High-res 2.5km CONUS NBM (0-10d) for terrain-calibrated mountain QPF/snowfall & freezing level
        nbm_6h = pd.DataFrame()
        try:
            nbm_data, nbm_headers = _get_with_retry(
                OPEN_METEO_FORECAST_URL,
                {
                    "latitude": resort.lat,
                    "longitude": resort.lon,
                    "elevation": elev_m,
                    "hourly": hourly_vars,
                    "models": "ncep_nbm_conus",
                    "forecast_days": 10,
                    "wind_speed_unit": "ms",
                    "timezone": "UTC",
                },
            )
            nbm_h = parse_open_meteo_hourly(
                nbm_data, resort, source="ncep_nbm_conus", init_time_utc=init_ts
            )
            if not nbm_h.empty:
                nbm_6h = align_accumulation_to_6h(nbm_h, native_step_hours=1)
                meta_epoch = _fetch_model_init_epoch(
                    http, "ncep_nbm_conus", meta_cache=meta_cache
                )
                feed_ages["ncep_nbm_conus"] = compute_feed_age_hours(
                    "ncep_nbm_conus",
                    nbm_h,
                    now_utc=now_ts,
                    meta_init_epoch=meta_epoch,
                    response_headers=nbm_headers,
                )
            else:
                feed_ages["ncep_nbm_conus"] = STALE_FEED_AGE_H
        except (httpx.HTTPError, RuntimeError):
            feed_ages["ncep_nbm_conus"] = STALE_FEED_AGE_H

        # 3. Global 0-15d ensembles: GEFS + IFS-ENS (Open-Meteo Ensemble API)
        ens_vars = "precipitation,snowfall,temperature_2m,relative_humidity_2m,wind_gusts_10m"
        for model in ("gfs_seamless", "ecmwf_ifs025"):
            try:
                data, headers = _get_with_retry(
                    OPEN_METEO_ENSEMBLE_URL,
                    {
                        "latitude": resort.lat,
                        "longitude": resort.lon,
                        "elevation": elev_m,
                        "hourly": ens_vars,
                        "models": model,
                        "forecast_days": 15,
                        "wind_speed_unit": "ms",
                        "timezone": "UTC",
                    },
                )
                df_h = parse_open_meteo_hourly(
                    data, resort, source=model, init_time_utc=init_ts
                )
                if not df_h.empty:
                    offset = 100 * len(global_frames)
                    df_h["member_id"] = df_h["member_id"] + offset
                    global_frames.append(align_accumulation_to_6h(df_h, native_step_hours=1))
                    meta_epoch = _fetch_model_init_epoch(http, model, meta_cache=meta_cache)
                    feed_ages[model] = compute_feed_age_hours(
                        model,
                        df_h,
                        now_utc=now_ts,
                        meta_init_epoch=meta_epoch,
                        response_headers=headers,
                    )
                else:
                    feed_ages[model] = STALE_FEED_AGE_H
            except (httpx.HTTPError, RuntimeError):
                feed_ages[model] = STALE_FEED_AGE_H
    finally:
        if owns_client:
            http.close()

    reg_6h = pd.concat(regional_frames, ignore_index=True) if regional_frames else pd.DataFrame()
    glb_6h = pd.concat(global_frames, ignore_index=True) if global_frames else pd.DataFrame()

    # Anchor global 25-50km ensemble median toward 2.5km NBM terrain QPF/snowfall (75% weight)
    # while preserving GEFS+IFS relative ensemble spread, and carry NBM freezing level out to 10d.
    if not nbm_6h.empty and not glb_6h.empty:
        nbm_map = nbm_6h.set_index("lead_hours")
        nbm_w = 0.75
        for lh, idx in glb_6h.groupby("lead_hours").groups.items():
            if lh not in nbm_map.index:
                continue
            nbm_row = nbm_map.loc[lh]
            if isinstance(nbm_row, pd.DataFrame):
                nbm_row = nbm_row.iloc[0]
            for col in ("snowfall_mm", "qpf_mm"):
                nbm_val = float(nbm_row[col])
                vals = glb_6h.loc[idx, col].to_numpy(dtype=np.float64)
                med = float(np.median(vals))
                target_med = nbm_w * nbm_val + (1.0 - nbm_w) * med
                if med > 1.0 and (target_med / med) <= 5.0:
                    scaled = vals * (target_med / med)
                elif target_med > 0.0:
                    # Global ensemble median is ~0 while NBM has mountain precip:
                    # preserve member ranking with realistic ±35% spread around target_med.
                    ranks = np.linspace(0.65, 1.35, len(vals))
                    order = np.argsort(vals, kind="mergesort")
                    scaled = np.empty_like(vals)
                    scaled[order] = target_med * ranks
                else:
                    scaled = vals
                glb_6h.loc[idx, col] = np.maximum(scaled, 0.0)
            glb_6h.loc[idx, "snow_level_m"] = float(nbm_row["snow_level_m"])
            if float(nbm_row["slr"]) > 1.0:
                glb_6h.loc[idx, "slr"] = nbm_w * float(nbm_row["slr"]) + (1.0 - nbm_w) * glb_6h.loc[idx, "slr"]
    elif not nbm_6h.empty and glb_6h.empty:
        glb_6h = nbm_6h.copy()

    return reg_6h, glb_6h, feed_ages
