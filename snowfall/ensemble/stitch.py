"""Stitched regional and global snowfall ensemble trajectories."""

from __future__ import annotations

import math
import time
from collections import Counter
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
_ACCUM = ("snowfall_mm", "qpf_mm")
_FIELDS = ("t2m_c", "tw2m_c", "r2m", "wind_gust_mps", "slr", "snow_level_m", "freezing_level_m")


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
    except (httpx.HTTPError, ValueError, TypeError, AttributeError, KeyError):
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
    """Regional weight, tapering from one to zero over the handoff interval."""
    lh = np.asarray(lead_hours, dtype=np.float64)
    lo = center_h - width_h
    hi = center_h + width_h
    t = np.clip((lh - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * t))


def align_accumulation_to_6h(
    df: pd.DataFrame,
    *,
    native_step_hours: int,
    sum_cols: tuple[str, ...] = _ACCUM,
    mean_cols: tuple[str, ...] = _FIELDS,
) -> pd.DataFrame:
    """Sum only complete six-hour windows of distinct, on-cadence native steps."""
    if df.empty:
        return df.copy()
    if native_step_hours not in (1, 3, 6):
        raise ValueError(f"Unsupported native_step_hours={native_step_hours}; expected 1, 3, or 6")
    expected = 6 // native_step_hours
    leads = pd.to_numeric(df["lead_hours"], errors="coerce")
    work = df.loc[leads > 0].copy()
    work["init_time_utc"] = pd.to_datetime(work["init_time_utc"], utc=True)
    work["lead_hours"] = leads.loc[leads > 0]
    work["bucket"] = np.ceil(work["lead_hours"] / 6).astype(int) * 6
    work["on_grid"] = work["lead_hours"] % native_step_hours == 0
    for col in sum_cols:
        if col not in work:
            work[col] = np.nan
    keys = [c for c in ("resort_slug", "region", "source", "member_id", "init_time_utc", "bucket") if c in work]
    groups = work.groupby(keys, dropna=False)
    out = groups[list(sum_cols)].sum(min_count=expected)
    means = [c for c in mean_cols if c in work]
    if means:
        out[means] = groups[means].mean()
    out["observed_steps"] = groups["lead_hours"].nunique()
    out["expected_steps"] = expected
    complete = (
        (groups.size() == expected) & (out["observed_steps"] == expected)
        & groups["on_grid"].all() & np.isfinite(out[list(sum_cols)]).all(axis=1)
    )
    out["window_complete"] = complete
    out.loc[~complete, list(sum_cols)] = np.nan
    out = out.reset_index().rename(columns={"bucket": "lead_hours"})
    out["valid_end_utc"] = out["init_time_utc"] + pd.to_timedelta(out["lead_hours"], unit="h")
    out["valid_start_utc"] = out["valid_end_utc"] - pd.Timedelta(hours=6)
    out["window_hours"] = 6
    return out


def _prepare(df: pd.DataFrame, origin: str) -> pd.DataFrame:
    work = df.copy()
    work["origin"] = origin
    work["source"] = work.get("source", origin)
    work["member_id"] = work.get("member_id", 0)
    work["region"] = work.get("region", "unknown")
    work["init_time_utc"] = pd.to_datetime(work["init_time_utc"], utc=True)
    if "valid_time_utc" in work or "valid_end_utc" in work:
        valid = work.get("valid_time_utc", work.get("valid_end_utc"))
        work["valid_end_utc"] = pd.to_datetime(valid, utc=True)
    else:
        work["valid_end_utc"] = work["init_time_utc"] + pd.to_timedelta(work["lead_hours"], unit="h")
    if "snow_level_m" not in work:
        work["snow_level_m"] = work.get("freezing_level_m", np.nan)
    work["window_complete"] = work.get("window_complete", True) & np.isfinite(
        work.reindex(columns=_ACCUM)
    ).all(axis=1)
    return work


def _sample_paths(frame: pd.DataFrame, count: int) -> pd.MultiIndex:
    """Systematic sampling of identities, never of forecast values."""
    paths = pd.MultiIndex.from_frame(frame[["source", "member_id"]]).unique().sort_values()
    indices = ((np.arange(count) + 0.5) * len(paths) / count).astype(int)
    return paths.take(indices)


def _regional_anomalies(reg: np.ndarray, glb: np.ndarray) -> np.ndarray:
    """Transfer observed global anomalies to a deterministic regional center."""
    for j in range(reg.shape[1]):
        values = glb[:, j]
        valid = np.isfinite(values) & np.isfinite(reg[:, j])
        if not valid.any():
            continue
        center = values[valid].mean()
        if j < len(_ACCUM):
            if center > 0:
                reg[valid, j] *= values[valid] / center
        else:
            reg[valid, j] += values[valid] - center
    return reg


def stitch_ensembles(
    regional_df: pd.DataFrame,
    global_df: pd.DataFrame,
    *,
    n_target_members: int = 31,
    handoff_center_h: float = 48.0,
    handoff_width_h: float = 12.0,
    source_name: str = "stitched_0_15d",
    feed_ages_hours: Mapping[str, float] | None = None,
    fetch_time_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Blend fixed member paths within each resort/cycle; omit uncovered slots.

    Source weights describe the forecast center. The global ensemble also supplies
    anomalies for deterministic regional guidance, even at full regional weight.
    """
    frames = [_prepare(df, origin) for df, origin in ((regional_df, "regional"), (global_df, "global")) if not df.empty]
    if not frames:
        return pd.DataFrame()
    data = pd.concat(frames, ignore_index=True)
    fields = [*_ACCUM, *_FIELDS]
    fetch = pd.Timestamp.now(tz="UTC") if fetch_time_utc is None else pd.to_datetime(fetch_time_utc, utc=True)
    results = []
    for (init, slug), cycle in data.groupby(["init_time_utc", "resort_slug"]):
        paths = {
            origin: _sample_paths(group, n_target_members)
            for origin, group in cycle.groupby("origin")
        }
        regional = cycle[cycle.origin == "regional"]
        deterministic = not regional.empty and regional.groupby("source").member_id.nunique().max() == 1
        ages = (cycle.groupby("source").feed_age_hours.max().to_dict() if "feed_age_hours" in cycle else {})
        ages.update(feed_ages_hours or {})
        default_age = max(0.0, (fetch - init).total_seconds() / 3600)
        for valid, step in cycle.groupby("valid_end_utc"):
            lead = int((valid - init) / pd.Timedelta(hours=1))
            base = float(handoff_weight(lead, center_h=handoff_center_h, width_h=handoff_width_h))
            samples = {}
            for origin in ("regional", "global"):
                if origin not in paths:
                    samples[origin] = np.full((n_target_members, len(fields)), np.nan)
                    continue
                usable = step[(step.origin == origin) & step.window_complete]
                indexed = usable.set_index(["source", "member_id"])
                samples[origin] = indexed.reindex(index=paths[origin], columns=fields).to_numpy(dtype=float, copy=True)
            reg, glb = samples["regional"], samples["global"]
            r_ok, g_ok = np.isfinite(reg[:, 0]), np.isfinite(glb[:, 0])
            keep = r_ok | g_ok
            if not keep.any():
                continue
            weight = np.where(r_ok, np.where(g_ok, base, 1.0), 0.0)
            if deterministic and base > 0:
                _regional_anomalies(reg, glb)
            w = weight[:, None]
            blended = np.where(np.isnan(reg), glb, np.where(np.isnan(glb), reg, w * reg + (1 - w) * glb))
            out = pd.DataFrame(blended[keep], columns=fields)
            out["r2m"] = out.r2m.clip(0, 1)
            out["slr"] = out.slr.clip(1, 35)
            out["wind_gust_mps"] = out.wind_gust_mps.clip(lower=0)
            contributions: Counter[str] = Counter()
            for origin, share in (("regional", weight), ("global", 1 - weight)):
                if origin in paths:
                    for (source, _), amount in zip(paths[origin], share * keep):
                        if amount > 0:
                            contributions[source] += float(amount)
            weights = {src: amount / keep.sum() for src, amount in contributions.items()}
            age = sum(fraction * ages.get(src, default_age) for src, fraction in weights.items())
            out["source_weights"] = [weights] * len(out)
            out["regional_weight"] = weight[keep]
            out["global_weight"] = 1 - weight[keep]
            out["regional_window_complete"] = r_ok[keep]
            out["global_window_complete"] = g_ok[keep]
            out["global_fallback"] = (~r_ok[keep]) & (base > 0)
            out["global_anomalies"] = deterministic & r_ok[keep] & g_ok[keep] & (base > 0)
            out["member_id"] = np.flatnonzero(keep)
            results.append(out.assign(
                init_time_utc=init, valid_start_utc=valid - pd.Timedelta(hours=6),
                valid_end_utc=valid, window_hours=6, lead_hours=lead, resort_slug=slug,
                region=step.region.iloc[0], source=source_name, feed_age_hours=age,
            ))
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


def parse_open_meteo_hourly(
    payload: Mapping[str, Any],
    resort: PilotResort,
    *,
    source: str,
    init_time_utc: pd.Timestamp,
) -> pd.DataFrame:
    """Parse hourly Open-Meteo member vectors without borrowing control values."""
    hourly = payload.get("hourly") or {}
    times = pd.to_datetime(hourly.get("time", []), utc=True)
    if not len(times):
        return pd.DataFrame()
    init = pd.to_datetime(init_time_utc, utc=True)
    leads = (times - init) / pd.Timedelta(hours=1)
    keys = sorted(k for k in hourly if k == "precipitation" or k.startswith("precipitation_member"))
    frames = []
    for member, key in enumerate(keys):
        suffix = key.removeprefix("precipitation")

        def values(name: str) -> np.ndarray:
            raw = hourly.get(name + suffix)
            if raw is None or len(raw) != len(times):
                return np.full(len(times), np.nan)
            return np.asarray(raw, dtype=float)

        qpf = values("precipitation")
        snow = 10 * values("snowfall")  # Open-Meteo cm to canonical six-hour mm
        temp = values("temperature_2m")
        rh = np.clip(values("relative_humidity_2m") / 100, 0, 1)
        freezing = values("freezing_level_height")
        slr = np.where(qpf > 0.2, np.clip(snow / np.maximum(qpf, 0.2), 1, 30), 10.0)
        frames.append(pd.DataFrame({
            "init_time_utc": init, "valid_end_utc": times, "lead_hours": leads,
            "resort_slug": resort.slug, "region": resort.region, "source": source,
            "member_id": member, "qpf_mm": qpf, "snowfall_mm": snow, "t2m_c": temp,
            "tw2m_c": temp - (1 - rh) * 100 / 18, "r2m": rh,
            "wind_gust_mps": values("wind_gusts_10m"), "snow_level_m": freezing,
            "freezing_level_m": freezing, "slr": slr,
        }))
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    return out[(out.lead_hours > 0) & (out.lead_hours <= 360)]


def fetch_live_multimodel_point(
    resort: PilotResort,
    *,
    init_time_utc: pd.Timestamp | None = None,
    timeout: float = 30.0,
    client: httpx.Client | None = None,
    now_utc: pd.Timestamp | None = None,
    meta_cache: dict[str, float | None] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Fetch live regional and global snowfall feeds, with real feed ages."""
    now_ts = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.to_datetime(now_utc, utc=True)
    init = now_ts.floor("6h") if init_time_utc is None else pd.to_datetime(init_time_utc, utc=True)
    regional = ["ncep_hrrr_conus"]
    if resort.region == "green_mountains":
        regional.append("gem_hrdps_continental")
    http = client or httpx.Client(timeout=timeout)
    ages: dict[str, float] = {}

    def feed_age(model: str, hourly: pd.DataFrame, headers: Mapping[str, str]) -> float:
        meta_epoch = _fetch_model_init_epoch(http, model, meta_cache=meta_cache)
        lower = {k.lower() for k in headers}
        if meta_epoch is None and "last-modified" not in lower and "date" not in lower:
            return round(max(0.0, (now_ts - init).total_seconds() / 3600), 2)
        return compute_feed_age_hours(
            model, hourly, now_utc=now_ts, meta_init_epoch=meta_epoch, response_headers=headers
        )

    def fetch(models: list[str], url: str, days: int) -> pd.DataFrame:
        frames = []
        for model in models:
            params = {
                "latitude": resort.lat, "longitude": resort.lon, "elevation": round(resort.mid_ft * 0.3048, 1),
                "hourly": "precipitation,snowfall,temperature_2m,relative_humidity_2m,wind_gusts_10m,freezing_level_height",
                "models": model, "forecast_days": days, "wind_speed_unit": "ms", "timezone": "UTC",
            }
            for attempt in range(4):
                try:
                    response = http.get(url, params=params)
                    response.raise_for_status()
                    break
                except httpx.HTTPStatusError as exc:
                    # Some ensemble endpoints reject the optional freezing-level field.
                    if exc.response.status_code == 400 and attempt == 0:
                        params["hourly"] = params["hourly"].removesuffix(",freezing_level_height")
                        continue
                    if exc.response.status_code not in (429, 500, 502, 503, 504):
                        break
                except httpx.TransportError:
                    pass
                if attempt < 3:
                    time.sleep(1.5 * (attempt + 1))
            else:
                continue
            if not response.is_success:
                continue
            hourly = parse_open_meteo_hourly(response.json(), resort, source=model, init_time_utc=init)
            age = feed_age(model, hourly, response.headers)
            aligned = align_accumulation_to_6h(hourly, native_step_hours=1)
            if not aligned.empty and aligned.window_complete.any():
                ages[model] = age
                aligned["feed_age_hours"] = age
                if url == OPEN_METEO_ENSEMBLE_URL:
                    aligned["member_id"] += 100 * models.index(model)
                frames.append(aligned)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    try:
        reg = fetch(regional, OPEN_METEO_FORECAST_URL, 3)
        glb = fetch(["gfs_seamless", "ecmwf_ifs025"], OPEN_METEO_ENSEMBLE_URL, 15)
        nbm = fetch(["ncep_nbm_conus"], OPEN_METEO_FORECAST_URL, 10)
        ages.setdefault("ncep_nbm_conus", STALE_FEED_AGE_H if nbm.empty else ages.get("ncep_nbm_conus", STALE_FEED_AGE_H))
        return reg, glb, ages
    finally:
        if client is None:
            http.close()
