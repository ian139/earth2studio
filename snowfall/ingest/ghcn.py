"""NOAA GHCN-Daily by_station CSV.gz client for Mt. Mansfield and VT cooperative gauges."""

from __future__ import annotations

import gzip
from typing import Any, Iterable

import httpx
import numpy as np
import pandas as pd

from snowfall.catalog import PilotStation
from snowfall.store import OBSERVATION_COLUMNS, observation_intervals

GHCN_BY_STATION_URL = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_station"

_ELEMENTS = frozenset({"PRCP", "SNOW", "SNWD", "TMIN", "TMAX", "TOBS"})


def _strip_ghcn_prefix(station_id: str) -> str:
    return station_id[5:] if station_id.startswith("GHCN:") else station_id


def parse_ghcn_csv_lines(
    lines: Iterable[str],
    station: PilotStation,
    *,
    begin_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Parse GHCN-Daily by_station CSV rows into canonical observations DataFrame.

    Drops any element reading with a non-empty `Q_FLAG` (column index 5).
    Unit conversions per NOAA GHCN-Daily readme:
    - PRCP: tenths of mm -> mm
    - SNOW, SNWD: mm -> mm
    - TMIN, TMAX, TOBS: tenths of degC -> degC
    """
    begin_compact = begin_date.replace("-", "") if begin_date else None
    end_compact = end_date.replace("-", "") if end_date else None

    by_date: dict[str, dict[str, float]] = {}
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 6:
            continue
        date_str = parts[1]
        if begin_compact and date_str < begin_compact:
            continue
        if end_compact and date_str > end_compact:
            continue
        element = parts[2]
        if element not in _ELEMENTS:
            continue
        q_flag = parts[5].strip()
        if q_flag:
            continue
        try:
            raw_val = float(parts[3])
        except ValueError:
            continue
        if raw_val <= -9999.0:
            continue

        rec = by_date.setdefault(date_str, {})
        if element in ("PRCP", "SNOW", "SNWD") and len(parts) >= 8:
            clock = parts[7].strip()
            if len(clock) == 4 and clock.isdigit():
                hour, minute = int(clock[:2]), int(clock[2:])
                if (hour < 24 and minute < 60) or clock == "2400":
                    rec["minutes"] = hour * 60 + minute
        if element == "PRCP":
            if raw_val >= 0.0:
                rec["precip_mm"] = raw_val / 10.0
        elif element == "SNOW":
            if raw_val >= 0.0:
                rec["snowfall_mm"] = raw_val
        elif element == "SNWD":
            if raw_val >= 0.0:
                rec["snow_depth_mm"] = raw_val
        elif element == "TMIN":
            rec["temp_min_c"] = raw_val / 10.0
        elif element == "TMAX":
            rec["temp_max_c"] = raw_val / 10.0
        elif element == "TOBS":
            rec["temp_obs_c"] = raw_val / 10.0

    if not by_date:
        return pd.DataFrame(columns=list(OBSERVATION_COLUMNS))

    rows: list[dict[str, Any]] = []
    for date_str, vals in sorted(by_date.items()):
        iso = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
        t_min = vals.get("temp_min_c", np.nan)
        t_max = vals.get("temp_max_c", np.nan)
        t_avg = 0.5 * (t_min + t_max) if (not np.isnan(t_min) and not np.isnan(t_max)) else np.nan
        rows.append(
            {
                "station_id": station.station_id,
                "network": station.network,
                "region": station.region,
                "obs_time_utc": iso,
                "obs_end_utc": (
                    pd.Timestamp(iso, tz="UTC")
                    + pd.Timedelta(hours=5 if station.region == "green_mountains" else 7,
                                   minutes=vals["minutes"])
                    if "minutes" in vals else pd.NaT
                ),
                "swe_mm": np.nan,
                "snow_depth_mm": vals.get("snow_depth_mm", np.nan),
                "snowfall_mm": vals.get("snowfall_mm", np.nan),
                "precip_mm": vals.get("precip_mm", np.nan),
                "precip_accum_mm": np.nan,
                "temp_obs_c": vals.get("temp_obs_c", np.nan),
                "temp_avg_c": t_avg,
                "temp_min_c": t_min,
                "temp_max_c": t_max,
                "rh_pct": np.nan,
                "qc_passed": True,
                "source": "ghcn_daily",
            }
        )

    return observation_intervals(pd.DataFrame(rows))


def fetch_ghcn_daily(
    stations: Iterable[PilotStation],
    *,
    begin_date: str | None = None,
    end_date: str | None = None,
    timeout: float = 30.0,
    client: httpx.Client | None = None,
) -> pd.DataFrame:
    """Download and parse GHCN-Daily by_station `.csv.gz` files for pilot stations."""
    ghcn_stations = [s for s in stations if s.network == "GHCN"]
    if not ghcn_stations:
        return pd.DataFrame(columns=list(OBSERVATION_COLUMNS))

    owns_client = client is None
    http = client or httpx.Client(timeout=timeout, follow_redirects=True)
    frames: list[pd.DataFrame] = []
    try:
        for station in ghcn_stations:
            ghcn_id = _strip_ghcn_prefix(station.station_id)
            url = f"{GHCN_BY_STATION_URL}/{ghcn_id}.csv.gz"
            resp = http.get(url)
            resp.raise_for_status()
            text = gzip.decompress(resp.content).decode("latin1")
            parsed = parse_ghcn_csv_lines(
                text.splitlines(),
                station,
                begin_date=begin_date,
                end_date=end_date,
            )
            if not parsed.empty:
                frames.append(parsed)
    finally:
        if owns_client:
            http.close()

    if not frames:
        return pd.DataFrame(columns=list(OBSERVATION_COLUMNS))
    return pd.concat(frames, ignore_index=True)[list(OBSERVATION_COLUMNS)]
