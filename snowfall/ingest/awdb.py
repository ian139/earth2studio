"""USDA NRCS AWDB REST client for SNOTEL (*:UT:SNTL) and SCAN (*:VT:SCAN) stations."""

from __future__ import annotations

import logging
from typing import Any, Iterable, Literal, Mapping

import httpx
import numpy as np
import pandas as pd

from snowfall.catalog import PilotStation
from snowfall.store import OBSERVATION_COLUMNS, observation_intervals

logger = logging.getLogger(__name__)

AWDB_BASE_URL = "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1"
INCHES_TO_MM = 25.4

ELEMENT_TO_COLUMN: dict[str, str] = {
    "WTEQ": "swe_mm",
    "SNWD": "snow_depth_mm",
    "PRCP": "precip_mm",
    "PREC": "precip_accum_mm",
    "TOBS": "temp_obs_c",
    "TAVG": "temp_avg_c",
    "TMIN": "temp_min_c",
    "TMAX": "temp_max_c",
    "RHUM": "rh_pct",
}

DEFAULT_ELEMENTS_BY_NETWORK: dict[str, tuple[str, ...]] = {
    "SNOTEL": ("WTEQ", "SNWD", "PREC", "PRCP", "TOBS", "TAVG", "TMIN", "TMAX"),
    "SCAN": ("SNWD", "PREC", "PRCP", "TOBS", "TAVG", "TMIN", "TMAX", "RHUM"),
}

_LENGTH_ELEMENTS = frozenset({"WTEQ", "SNWD", "PRCP", "PREC"})
_TEMP_ELEMENTS = frozenset({"TOBS", "TAVG", "TMIN", "TMAX"})


def _convert_awdb_value(element_code: str, unit_code: str | None, value: float) -> float | None:
    if element_code in _LENGTH_ELEMENTS:
        if unit_code == "in":
            return value * INCHES_TO_MM
        if unit_code == "mm":
            return value
        logger.warning("Unexpected length unit %r for AWDB element %s", unit_code, element_code)
        return None
    if element_code in _TEMP_ELEMENTS:
        if unit_code == "degF":
            return (value - 32.0) * (5.0 / 9.0)
        if unit_code == "degC":
            return value
        logger.warning("Unexpected temp unit %r for AWDB element %s", unit_code, element_code)
        return None
    if element_code == "RHUM":
        if unit_code in ("pct", "%", None):
            return value
        logger.warning("Unexpected RH unit %r for AWDB element %s", unit_code, element_code)
        return None
    return None


def _passes_physical_qc(row: Mapping[str, Any]) -> bool:
    for col in ("swe_mm", "snow_depth_mm", "precip_mm", "precip_accum_mm"):
        val = row.get(col)
        if val is not None and not np.isnan(val) and val < 0.0:
            return False
    for col in ("temp_obs_c", "temp_avg_c", "temp_min_c", "temp_max_c"):
        val = row.get(col)
        if val is not None and not np.isnan(val) and not (-60.0 <= val <= 50.0):
            return False
    rh = row.get("rh_pct")
    if rh is not None and not np.isnan(rh) and not (0.0 <= rh <= 105.0):
        return False
    return True


def parse_awdb_response(
    payload: list[dict[str, Any]],
    stations_by_triplet: Mapping[str, PilotStation],
    freq: Literal["daily", "hourly"] = "daily",
) -> pd.DataFrame:
    """Parse USDA AWDB `/data` JSON payload into canonical observations DataFrame."""
    rows: list[dict[str, Any]] = []
    source_tag = f"awdb_{freq}"

    for station_block in payload:
        triplet = station_block.get("stationTriplet")
        if not triplet or triplet not in stations_by_triplet:
            continue
        station = stations_by_triplet[triplet]

        by_date: dict[str, dict[str, Any]] = {}
        for series in station_block.get("data") or []:
            elem = series.get("stationElement") or {}
            code = elem.get("elementCode")
            if code not in ELEMENT_TO_COLUMN:
                continue
            col = ELEMENT_TO_COLUMN[code]
            unit_code = elem.get("storedUnitCode")
            for pt in series.get("values") or []:
                date_str = pt.get("date")
                raw_val = pt.get("value")
                if not date_str or raw_val is None:
                    continue
                try:
                    num = float(raw_val)
                except (TypeError, ValueError):
                    continue
                if np.isnan(num):
                    continue
                converted = _convert_awdb_value(code, unit_code, num)
                if converted is None:
                    continue
                rec = by_date.setdefault(date_str, {})
                rec[col] = converted

        for date_str, values in by_date.items():
            rec = {
                "station_id": station.station_id,
                "network": station.network,
                "region": station.region,
                "obs_time_utc": date_str,
                "swe_mm": values.get("swe_mm", np.nan),
                "snow_depth_mm": values.get("snow_depth_mm", np.nan),
                "snowfall_mm": np.nan,
                "precip_mm": values.get("precip_mm", np.nan),
                "precip_accum_mm": values.get("precip_accum_mm", np.nan),
                "temp_obs_c": values.get("temp_obs_c", np.nan),
                "temp_avg_c": values.get("temp_avg_c", np.nan),
                "temp_min_c": values.get("temp_min_c", np.nan),
                "temp_max_c": values.get("temp_max_c", np.nan),
                "rh_pct": values.get("rh_pct", np.nan),
                "source": source_tag,
            }
            rec["qc_passed"] = _passes_physical_qc(rec)
            rows.append(rec)

    if not rows:
        return pd.DataFrame(columns=list(OBSERVATION_COLUMNS))

    df = pd.DataFrame(rows)
    # Pilot AWDB date labels use station standard time (no DST).
    labels = pd.to_datetime(df.obs_time_utc, format="mixed")
    if labels.dt.tz is None:
        offsets = df.region.map({"wasatch": 7, "green_mountains": 5})
        df["obs_end_utc"] = labels.dt.tz_localize("UTC") + pd.to_timedelta(offsets, unit="h")
    return observation_intervals(df, freq)


def fetch_awdb_observations(
    stations: Iterable[PilotStation],
    begin_date: str,
    end_date: str,
    *,
    freq: Literal["daily", "hourly"] = "daily",
    batch_size: int = 10,
    timeout: float = 30.0,
    client: httpx.Client | None = None,
) -> pd.DataFrame:
    """Fetch SNOTEL and/or SCAN observations from USDA AWDB REST API."""
    awdb_stations = [s for s in stations if s.network in ("SNOTEL", "SCAN")]
    if not awdb_stations:
        return pd.DataFrame(columns=list(OBSERVATION_COLUMNS))

    duration = "DAILY" if freq == "daily" else "HOURLY"
    stations_by_triplet = {s.station_id: s for s in awdb_stations}
    by_network: dict[str, list[PilotStation]] = {}
    for s in awdb_stations:
        by_network.setdefault(s.network, []).append(s)

    owns_client = client is None
    http = client or httpx.Client(timeout=timeout)
    frames: list[pd.DataFrame] = []
    try:
        for network, group in by_network.items():
            elements = ",".join(DEFAULT_ELEMENTS_BY_NETWORK[network])
            for i in range(0, len(group), batch_size):
                batch = group[i : i + batch_size]
                params = {
                    "stationTriplets": ",".join(s.station_id for s in batch),
                    "elements": elements,
                    "duration": duration,
                    "beginDate": begin_date,
                    "endDate": end_date,
                }
                resp = http.get(f"{AWDB_BASE_URL}/data", params=params)
                resp.raise_for_status()
                parsed = parse_awdb_response(resp.json(), stations_by_triplet, freq=freq)
                if not parsed.empty:
                    frames.append(parsed)
    finally:
        if owns_client:
            http.close()

    if not frames:
        return pd.DataFrame(columns=list(OBSERVATION_COLUMNS))
    return pd.concat(frames, ignore_index=True)[list(OBSERVATION_COLUMNS)]
