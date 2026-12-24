"""Frozen pilot ground truth and station catalog for snowfall backtesting."""

from __future__ import annotations

import io
import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

BACKTEST_DATA_DIR = Path(
    os.environ.get("SNOWFALL_BACKTEST_DIR")
    or Path(__file__).resolve().parents[1] / "data" / "backtest"
)
TRUTH_PARQUET = BACKTEST_DATA_DIR / "pilot_truth_daily.parquet"
STATIONS_PARQUET = BACKTEST_DATA_DIR / "pilot_stations.parquet"
AUDIT_JSON = BACKTEST_DATA_DIR / "truth_audit.json"

GHCN_BASE_URL = (
    "https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access"
)
MM_TO_INCHES = 1.0 / 25.4
SNOW_DAY_THRESHOLD_IN = 1.0
MAX_DAILY_SNOW_IN = 60.0
OBS_DATE_START = "2023-10-01"
OBS_DATE_END = "2026-05-31"


@dataclass(frozen=True)
class BacktestStation:
    """GHCN-Daily station with direct 24h measured new snow (SNOW)."""

    station_id: str
    name: str
    region: str
    elevation_ft: float


# Frozen pilot station catalog (direct 24h SNOW observations only).
PILOT_STATIONS: tuple[BacktestStation, ...] = (
    # Wasatch (9 stations, 5,940-8,740 ft)
    BacktestStation("USC00427846", "Silver Lake Brighton", "wasatch", 8740.0),
    BacktestStation("USC00420072", "Alta", "wasatch", 8710.0),
    BacktestStation("US1UTWS0008", "Heber City 10.1 ESE", "wasatch", 8305.0),
    BacktestStation("USC00426644", "Park City", "wasatch", 6900.0),
    BacktestStation("US1UTSM0012", "Park City 1.4 NNW", "wasatch", 6732.0),
    BacktestStation("USC00427942", "Snyderville", "wasatch", 6485.0),
    BacktestStation("USC00424467", "Kamas", "wasatch", 6481.0),
    BacktestStation("US1UTSM0011", "Oakley 0.9 SW", "wasatch", 6430.0),
    BacktestStation("USC00429165", "Wanship Dam", "wasatch", 5940.0),
    # Green Mountains (12 stations, 1,341-2,036 ft)
    BacktestStation("US1VTOL0012", "Greensboro 3.9 NNE", "green_mountains", 2036.0),
    BacktestStation("US1VTWS0023", "Cabot 2.3 E", "green_mountains", 2033.0),
    BacktestStation("US1VTWR0017", "Rochester 2.3 NE", "green_mountains", 2026.0),
    BacktestStation("US1VTWS0041", "Warren 2.8 E", "green_mountains", 1821.0),
    BacktestStation("US1VTBN0003", "Landgrove 1.1 NNE", "green_mountains", 1809.0),
    BacktestStation("US1VTWR0006", "Ludlow 3.4 S", "green_mountains", 1727.0),
    BacktestStation("US1VTWH0019", "East Dover 1.8 N", "green_mountains", 1705.0),
    BacktestStation("USC00436335", "Peru", "green_mountains", 1700.0),
    BacktestStation("US1VTWS0022", "Warren 3.3 SSE", "green_mountains", 1648.0),
    BacktestStation("US1VTRT0028", "Shrewsbury 0.8 W", "green_mountains", 1463.0),
    BacktestStation("USC00434748", "Lunenburg 2 NNW", "green_mountains", 1472.0),
    BacktestStation("USC00437612", "S Lincoln", "green_mountains", 1341.0),
)

# Stations explicitly audited and excluded from primary 24h snowfall truth.
EXCLUDED_STATIONS_AUDIT: tuple[dict[str, str], ...] = (
    {
        "station_id": "766:UT:SNTL, 366:UT:SNTL, 814:UT:SNTL, 820:UT:SNTL, 332:UT:SNTL",
        "network": "SNOTEL",
        "region": "wasatch",
        "reason": "Zero SNOW observations in observations_daily.parquet; only SNWD (net depth change affected by settling/melt) and WTEQ (SWE).",
    },
    {
        "station_id": "GHCN:USC00435416",
        "network": "GHCN",
        "region": "green_mountains",
        "reason": "Mt. Mansfield (3950 ft) has zero SNOW observations in 2020-2026; only SNWD (net depth change) and partial PRCP.",
    },
    {
        "station_id": "2041:VT:SCAN, 2042:VT:SCAN",
        "network": "SCAN",
        "region": "green_mountains",
        "reason": "Zero SNOW observations; only SNWD (and no SWE). Lye Brook has zero PRCP as well.",
    },
)


def _extract_qflag(attr_series: pd.Series) -> pd.Series:
    """Extract the GHCN quality flag (2nd comma-separated field of *_ATTRIBUTES)."""
    s = attr_series.fillna("").astype(str)
    parts = s.str.split(",", expand=False)
    return parts.map(lambda p: p[1].strip() if isinstance(p, list) and len(p) > 1 else "")


def fetch_station_ghcn(
    station: BacktestStation,
    *,
    date_start: str = OBS_DATE_START,
    date_end: str = OBS_DATE_END,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Download one GHCN-Daily station CSV and apply frozen QC."""
    url = f"{GHCN_BASE_URL}/{station.station_id}.csv"
    req = urllib.request.Request(url, headers={"User-Agent": "earth2studio-snowfall/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read()

    df = pd.read_csv(io.BytesIO(raw), low_memory=False)
    lat = float(df["LATITUDE"].iloc[0]) if "LATITUDE" in df and len(df) else float("nan")
    lon = float(df["LONGITUDE"].iloc[0]) if "LONGITUDE" in df and len(df) else float("nan")
    elev_m = float(df["ELEVATION"].iloc[0]) if "ELEVATION" in df and len(df) else float("nan")
    elev_ft = elev_m * 3.28084 if np.isfinite(elev_m) else station.elevation_ft

    meta = {
        "station_id": station.station_id,
        "name": station.name,
        "region": station.region,
        "lat": round(lat, 5),
        "lon": round(lon, 5),
        "elevation_m": round(elev_m, 2) if np.isfinite(elev_m) else float("nan"),
        "elevation_ft": round(elev_ft, 1),
        "network": "GHCN",
    }

    df["DATE"] = pd.to_datetime(df["DATE"], utc=False)
    mask_date = (df["DATE"] >= pd.Timestamp(date_start)) & (df["DATE"] <= pd.Timestamp(date_end))
    sub = df.loc[mask_date].copy()

    def _num(col: str) -> pd.Series:
        if col not in sub.columns:
            return pd.Series(np.nan, index=sub.index, dtype=float)
        return pd.to_numeric(sub[col], errors="coerce").astype(float)

    snow_mm = _num("SNOW")
    snow_in = snow_mm * MM_TO_INCHES
    snwd_mm = _num("SNWD")
    prcp_tenth_mm = _num("PRCP")
    # GHCN-Daily CSV from /access/ stores PRCP in tenths of mm, TMAX/TMIN/TOBS in tenths of C.
    prcp_mm = prcp_tenth_mm * 0.1
    tmax_c = _num("TMAX") * 0.1
    tmin_c = _num("TMIN") * 0.1
    tobs_c = _num("TOBS") * 0.1

    if "SNOW_ATTRIBUTES" in sub.columns:
        snow_qflag = _extract_qflag(sub["SNOW_ATTRIBUTES"])
    else:
        snow_qflag = pd.Series("", index=sub.index, dtype=str)

    valid_dates = sub["DATE"].dt.strftime("%Y-%m-%d")
    valid_end_utc = pd.to_datetime(valid_dates + " 12:00:00", utc=True)

    out = pd.DataFrame(
        {
            "station_id": station.station_id,
            "region": station.region,
            "elevation_ft": round(elev_ft, 1),
            "obs_date": valid_dates,
            "valid_end_utc": valid_end_utc,
            "water_year": (sub["DATE"].dt.year + (sub["DATE"].dt.month >= 10).astype(int)).astype(
                "int32"
            ),
            "obs_snow_mm": snow_mm,
            "obs_snow_in": snow_in,
            "obs_snwd_mm": snwd_mm,
            "obs_prcp_mm": prcp_mm,
            "obs_prcp_in": prcp_mm * MM_TO_INCHES,
            "obs_tmax_c": tmax_c,
            "obs_tmin_c": tmin_c,
            "obs_tobs_c": tobs_c,
            "snow_qflag": snow_qflag,
        }
    )

    qc_keep = (
        np.isfinite(out["obs_snow_in"])
        & (out["obs_snow_in"] >= 0.0)
        & (out["obs_snow_in"] <= MAX_DAILY_SNOW_IN)
        & (out["snow_qflag"] == "")
    )
    out["qc_passed"] = qc_keep
    out["is_snow_day"] = out["obs_snow_in"] >= SNOW_DAY_THRESHOLD_IN
    return meta, out


def build_frozen_truth(
    stations: Sequence[BacktestStation] = PILOT_STATIONS,
    *,
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Fetch, QC, and freeze pilot GHCN-Daily 24h snowfall observations."""
    BACKTEST_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if (
        not force
        and TRUTH_PARQUET.exists()
        and STATIONS_PARQUET.exists()
        and AUDIT_JSON.exists()
    ):
        return (
            pd.read_parquet(STATIONS_PARQUET),
            pd.read_parquet(TRUTH_PARQUET),
            json.loads(AUDIT_JSON.read_text(encoding="utf-8")),
        )

    metas: list[dict[str, object]] = []
    frames: list[pd.DataFrame] = []
    per_station_audit: list[dict[str, object]] = []

    for st in stations:
        meta, df = fetch_station_ghcn(st)
        metas.append(meta)
        kept = df.loc[df["qc_passed"]].copy()
        frames.append(kept)
        per_station_audit.append(
            {
                "station_id": st.station_id,
                "name": st.name,
                "region": st.region,
                "elevation_ft": meta["elevation_ft"],
                "raw_rows": int(len(df)),
                "nonnull_snow": int(df["obs_snow_in"].notna().sum()),
                "qc_flagged_or_oob": int(
                    (df["obs_snow_in"].notna() & ~df["qc_passed"]).sum()
                ),
                "kept_rows": int(len(kept)),
                "snow_days": int(kept["is_snow_day"].sum()),
                "max_snow_in": round(float(kept["obs_snow_in"].max()), 2)
                if len(kept)
                else None,
            }
        )

    stations_df = pd.DataFrame(metas)
    truth_df = pd.concat(frames, ignore_index=True)
    truth_df = truth_df.sort_values(["region", "station_id", "valid_end_utc"]).reset_index(
        drop=True
    )

    audit = {
        "truth_definition": (
            "Direct 24h measured new snow (GHCN-Daily SNOW element, mm converted to inches "
            "via / 25.4). QC keeps finite values in [0, 60] inches with blank SNOW quality flag. "
            "Valid interval end is DATE 12:00:00Z. Snow day is obs_snow_in >= 1.0."
        ),
        "date_start": OBS_DATE_START,
        "date_end": OBS_DATE_END,
        "snow_day_threshold_in": SNOW_DAY_THRESHOLD_IN,
        "total_stations": len(stations_df),
        "total_kept_rows": int(len(truth_df)),
        "total_snow_days": int(truth_df["is_snow_day"].sum()),
        "stations": per_station_audit,
        "excluded_sources": list(EXCLUDED_STATIONS_AUDIT),
    }

    stations_df.to_parquet(STATIONS_PARQUET, index=False)
    truth_df.to_parquet(TRUTH_PARQUET, index=False)
    AUDIT_JSON.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return stations_df, truth_df, audit


def load_truth() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load frozen pilot stations and truth parquet files."""
    return pd.read_parquet(STATIONS_PARQUET), pd.read_parquet(TRUTH_PARQUET)
