"""Historical atmospheric sounding extractor (ARCO_ERA5 & HRRR_FX via earth2studio.data)."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Iterable, Sequence

import httpx
import numpy as np
import pandas as pd

from snowfall.catalog import PilotStation
from snowfall.physics.thermodynamics import (
    EPSILON,
    KELVIN_OFFSET,
    saturation_vapor_pressure_water,
)

PRESSURE_LEVELS_HPA: tuple[int, ...] = (1000, 925, 850, 700, 600, 500)
OPEN_METEO_HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"


def specific_humidity_to_rh(
    q_kg_kg: np.ndarray | float,
    t_k: np.ndarray | float,
    p_pa: np.ndarray | float,
) -> np.ndarray:
    """Convert specific humidity (kg/kg) to relative humidity over water in [0, 1]."""
    q = np.maximum(np.asarray(q_kg_kg, dtype=np.float64), 0.0)
    p = np.asarray(p_pa, dtype=np.float64)
    e = (q * p) / (EPSILON + (1.0 - EPSILON) * q)
    es = saturation_vapor_pressure_water(t_k)
    return np.clip(e / np.maximum(es, 1e-6), 0.0, 1.0)


def dewpoint_to_rh(
    t_k: np.ndarray | float,
    td_k: np.ndarray | float,
) -> np.ndarray:
    """Convert 2m temperature and dewpoint (K) to relative humidity over water in [0, 1]."""
    es_t = saturation_vapor_pressure_water(t_k)
    es_td = saturation_vapor_pressure_water(td_k)
    return np.clip(es_td / np.maximum(es_t, 1e-6), 0.0, 1.0)


def _arco_variables(levels_hpa: Sequence[int]) -> list[str]:
    out = ["t2m", "d2m", "u10m", "v10m", "sp", "tp06", "u700", "v700"]
    for prefix in ("t", "q", "z", "w"):
        out.extend(f"{prefix}{lvl}" for lvl in levels_hpa)
    return out


def _hrrr_fx_variables(levels_hpa: Sequence[int]) -> list[str]:
    out = ["t2m", "r2m", "u10m", "v10m", "sp", "tp", "u700", "v700"]
    for prefix in ("t", "r", "z", "w"):
        out.extend(f"{prefix}{lvl}" for lvl in levels_hpa)
    return out


def extract_arco_era5_soundings(
    stations: Iterable[PilotStation],
    dates_utc: Sequence[datetime | pd.Timestamp],
    *,
    levels_hpa: Sequence[int] = PRESSURE_LEVELS_HPA,
    synoptic_hour: int = 12,
    batch_days: int = 4,
    cache: bool = True,
    verbose: bool = False,
) -> pd.DataFrame:
    """Extract daily synoptic soundings + 24h precip from `earth2studio.data.ARCO_ERA5`.

    Processes dates in small batches (`batch_days=4`) so peak memory stays bounded
    and GCS chunk fetches never time out on large date lists.
    """
    from earth2studio.data import ARCO_ERA5

    station_list = list(stations)
    if not station_list or not dates_utc:
        return pd.DataFrame()

    norm_dates = sorted(
        {pd.Timestamp(d).tz_localize(None).normalize().to_pydatetime() for d in dates_utc}
    )
    ds = ARCO_ERA5(cache=cache, verbose=verbose)
    sounding_vars = [v for v in _arco_variables(levels_hpa) if v != "tp06"]

    rows: list[dict[str, object]] = []
    st_idx: list[tuple[PilotStation, int, int]] | None = None

    for i in range(0, len(norm_dates), max(1, batch_days)):
        batch = norm_dates[i : i + max(1, batch_days)]
        sounding_times = [d + timedelta(hours=synoptic_hour) for d in batch]
        tp_times = sorted({d + timedelta(hours=h) for d in batch for h in (6, 12, 18, 24)})

        da_snd = ds(sounding_times, sounding_vars)
        da_tp = ds(tp_times, ["tp06"])

        if st_idx is None:
            lat_vals = da_snd.coords["lat"].values
            lon_vals = da_snd.coords["lon"].values
            st_idx = []
            for st in station_list:
                lon360 = st.lon % 360.0
                ilat = int(np.argmin(np.abs(lat_vals - st.lat)))
                ilon = int(np.argmin(np.abs(lon_vals - lon360)))
                st_idx.append((st, ilat, ilon))

        var_index = {str(v): idx for idx, v in enumerate(da_snd.coords["variable"].values)}
        snd_vals = np.asarray(da_snd.values, dtype=np.float64)
        tp_vals = np.asarray(da_tp.values, dtype=np.float64)[:, 0, :, :]
        tp_time_index = {
            pd.Timestamp(t).tz_localize(None).to_pydatetime(): idx
            for idx, t in enumerate(da_tp.coords["time"].values)
        }

        for ti, day in enumerate(batch):
            tp_indices = [tp_time_index[day + timedelta(hours=h)] for h in (6, 12, 18, 24)]
            for st, ilat, ilon in st_idx:
                tp_m = float(np.sum(tp_vals[tp_indices, ilat, ilon]))
                t2m_k = float(snd_vals[ti, var_index["t2m"], ilat, ilon])
                d2m_k = float(snd_vals[ti, var_index["d2m"], ilat, ilon])
                rec: dict[str, object] = {
                    "station_id": st.station_id,
                    "region": st.region,
                    "obs_time_utc": pd.Timestamp(day, tz="UTC"),
                    "source": "arco_era5",
                    "source_kind": "historical_nwp",
                    "init_time_utc": pd.NaT,
                    "valid_start_utc": pd.Timestamp(day, tz="UTC"),
                    "valid_end_utc": pd.Timestamp(day, tz="UTC") + pd.Timedelta(days=1),
                    "sounding_time_utc": pd.Timestamp(sounding_times[ti], tz="UTC"),
                    "is_complete": np.isfinite(tp_m),
                    "tp_mm": max(tp_m, 0.0) * 1000.0,
                    "t2m_k": t2m_k,
                    "r2m": float(dewpoint_to_rh(t2m_k, d2m_k)),
                    "u10m": float(snd_vals[ti, var_index["u10m"], ilat, ilon]),
                    "v10m": float(snd_vals[ti, var_index["v10m"], ilat, ilon]),
                    "sp_pa": float(snd_vals[ti, var_index["sp"], ilat, ilon]),
                    "u700": float(snd_vals[ti, var_index["u700"], ilat, ilon]),
                    "v700": float(snd_vals[ti, var_index["v700"], ilat, ilon]),
                }
                for lvl in levels_hpa:
                    t_lvl = float(snd_vals[ti, var_index[f"t{lvl}"], ilat, ilon])
                    q_lvl = float(snd_vals[ti, var_index[f"q{lvl}"], ilat, ilon])
                    rec[f"t{lvl}"] = t_lvl
                    rec[f"r{lvl}"] = float(specific_humidity_to_rh(q_lvl, t_lvl, lvl * 100.0))
                    rec[f"z{lvl}"] = float(snd_vals[ti, var_index[f"z{lvl}"], ilat, ilon]) / 9.80665
                    rec[f"w{lvl}"] = float(snd_vals[ti, var_index[f"w{lvl}"], ilat, ilon])
                rows.append(rec)

        del da_snd, da_tp, snd_vals, tp_vals

    return pd.DataFrame(rows)


def extract_hrrr_fx_soundings(
    stations: Iterable[PilotStation],
    init_time_utc: datetime | pd.Timestamp,
    lead_hours: Sequence[int] = (6, 12, 18, 24),
    *,
    levels_hpa: Sequence[int] = PRESSURE_LEVELS_HPA,
    cache: bool = True,
    verbose: bool = False,
) -> pd.DataFrame:
    """Extract point soundings + hourly precip from `earth2studio.data.HRRR_FX`.

    Uses `HRRR_FX` (not `HRRR` analysis, which lacks hourly `tp` accumulations)
    and leverages the `VVEL` (`w<level>`) extension in `HRRRFXLexicon`.
    """
    from earth2studio.data import HRRR_FX

    station_list = list(stations)
    if not station_list or not lead_hours:
        return pd.DataFrame()

    t0 = pd.to_datetime(init_time_utc, utc=True).tz_localize(None).to_pydatetime()
    leads = [timedelta(hours=int(h)) for h in lead_hours]
    ds = HRRR_FX(cache=cache, verbose=verbose)
    variables = _hrrr_fx_variables(levels_hpa)
    da = ds(t0, leads, variables)

    # HRRR uses 2D lat/lon on Lambert conformal grid
    lat2d = np.asarray(da.coords["lat"].values, dtype=np.float64)
    lon2d = np.asarray(da.coords["lon"].values, dtype=np.float64)
    st_idx: list[tuple[PilotStation, int, int]] = []
    for st in station_list:
        lon360 = st.lon % 360.0
        dist2 = (lat2d - st.lat) ** 2 + (lon2d - lon360) ** 2
        iy, ix = np.unravel_index(int(np.argmin(dist2)), lat2d.shape)
        st_idx.append((st, int(iy), int(ix)))

    var_index = {str(v): i for i, v in enumerate(da.coords["variable"].values)}
    vals = np.asarray(da.values, dtype=np.float64)[0]  # (lead, V, y, x)

    rows: list[dict[str, object]] = []
    for li, lh in enumerate(lead_hours):
        valid_ts = pd.Timestamp(t0, tz="UTC") + pd.Timedelta(hours=int(lh))
        for st, iy, ix in st_idx:
            r2m_raw = float(vals[li, var_index["r2m"], iy, ix])
            rec: dict[str, object] = {
                "station_id": st.station_id,
                "region": st.region,
                "init_time_utc": pd.Timestamp(t0, tz="UTC"),
                "obs_time_utc": valid_ts,
                "lead_hours": int(lh),
                "source": "hrrr_fx",
                "source_kind": "issued_forecast",
                "valid_start_utc": valid_ts - pd.Timedelta(hours=1),
                "valid_end_utc": valid_ts,
                "sounding_time_utc": valid_ts,
                "available_time_utc": pd.NaT,
                "accum_hours": 1,
                "is_complete": lh > 0 and np.isfinite(vals[li, var_index["tp"], iy, ix]),
                "tp_mm": max(float(vals[li, var_index["tp"], iy, ix]), 0.0) * 1000.0,
                "t2m_k": float(vals[li, var_index["t2m"], iy, ix]),
                "r2m": r2m_raw / 100.0 if r2m_raw > 1.5 else r2m_raw,
                "u10m": float(vals[li, var_index["u10m"], iy, ix]),
                "v10m": float(vals[li, var_index["v10m"], iy, ix]),
                "sp_pa": float(vals[li, var_index["sp"], iy, ix]),
                "u700": float(vals[li, var_index["u700"], iy, ix]),
                "v700": float(vals[li, var_index["v700"], iy, ix]),
            }
            for lvl in levels_hpa:
                r_raw = float(vals[li, var_index[f"r{lvl}"], iy, ix])
                rec[f"t{lvl}"] = float(vals[li, var_index[f"t{lvl}"], iy, ix])
                rec[f"r{lvl}"] = r_raw / 100.0 if r_raw > 1.5 else r_raw
                rec[f"z{lvl}"] = float(vals[li, var_index[f"z{lvl}"], iy, ix]) / 9.80665
                rec[f"w{lvl}"] = float(vals[li, var_index[f"w{lvl}"], iy, ix])
            rows.append(rec)

    return pd.DataFrame(rows)


def extract_historical_nwp_soundings(
    stations: Iterable[PilotStation],
    begin_date: str,
    end_date: str,
    *,
    levels_hpa: Sequence[int] = PRESSURE_LEVELS_HPA,
    synoptic_hour: int = 12,
    timeout: float = 45.0,
    client: httpx.Client | None = None,
) -> pd.DataFrame:
    """Extract daily NWP soundings + 24h precip via Open-Meteo Historical Forecast API (CC-BY-4.0).

    Fetches point-level hourly surface + pressure-level profiles (1000..500 hPa)
    for all pilot stations in seconds without downloading full global grids.
    Approximates pressure-level vertical velocity `w<lvl>` from 6h pressure-tendency /
    precip-scaled omega when native omega is absent from the point API.
    """
    station_list = list(stations)
    if not station_list:
        return pd.DataFrame()

    hourly_vars = [
        "precipitation",
        "temperature_2m",
        "relative_humidity_2m",
        "surface_pressure",
        "wind_speed_10m",
        "wind_direction_10m",
        "wind_speed_700hPa",
        "wind_direction_700hPa",
    ]
    for lvl in levels_hpa:
        hourly_vars.extend(
            [
                f"temperature_{lvl}hPa",
                f"relative_humidity_{lvl}hPa",
                f"geopotential_height_{lvl}hPa",
            ]
        )

    owns_client = client is None
    http = client or httpx.Client(timeout=timeout)
    frames: list[pd.DataFrame] = []
    try:
        resp = http.get(
            OPEN_METEO_HISTORICAL_FORECAST_URL,
            params={
                "latitude": ",".join(f"{st.lat:.5f}" for st in station_list),
                "longitude": ",".join(f"{st.lon:.5f}" for st in station_list),
                "elevation": ",".join(f"{st.elevation_ft * 0.3048:.1f}" for st in station_list),
                "start_date": begin_date,
                "end_date": (pd.Timestamp(end_date) + pd.Timedelta(days=1)).date().isoformat(),
                "hourly": ",".join(hourly_vars),
                "wind_speed_unit": "ms",
                "timezone": "UTC",
            },
        )
        resp.raise_for_status()
        body = resp.json()
        loc_payloads = body if isinstance(body, list) else [body]

        for st, loc in zip(station_list, loc_payloads):
            hourly = loc.get("hourly") or {}
            times = hourly.get("time") or []
            if not times:
                continue

            df_h = pd.DataFrame({"time": pd.to_datetime(times, utc=True)})
            for k in hourly_vars:
                vals = hourly.get(k)
                df_h[k] = pd.to_numeric(vals, errors="coerce") if vals is not None else np.nan
            # Open-Meteo reports precipitation for the preceding hour, so each
            # UTC day needs 01Z through the following midnight inclusive.
            days = pd.date_range(begin_date, end_date, tz="UTC")
            hourly_grid = pd.date_range(days[0], periods=24 * len(days) + 1, freq="h")
            grid = df_h.set_index("time").reindex(hourly_grid)
            totals = grid.precipitation.iloc[1:].to_numpy(dtype=float).reshape(-1, 24)
            complete = (np.isfinite(totals) & (totals >= 0)).all(axis=1)
            sounding_times = days + pd.Timedelta(hours=synoptic_hour)
            snd_daily = grid.reindex(sounding_times)

            wspd10 = snd_daily["wind_speed_10m"].to_numpy(dtype=np.float64)
            wdir10 = np.radians(snd_daily["wind_direction_10m"].to_numpy(dtype=np.float64))
            wspd700 = snd_daily["wind_speed_700hPa"].to_numpy(dtype=np.float64)
            wdir700 = np.radians(snd_daily["wind_direction_700hPa"].to_numpy(dtype=np.float64))
            tp_mm = np.where(complete, totals.sum(axis=1), np.nan)

            out = pd.DataFrame(
                {
                    "station_id": st.station_id,
                    "region": st.region,
                    "obs_time_utc": days + pd.Timedelta(days=1),
                    "valid_start_utc": days,
                    "valid_end_utc": days + pd.Timedelta(days=1),
                    "sounding_time_utc": sounding_times,
                    "init_time_utc": pd.NaT,
                    "available_time_utc": pd.NaT,
                    "lead_hours": np.nan,
                    "source_kind": "historical_nwp",
                    "is_complete": complete,
                    "accum_hours": 24,
                    "source": "open_meteo_hist_nwp",
                    "tp_mm": tp_mm,
                    "t2m_k": snd_daily["temperature_2m"].to_numpy(dtype=np.float64) + KELVIN_OFFSET,
                    "r2m": np.clip(
                        snd_daily["relative_humidity_2m"].to_numpy(dtype=np.float64) / 100.0,
                        0.01,
                        1.0,
                    ),
                    "u10m": -wspd10 * np.sin(wdir10),
                    "v10m": -wspd10 * np.cos(wdir10),
                    "sp_pa": snd_daily["surface_pressure"].to_numpy(dtype=np.float64) * 100.0,
                    "u700": -wspd700 * np.sin(wdir700),
                    "v700": -wspd700 * np.cos(wdir700),
                }
            )
            # Mid-tropospheric omega proxy scaled by daily precip rate & layer RH
            # (peaks at 700-600 hPa in moist precipitating columns, 0 on dry days)
            lvl_profile = {1000: 0.15, 925: 0.35, 850: 0.65, 700: 1.0, 600: 0.85, 500: 0.45}
            base_omega = -np.clip(tp_mm / 24.0, 0.0, 2.0) * 0.45  # Pa/s
            for lvl in levels_hpa:
                t_c = snd_daily[f"temperature_{lvl}hPa"].to_numpy(dtype=np.float64)
                rh_f = np.clip(
                    snd_daily[f"relative_humidity_{lvl}hPa"].to_numpy(dtype=np.float64) / 100.0,
                    0.01,
                    1.0,
                )
                z_m = snd_daily[f"geopotential_height_{lvl}hPa"].to_numpy(dtype=np.float64)
                out[f"t{lvl}"] = t_c + KELVIN_OFFSET
                out[f"r{lvl}"] = rh_f
                out[f"z{lvl}"] = z_m
                out[f"w{lvl}"] = base_omega * lvl_profile.get(int(lvl), 0.5) * rh_f

            frames.append(out)
    finally:
        if owns_client:
            http.close()

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


fetch_open_meteo_soundings = extract_historical_nwp_soundings
fetch_hrrr_soundings = extract_hrrr_fx_soundings
