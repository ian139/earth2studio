"""Station forecast intervals with explicit issue and availability provenance."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from snowfall.ingest.soundings import PRESSURE_LEVELS_HPA

CYCLE = ("station_id", "source", "init_time_utc", "member_id")
HINDCAST_KEY_COLUMNS = (*CYCLE, "valid_start_utc", "valid_end_utc")
PROFILE_COLUMNS = ("t2m_k", "r2m", "sp_pa", "u10m", "v10m", *(
    f"{var}{level}" for var in "trzwuv" for level in PRESSURE_LEVELS_HPA
))
HINDCAST_COLUMNS = (
    *HINDCAST_KEY_COLUMNS, "region", "lead_hours", "available_time_utc", "accum_hours",
    "is_complete", "source_kind", "tp_mm", "sounding_time_utc", *PROFILE_COLUMNS,
)
HISTORICAL = {"open_meteo_hist_nwp", "arco_era5"}
HOUR = pd.Timedelta(hours=1)


def normalize_hindcasts(df: pd.DataFrame) -> pd.DataFrame:
    """Canonicalize intervals without inventing issue or publication timestamps."""
    extra = [c for c in df if c not in HINDCAST_COLUMNS and c[:1] in 'trzwuv' and c[1:].isdigit()]
    out = df.reindex(columns=[*HINDCAST_COLUMNS, *extra])
    for col in ("init_time_utc", "valid_start_utc", "valid_end_utc", "available_time_utc", "sounding_time_utc"):
        out[col] = pd.to_datetime(out[col], utc=True)
    out["member_id"] = out.member_id.fillna(-1).astype('int32')
    if out[["station_id", "source", "valid_start_utc", "valid_end_utc"]].isna().any().any():
        raise ValueError("Missing station, source or valid interval")
    hist = out.source.isin(HISTORICAL) | out.source_kind.eq("historical_nwp")
    out["source_kind"] = out.source_kind.astype('string').fillna('issued_forecast')
    out.loc[hist, 'source_kind'] = 'historical_nwp'
    out.loc[hist, ['init_time_utc', 'available_time_utc']] = pd.NaT
    if (~hist & (out.init_time_utc.isna() | out.source_kind.ne('issued_forecast'))).any():
        raise ValueError('Issued forecasts require a known initialization and source kind')
    out['accum_hours'] = (out.valid_end_utc - out.valid_start_utc) / HOUR
    out['lead_hours'] = (out.valid_end_utc - out.init_time_utc) / HOUR
    if (out.accum_hours <= 0).any():
        raise ValueError('Expected a positive accumulation interval')
    out['tp_mm'] = pd.to_numeric(out.tp_mm, errors='coerce')
    out['is_complete'] = (out.is_complete.eq(True) & np.isfinite(out.tp_mm) & out.tp_mm.ge(0)
                          & ~(out.init_time_utc > out.valid_start_utc)).fillna(False)
    return out


def build_historical_nwp_hindcasts(soundings: pd.DataFrame) -> pd.DataFrame:
    """Legacy daily sounding dates label the start, not the end, of the UTC day."""
    out = soundings.assign(source_kind='historical_nwp')
    if not out.empty and 'valid_start_utc' not in out:
        out['valid_start_utc'] = pd.to_datetime(out.obs_time_utc, utc=True)
        out['valid_end_utc'] = out.valid_start_utc + 24 * HOUR
    return normalize_hindcasts(out)


def aggregate_forecast_interval(
    df: pd.DataFrame, *, valid_start_utc: str | pd.Timestamp, valid_end_utc: str | pd.Timestamp,
    expected_step_hours: float = 1, precip_mode: Literal['cumulative', 'incremental'] = 'cumulative',
    require_complete: bool = False,
) -> pd.DataFrame:
    """Aggregate native endpoint samples separately by station, source, run and member.

    Cumulative totals start at zero at initialization. Every subsequent native
    endpoint is mandatory, including the left boundary for nonzero start leads.
    Unknown availability stays unknown and cannot enter a replay.
    """
    start, end = pd.to_datetime(valid_start_utc, utc=True), pd.to_datetime(valid_end_utc, utc=True)
    step = pd.Timedelta(hours=expected_step_hours)
    if step <= pd.Timedelta(0) or start >= end or (end - start) % step:
        raise ValueError('Expected a positive whole number of native steps')
    if precip_mode not in ('cumulative', 'incremental'):
        raise ValueError('Expected cumulative or incremental precipitation')
    if df.empty:
        return normalize_hindcasts(df)
    time = next((c for c in ('valid_end_utc', 'valid_time_utc', 'obs_time_utc') if c in df), None)
    if time is None:
        raise ValueError('Missing native forecast endpoint')
    work = df.assign(init_time_utc=pd.to_datetime(df.init_time_utc, utc=True),
                     member_id=df.member_id.fillna(-1) if 'member_id' in df else -1,
                     endpoint=pd.to_datetime(df[time], utc=True))
    if work.init_time_utc.isna().any() or work.source.isin(HISTORICAL).any() or (
        'source_kind' in work and work.source_kind.ne('issued_forecast').any()
    ):
        raise ValueError('Native aggregation requires issued forecast cycles')
    grid = pd.date_range(start, end, freq=step)
    rows = []
    for key, group in work.groupby(list(CYCLE), sort=False, dropna=False):
        init = key[2]
        native = group.set_index('endpoint')
        if not native.index.is_unique:
            raise ValueError('Duplicate native endpoint within a forecast cycle')
        cumulative = precip_mode == 'cumulative'
        include_start = cumulative and (start != init or start in native.index)
        samples = native.reindex(grid if include_start else grid[1:])
        values = pd.to_numeric(samples.tp_mm, errors='coerce').to_numpy(dtype=float)
        complete = init <= start and np.isfinite(values).all() and (values >= 0).all()
        if 'valid_start_utc' in samples:
            starts = pd.to_datetime(samples.valid_start_utc, utc=True)
            expected = init if cumulative else samples.index - step
            complete &= starts.eq(expected).all()
        if 'is_complete' in samples:
            complete &= samples.is_complete.eq(True).fillna(False).all()
        if cumulative:
            complete &= (np.diff(values) >= 0).all()
            total = values[-1] - (values[0] if include_start else 0)
        else:
            total = values.sum()
        if require_complete and not complete:
            continue
        available = pd.NaT
        if 'available_time_utc' in samples:
            available = pd.to_datetime(samples.available_time_utc, utc=True).max(skipna=False)
        row = samples.iloc[-1].to_dict()
        row.update(zip(CYCLE, key))
        row.update(valid_start_utc=start, valid_end_utc=end, tp_mm=total if complete else np.nan,
                   available_time_utc=available, is_complete=complete, source_kind='issued_forecast')
        rows.append(row)
    return normalize_hindcasts(pd.DataFrame(rows))


def filter_available_forecasts(df: pd.DataFrame, replay_cutoff_utc: str | pd.Timestamp) -> pd.DataFrame:
    """Only complete, issued forecasts demonstrably published by the cutoff."""
    out = normalize_hindcasts(df)
    return out.loc[out.is_complete & out.source_kind.eq('issued_forecast')
                   & out.available_time_utc.ge(out.init_time_utc)
                   & out.available_time_utc.le(pd.to_datetime(replay_cutoff_utc, utc=True))].reset_index(drop=True)
