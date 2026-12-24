"""Forecast archive integrity and observation provenance."""

from pathlib import Path

import httpx
import pandas as pd

from snowfall.catalog import load_pilot_catalog
from snowfall.ingest.awdb import parse_awdb_response
from snowfall.ingest.hindcasts import (
    aggregate_forecast_interval,
    build_historical_nwp_hindcasts,
    filter_available_forecasts,
)
from snowfall.ingest.soundings import fetch_open_meteo_soundings
from snowfall.store import SnowfallStore, derive_daily_snow_events

TIMES = pd.date_range('2025-01-01', periods=6, freq='h', tz='UTC')
WINDOW = dict(valid_start_utc=TIMES[1], valid_end_utc=TIMES[4])


def cycle(i: int) -> pd.DataFrame:
    return pd.DataFrame(dict(station_id='a', source='model', init_time_utc=TIMES[i],
                             valid_time_utc=TIMES[1:5], tp_mm=[0, 1, 2, 5+i],
                             available_time_utc=TIMES[i+1], u850=[1, 2, 3, 4]))


def test_cycle_roundtrip_and_replay(tmp_path: Path) -> None:
    store = SnowfallStore(tmp_path)
    assert store.read_hindcasts().empty
    runs = aggregate_forecast_interval(pd.concat([cycle(0), cycle(1)]), **WINDOW)
    store.write_hindcasts(runs)
    assert store.write_hindcasts(runs) == 2
    archived = store.read_hindcasts()
    assert archived.init_time_utc.tolist() == list(TIMES[:2])
    assert archived.tp_mm.tolist() == [5, 6]
    assert archived.u850.tolist() == [4, 4]
    assert store.read_hindcasts(replay_cutoff_utc=TIMES[1]).lead_hours.tolist() == [4]


def test_missing_native_hour_reset_and_late_baseline() -> None:
    a = cycle(0).drop(index=1)
    b = cycle(1).assign(tp_mm=[0, 4, 2, 6])
    runs = aggregate_forecast_interval(pd.concat([a, b]), **WINDOW)
    assert not runs.is_complete.any()
    assert runs.tp_mm.isna().all()
    assert aggregate_forecast_interval(a, **WINDOW, require_complete=True).empty
    late = cycle(0)
    late.loc[0, 'available_time_utc'] = TIMES[5]
    result = aggregate_forecast_interval(late, **WINDOW)
    assert filter_available_forecasts(result, TIMES[4]).empty


def test_historical_day_uses_hour_ending_midnight() -> None:
    hourly = dict(time=pd.date_range('2025-01-01', periods=25, freq='h').astype(str).tolist(),
                  precipitation=[99] + [1]*23 + [2], geopotential_height_700hPa=[3000]*25)
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={'hourly': hourly}))
    with httpx.Client(transport=transport) as client:
        frame = fetch_open_meteo_soundings([load_pilot_catalog().stations_by_id['766:UT:SNTL']],
                                           '2025-01-01', '2025-01-01', client=client)
    archive = build_historical_nwp_hindcasts(frame)
    row = archive.iloc[0]
    assert row.tp_mm == 25 and row.z700 == 3000
    assert row.sounding_time_utc == TIMES[0] + pd.Timedelta(hours=12)
    assert row.valid_start_utc == TIMES[0] and row.valid_end_utc == TIMES[0] + pd.Timedelta(days=1)
    assert row.source_kind == 'historical_nwp' and pd.isna(row.init_time_utc)
    assert filter_available_forecasts(archive, '2026-01-01').empty


def test_reset_rebases_next_difference_without_substituting_swe() -> None:
    series = []
    for code, values in [('PREC', [100, 0, 4]), ('WTEQ', [20, 25, 30]), ('SNWD', [50, 80, 120])]:
        series.append(dict(stationElement=dict(elementCode=code, storedUnitCode='mm'),
                           values=[dict(date=f'2025-01-0{i}', value=v) for i, v in enumerate(values, 1)]))
    parsed = parse_awdb_response([dict(stationTriplet='766:UT:SNTL', data=series)],
                                 load_pilot_catalog().stations_by_id)
    events = derive_daily_snow_events(parsed)
    assert pd.isna(events.iloc[1].qpf_mm)
    assert events.iloc[2].qpf_mm == 4
    assert events.iloc[2].depth_change_cm == 4
    assert events.iloc[2].measurement_type == 'net_depth_change'
    assert pd.isna(events.iloc[2].new_snow_cm)
