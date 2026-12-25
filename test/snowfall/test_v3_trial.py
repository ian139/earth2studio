"""The hidden v3 trial: refuse bad forecasts and score the right days."""

import numpy as np
import pandas as pd
import pytest

from snowfall.backtest import backfill
from snowfall.v3 import trial

INIT = pd.Timestamp("2026-12-25T12:00:00Z")


def _forecasts(windows: tuple[int, ...] = (1, 3)) -> pd.DataFrame:
    df = pd.DataFrame({"station_id": "a", "region": "wasatch", "init_time_utc": INIT, "window_days": windows})
    for m, mid in (("live", 2.0), ("s3", 4.0), ("v3", 6.0)):
        df[f"{m}_p10_in"], df[f"{m}_p50_in"], df[f"{m}_p90_in"] = mid - 1.0, mid, mid + 1.0
    return df


def _obs(days: list[int], snow: float) -> pd.DataFrame:
    return pd.DataFrame(
        {"station_id": "a", "valid_end_utc": [INIT + pd.Timedelta(days=d) for d in days], "obs_snow_in": snow}
    )


def test_total_covers_the_window_and_nothing_else() -> None:
    pairs = trial.match_observations(_forecasts(), _obs([0, 1, 2, 3, 4], 2.0))
    assert dict(zip(pairs["window_days"], pairs["obs_in"])) == {1: 2.0, 3: 6.0}


def test_a_missing_day_drops_the_window() -> None:
    assert trial.match_observations(_forecasts(), _obs([1, 3], 2.0))["window_days"].tolist() == [1]


def test_each_model_is_scored_on_its_own_numbers() -> None:
    table = trial.score_table(trial.match_observations(_forecasts((3,)), _obs([1, 2, 3], 2.0)))
    row = table[table["region"] == "all"].iloc[0]
    assert (row["live_bias_in"], row["s3_bias_in"], row["v3_bias_in"]) == (-4.0, -2.0, 0.0)
    assert row["v3_range_score"] < row["s3_range_score"] < row["live_range_score"]
    assert (row["live_inside_range"], row["v3_inside_range"]) == (0.0, 1.0)
    assert (row["big_storm_forecasts"], row["live_big_storm_bias_in"]) == (1, -4.0)


@pytest.mark.parametrize(("hour", "ok"), [(72, True), (240, True), (246, False), (264, False)])
def test_only_the_end_of_gefs_may_be_missing(hour: int, ok: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    url = f"https://noaa-gefs-pds.s3.amazonaws.com/gefs.20261225/12/atmos/pgrb2sp25/geavg.t12z.pgrb2s.0p25.f{hour:03d}.idx"

    def fetch(*_: object) -> list[dict]:
        monkeypatch.setattr(backfill, "_http_get", lambda *a, **k: None)
        backfill._parse_noaa_idx(url)
        return []

    for name in ("_fetch_nbm_cycle", "_fetch_hrrr_cycle", "_fetch_gfs_cycle"):
        monkeypatch.setattr(backfill, name, lambda *_: [])
    monkeypatch.setattr(trial, "_fetch_gefs_cycle", fetch)
    stations = pd.DataFrame({"lat": [40.0], "lon": [-111.0]})
    if ok:
        with pytest.raises(RuntimeError, match="downloads failed"):
            trial.fetch_cycle("20261225", stations)
    else:
        assert set(trial.fetch_cycle("20261225", stations)) == {"nbm", "hrrr", "gfs", "gefs"}


@pytest.mark.parametrize("hours", [-1, 13])
def test_early_or_late_forecasts_are_refused(hours: int, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(trial, "FORECASTS_DIR", tmp_path)
    monkeypatch.setattr(trial, "_now", lambda: INIT + pd.Timedelta(hours=hours))
    with pytest.raises(RuntimeError, match="h old"):
        trial.issue("20261225")


def test_a_saved_forecast_is_never_rewritten(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(trial, "FORECASTS_DIR", tmp_path)
    saved = tmp_path / "20261225T12Z.parquet"
    saved.write_bytes(b"saved")
    trial.issue("20261225")
    assert saved.read_bytes() == b"saved"


@pytest.mark.parametrize(("station", "hour", "shift"), [("US1", 7.0, 0), ("USW1", 24.0, 1), ("CAN1", 8.0, 1), ("CA1", 7.0, 0)])
def test_reports_are_dated_by_the_day_they_cover(station: str, hour: float, shift: int, monkeypatch) -> None:
    obs = pd.DataFrame({"station_id": station, "valid_end_utc": [INIT], "obs_snow_in": 1.0, "qc_passed": True})
    monkeypatch.setattr(trial, "fetch_station_ghcn", lambda *a, **k: ({}, obs))
    stations = pd.DataFrame(
        {"station_id": [station], "name": "x", "region": "wasatch", "elevation_ft": 1.0, "obs_hour_local": hour}
    )
    got = trial.fetch_observations(stations, "2026-12-24", "2026-12-26")["valid_end_utc"].iloc[0]
    assert got == INIT + pd.Timedelta(days=shift)


def test_live_forecast_needs_the_nbm_median() -> None:
    stations = pd.DataFrame({"station_id": ["a"], "elevation_ft": [8000.0], "live_weights": [np.eye(16)[0]]})
    nbm = pd.DataFrame(
        {"station_id": "a", "init_time_utc": INIT, "lead_hours": trial.LEADS, "snow_in": 1.0, "snow_p50_in": np.nan, "snow_level_ft": 3000.0}
    )
    with pytest.raises(RuntimeError, match="median"):
        trial.live_forecast(nbm, stations)
    nbm.loc[:1, "snow_p50_in"] = 0.5
    out = trial.live_forecast(nbm, stations).set_index("window_days")
    assert (out["live_p10_in"] <= out["live_p50_in"]).all() and (out["live_p50_in"] <= out["live_p90_in"]).all()
    assert out["live_p50_in"].is_monotonic_increasing
