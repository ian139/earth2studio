"""Hidden daily trial of the frozen v3 model against the live sites' forecast.

``issue`` saves one 12 UTC forecast before the snow falls, and ``score`` compares
saved forecasts with measured snow. Every station has three forecasts:

- ``live``: what the sites show (``snowfall/conus``), at the station's elevation
- ``s3``: the NBM-only range of v3
- ``v3``: the frozen model

    python -m snowfall.v3.trial issue --day 20261225
    python -m snowfall.v3.trial score
    python -m snowfall.v3.trial check --day 20261225

``SNOWFALL_DATA_DIR`` holds the frozen model and stations in ``v3/`` and receives
``forecasts/`` and ``scores.csv``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from snowfall.backtest import backfill
from snowfall.backtest.score import _compute_crps_array
from snowfall.backtest.truth import BacktestStation, fetch_station_ghcn
from snowfall.conus.ranges import cumulative_range, main_share, region_weights
from snowfall.conus.resorts import _below_snow_level
from snowfall.v3.backfill_extra import _fetch_gefs_cycle
from snowfall.v3.inference_api import predict_resorts_v3
from snowfall.v3.metrics_v3 import WINDOWS_DAYS
from snowfall.v3.paths import DATA_ROOT, V3_DATA_DIR

MODEL_PATH = V3_DATA_DIR / "frozen_model_v3.joblib"
MANIFEST_PATH = V3_DATA_DIR / "frozen_model_v3_manifest.json"
STATIONS_PATH = V3_DATA_DIR / "trial_stations.parquet"
FORECASTS_DIR = DATA_ROOT / "forecasts"
SCORES_PATH = DATA_ROOT / "scores.csv"

MODELS = ("live", "s3", "v3")
LEADS = [24 * day for day in range(1, 12)]
KEYS = ["station_id", "init_time_utc", "window_days"]
# A forecast saved later than this could already have seen much of its first day.
MAX_ISSUE_DELAY_H = 12.0
# GEFS ends after 10 days, and v3 was trained that way.
_EXPECTED_MISSING = re.compile(r"gefs-pds.*\.f2(?:4[6-9]|5\d|6\d)\.idx$")


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def stations_with_weights(stations: pd.DataFrame, elevations: pd.DataFrame, resorts: list) -> pd.DataFrame:
    """Everything the trial needs to know about each station, including its region weights on the live map."""
    out = stations[["station_id", "name", "region", "lat", "lon", "elevation_ft", "obs_hour_local"]].merge(
        elevations[["station_id", "nbm_elev_ft", "hrrr_elev_ft", "gfs_elev_ft"]], on="station_id", validate="1:1"
    )
    out["live_weights"] = list(region_weights(out["lat"].to_numpy(), out["lon"].to_numpy(), resorts))
    return out


def load_stations() -> pd.DataFrame:
    stations = pd.read_parquet(STATIONS_PATH)
    if stations.empty or stations.isna().any().any():
        raise RuntimeError(f"{STATIONS_PATH.name} is empty or has blanks")
    return stations


def live_forecast(nbm: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    """The live sites' forecast at each station for one cycle, from the same code the sites use."""

    def steps(column: str) -> np.ndarray:
        wide = nbm.pivot(index="lead_hours", columns="station_id", values=column)
        return wide.loc[LEADS, stations["station_id"]].to_numpy(dtype=np.float64)

    main = steps("snow_in")
    # NBM has a median for the first two days only.
    median = main.copy()
    median[:2] = steps("snow_p50_in")[:2]
    if not np.isfinite(median).all():
        raise RuntimeError("NBM is missing its main number or median")
    weights = np.stack(stations["live_weights"].to_list())
    share = main_share(weights)
    below = _below_snow_level(stations["elevation_ft"].to_numpy(dtype=np.float64)[None, :], steps("snow_level_ft"))
    expected = np.cumsum(median * below * (1.0 - share) + main * share, axis=0)
    low, high = cumulative_range(LEADS, np.cumsum(main, axis=0), expected, weights)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "station_id": stations["station_id"].to_numpy(),
                    "init_time_utc": nbm["init_time_utc"].iloc[0],
                    "window_days": w,
                    "live_p10_in": low[w - 1],
                    "live_p50_in": expected[w - 1],
                    "live_p90_in": high[w - 1],
                }
            )
            for w in WINDOWS_DAYS
        ],
        ignore_index=True,
    )


def fetch_cycle(
    day: str, stations: pd.DataFrame, sampler: type[backfill._GridSampler] = backfill._GridSampler
) -> dict[str, pd.DataFrame]:
    """Download one 12 UTC run of every source, or fail if any part of it could not be read."""
    fetchers = {
        "nbm": backfill._fetch_nbm_cycle,
        "hrrr": backfill._fetch_hrrr_cycle,
        "gfs": backfill._fetch_gfs_cycle,
        "gefs": _fetch_gefs_cycle,
    }
    backfill.DOWNLOAD_FAILURES.clear()
    frames = {}
    for source, fetch in fetchers.items():
        at = sampler(stations["lat"].to_numpy(), stations["lon"].to_numpy())
        frames[source] = pd.DataFrame(fetch(day, stations, at))
    failed = [f for f in backfill.DOWNLOAD_FAILURES if not _EXPECTED_MISSING.search(f)]
    if failed:
        raise RuntimeError(f"{len(failed)} downloads failed, first: {failed[:3]}")
    return frames


def build_forecast(frames: dict[str, pd.DataFrame], stations: pd.DataFrame) -> pd.DataFrame:
    want = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["joblib_sha256"]
    if hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() != want:
        raise RuntimeError(f"{MODEL_PATH.name} does not match its manifest")

    nbm = frames["nbm"]
    extra = {k: v for k, v in frames.items() if k != "nbm"}
    v3 = predict_resorts_v3(nbm, stations, model_path=MODEL_PATH, extra_models=extra)
    gaps = v3.loc[v3["fallback_reason"] != "", "fallback_reason"]
    if len(gaps):
        raise RuntimeError(f"v3 is missing inputs for {len(gaps)} forecasts: {gaps.unique()[:3].tolist()}")
    # Without the other sources every region gets the NBM-only range.
    s3 = predict_resorts_v3(nbm, stations, model_path=MODEL_PATH, extra_models=None)

    quantiles = [f"p{q}_in" for q in (10, 50, 90)]
    out = v3[[*KEYS, "region", "routed_model"]].copy()
    for name, frame in (("v3", v3), ("s3", s3)):
        columns = frame[[*KEYS, *(f"snow_{q}" for q in quantiles)]]
        out = out.merge(columns.rename(columns={f"snow_{q}": f"{name}_{q}" for q in quantiles}), on=KEYS, validate="1:1")
    out = out.merge(live_forecast(nbm, stations), on=KEYS, validate="1:1")
    if len(out) != len(stations) * len(WINDOWS_DAYS) or out.isna().any().any():
        raise RuntimeError(f"Forecast is incomplete: {len(out)} rows")
    return out


def check(day: str) -> None:
    """Build a forecast without saving it, to prove that a machine can."""
    out = build_forecast(fetch_cycle(day, load_stations()), load_stations())
    print(f"{day}T12Z builds: {len(out)} forecasts, not saved")
    print(out.groupby("window_days")[[f"{m}_p50_in" for m in MODELS]].mean().round(3).to_string())


def issue(day: str) -> None:
    path = FORECASTS_DIR / f"{day}T12Z.parquet"
    if path.exists():
        print(f"{path.name} is already saved")
        return
    age_h = (_now() - pd.Timestamp(f"{day}T12:00:00Z")).total_seconds() / 3600.0
    if not 0.0 <= age_h <= MAX_ISSUE_DELAY_H:
        raise RuntimeError(f"{day}T12Z is {age_h:.1f} h old; the limit is {MAX_ISSUE_DELAY_H:.0f} h")
    stations = load_stations()
    out = build_forecast(fetch_cycle(day, stations), stations)
    out["issued_at_utc"] = _now().floor("s")
    FORECASTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    print(f"Saved {path.name}: {len(out)} forecasts at {len(stations)} stations")


def fetch_observations(stations: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Measured daily snow, dated by the 12 UTC day it best matches."""

    def one(st: object) -> pd.DataFrame | None:
        try:
            _, obs = fetch_station_ghcn(
                BacktestStation(st.station_id, st.name, st.region, st.elevation_ft), date_start=start, date_end=end
            )
        except (OSError, KeyError, ValueError) as exc:
            print(f"No measurements from {st.station_id}: {exc}")
            return None
        obs = obs.loc[obs["qc_passed"], ["station_id", "valid_end_utc", "obs_snow_in"]].copy()
        obs["valid_end_utc"] = pd.to_datetime(obs["valid_end_utc"], utc=True)
        # Midnight and Canadian stations stamp the day a report starts, as in `build_aligned_daily_nbm`.
        if st.obs_hour_local >= 22.0 or st.station_id.startswith("CAN"):
            obs["valid_end_utc"] += pd.Timedelta(days=1)
        return obs

    with ThreadPoolExecutor(8) as pool:
        frames = [f for f in pool.map(one, stations.itertuples(index=False)) if f is not None]
    if len(frames) < len(stations) / 2:
        raise RuntimeError(f"Only {len(frames)} of {len(stations)} stations could be read")
    return pd.concat(frames, ignore_index=True)


def match_observations(forecasts: pd.DataFrame, obs: pd.DataFrame) -> pd.DataFrame:
    """Forecasts whose every day was measured, with the measured total."""
    daily = obs.dropna().set_index(["station_id", "valid_end_utc"])["obs_snow_in"]
    total = np.zeros(len(forecasts))
    for day in range(1, max(WINDOWS_DAYS) + 1):
        inside = (forecasts["window_days"] >= day).to_numpy()
        at = pd.MultiIndex.from_arrays([forecasts["station_id"], forecasts["init_time_utc"] + pd.Timedelta(days=day)])
        total += np.where(inside, daily.reindex(at).to_numpy(), 0.0)
    out = forecasts.assign(obs_in=total)
    return out[np.isfinite(out["obs_in"])].reset_index(drop=True)


def score_table(pairs: pd.DataFrame) -> pd.DataFrame:
    """Scores per region and window length, plus all regions together."""
    pairs = pairs.copy()
    for m in MODELS:
        frame = pd.DataFrame({f"snow_p{q}_in": pairs[f"{m}_p{q}_in"] for q in (10, 50, 90)})
        frame["snow_in"], frame["obs_snow_in"] = frame["snow_p50_in"], pairs["obs_in"]
        pairs[f"{m}_crps"] = _compute_crps_array(frame)

    rows = []
    for region, by_region in [("all", pairs), *pairs.groupby("region")]:
        for window, g in by_region.groupby("window_days"):
            big = g[g["obs_in"] >= 6.0]
            row = {
                "region": region,
                "window_days": window,
                "forecasts": len(g),
                "days": g["init_time_utc"].nunique(),
                "snowy_forecasts": int((g["obs_in"] >= 1.0).sum()),
                "big_storm_forecasts": len(big),
            }
            for m in MODELS:
                miss = g[f"{m}_p50_in"] - g["obs_in"]
                inside = g["obs_in"].between(g[f"{m}_p10_in"] - 0.005, g[f"{m}_p90_in"] + 0.005)
                row |= {
                    f"{m}_range_score": g[f"{m}_crps"].mean(),
                    f"{m}_mean_error_in": miss.abs().mean(),
                    f"{m}_bias_in": miss.mean(),
                    f"{m}_big_storm_bias_in": miss[big.index].mean(),
                    f"{m}_inside_range": inside.mean(),
                }
            rows.append(row)
    return pd.DataFrame(rows).round(4)


def score() -> None:
    files = sorted(FORECASTS_DIR.glob("*.parquet"))
    if not files:
        raise RuntimeError("No saved forecasts")
    forecasts = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    forecasts["init_time_utc"] = pd.to_datetime(forecasts["init_time_utc"], utc=True)
    ends = forecasts["init_time_utc"] + pd.to_timedelta(forecasts["window_days"], unit="D")
    ended = forecasts[ends <= _now()].reset_index(drop=True)
    if ended.empty:
        print(f"{len(files)} saved forecasts, none finished yet")
        return
    start = ended["init_time_utc"].min().strftime("%Y-%m-%d")
    obs = fetch_observations(load_stations(), start, _now().strftime("%Y-%m-%d"))
    pairs = match_observations(ended, obs)
    if pairs.empty:
        print(f"{len(ended)} finished forecasts, no measurements yet")
        return
    table = score_table(pairs)
    table.to_csv(SCORES_PATH, index=False)
    print(table[table["region"] == "all"].T.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("issue", "check"):
        sub.add_parser(name).add_argument("--day", required=True, help="YYYYMMDD of the 12 UTC run")
    sub.add_parser("score")
    args = parser.parse_args()
    if args.cmd == "issue":
        issue(args.day)
    elif args.cmd == "check":
        check(args.day)
    else:
        score()


if __name__ == "__main__":
    main()
