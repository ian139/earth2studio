"""CLI entry point for Phase 0-4 snowfall pipeline operations."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from snowfall.catalog import filter_stations, load_pilot_catalog
from snowfall.ensemble.stitch import fetch_live_multimodel_point, stitch_ensembles
from snowfall.ingest.awdb import fetch_awdb_observations
from snowfall.ingest.baselines import archive_ski_tracker_forecast
from snowfall.ingest.ghcn import fetch_ghcn_daily
from snowfall.serve.payload import (
    build_public_scorecard_payload,
    build_resort_payload,
    write_payload_bundle,
)
from snowfall.store import GroundTruthStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m snowfall.cli",
        description="Wasatch + Green Mountains snowfall pipeline CLI (Phase 0-4).",
    )
    parser.add_argument(
        "--store",
        type=Path,
        default=Path("snowfall/data"),
        help="Path to local Parquet ground-truth store directory.",
    )
    parser.add_argument(
        "--ski-tracker",
        type=Path,
        default=Path("../ski-tracker"),
        help="Optional path to ../ski-tracker checkout (read-only).",
    )

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sync = sub.add_parser("sync-obs", help="Fetch AWDB (SNOTEL/SCAN) and GHCN-Daily observations.")
    p_sync.add_argument("--begin", required=True, help="Start date YYYY-MM-DD.")
    p_sync.add_argument("--end", required=True, help="End date YYYY-MM-DD.")
    p_sync.add_argument("--region", choices=("wasatch", "green_mountains"), default=None)
    p_sync.add_argument("--freq", choices=("daily", "hourly"), default="daily")

    p_arch = sub.add_parser("archive-baselines", help="Archive ski-tracker public/data/forecast.json.")
    p_arch.add_argument(
        "--forecast-json",
        type=Path,
        default=None,
        help="Explicit path to forecast.json (defaults to <ski-tracker>/public/data/forecast.json).",
    )

    p_run = sub.add_parser(
        "run-forecast",
        help="Generate stitched 0-15d per-resort JSON payloads + public verification scorecard.",
    )
    p_run.add_argument(
        "--out-dir",
        type=Path,
        default=Path("snowfall/data/payloads"),
        help="Output directory for resorts/*.json, scorecard.json, and manifest.json.",
    )
    p_run.add_argument("--region", choices=("wasatch", "green_mountains"), default=None)
    p_run.add_argument(
        "--resorts",
        nargs="*",
        default=None,
        help="Optional subset of pilot resort slugs to run.",
    )
    p_run.add_argument(
        "--scorecard-parquet",
        type=Path,
        default=None,
        help="Optional scorecard parquet to publish (defaults to <store>/scorecard.parquet).",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    catalog = load_pilot_catalog(args.ski_tracker if args.ski_tracker.exists() else None)
    store = GroundTruthStore(args.store)
    store.write_catalog(catalog)

    if args.cmd == "sync-obs":
        stations = filter_stations(catalog.stations, region=args.region)
        awdb_df = fetch_awdb_observations(stations, args.begin, args.end, freq=args.freq)
        n_awdb = store.upsert_observations(awdb_df, freq=args.freq)
        print(f"AWDB ({args.freq}): fetched {len(awdb_df)} rows (store total: {n_awdb})")
        if args.freq == "daily":
            ghcn_df = fetch_ghcn_daily(stations, begin_date=args.begin, end_date=args.end)
            n_ghcn = store.upsert_observations(ghcn_df, freq="daily")
            print(f"GHCN (daily): fetched {len(ghcn_df)} rows (store total: {n_ghcn})")
        return 0

    if args.cmd == "archive-baselines":
        fc_path = args.forecast_json or (args.ski_tracker / "public" / "data" / "forecast.json")
        n_rows = archive_ski_tracker_forecast(fc_path, store, catalog)
        print(f"Archived baselines from {fc_path} (store total: {n_rows})")
        return 0

    if args.cmd == "run-forecast":
        resorts = list(catalog.resorts)
        if args.region is not None:
            resorts = [r for r in resorts if r.region == args.region]
        if args.resorts:
            wanted = set(args.resorts)
            resorts = [r for r in resorts if r.slug in wanted]

        init_ts = pd.Timestamp.now(tz="UTC").floor("6h")
        resort_payloads: dict[str, dict[str, object]] = {}
        for resort in resorts:
            reg_6h, glb_6h, feed_ages = fetch_live_multimodel_point(
                resort, init_time_utc=init_ts
            )
            stitched = stitch_ensembles(reg_6h, glb_6h, n_target_members=31)
            if stitched.empty:
                print(f"WARN: no live feeds returned for {resort.slug}; skipping")
                continue
            active = [k for k, age in feed_ages.items() if age <= 12.0]
            weights = {k: (1.0 / len(active) if k in active and active else 0.0) for k in feed_ages}
            resort_payloads[resort.slug] = build_resort_payload(
                resort,
                stitched,
                init_time_utc=init_ts,
                model_mix_weights=weights,
                feed_ages_hours=feed_ages,
            )

        sc_path = args.scorecard_parquet or (args.store / "scorecard.parquet")
        sc_df = pd.read_parquet(sc_path) if sc_path.exists() else pd.DataFrame()
        scorecard_payload = build_public_scorecard_payload(sc_df)
        written = write_payload_bundle(args.out_dir, resort_payloads, scorecard_payload)
        print(
            f"Wrote {len(resort_payloads)} resort payloads + scorecard/manifest "
            f"({len(written)} files) to {args.out_dir}"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
