"""CLI entry point for Phase 0-4 snowfall pipeline operations."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from snowfall.catalog import filter_stations, load_pilot_catalog
from snowfall.ensemble.calibrate import EMOSCalibrator, apply_live_calibration
from snowfall.ensemble.stitch import fetch_live_multimodel_point, stitch_ensembles
from snowfall.ingest.awdb import fetch_awdb_observations
from snowfall.ingest.baselines import archive_ski_tracker_forecast
from snowfall.ingest.ghcn import fetch_ghcn_daily
from snowfall.ml.models import SnowfallMLBundle
from snowfall.serve.cloudflare import DEFAULT_CF_DIST_DIR, deploy_cloudflare_site
from snowfall.serve.deploy_check import (
    build_r2_upload_plan,
    check_launchd_health,
    inspect_payload_bundle,
)
from snowfall.serve.payload import (
    build_public_scorecard_payload,
    build_resort_payload,
    write_payload_bundle,
)
from snowfall.serve.shadow import archive_payload_snapshot, run_shadow_verification
from snowfall.store import GroundTruthStore
from snowfall.ui.server import serve_ui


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
        help="Generate ML/EMOS-calibrated 0-15d per-resort JSON payloads + scorecard.",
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
    p_run.add_argument(
        "--no-calibration",
        action="store_true",
        help="Skip saved Phase 2 ML and Phase 3 EMOS calibration.",
    )
    p_run.add_argument(
        "--archive-dir",
        type=Path,
        default=None,
        help="Archive timestamped payload snapshot for shadow verification (defaults to <store>/payload_archive).",
    )

    p_shadow = sub.add_parser(
        "verify-shadow",
        help="Score archived live payloads and ski-tracker NWS/NBM baselines against SNOTEL/GHCN.",
    )
    p_shadow.add_argument(
        "--payloads-dir",
        type=Path,
        default=Path("snowfall/data/payloads"),
        help="Directory holding latest generated payloads.",
    )
    p_shadow.add_argument(
        "--archive-dir",
        type=Path,
        default=None,
        help="Archive directory of timestamped payload snapshots (defaults to <store>/payload_archive).",
    )
    p_shadow.add_argument(
        "--scorecard-parquet",
        type=Path,
        default=None,
        help="Scorecard Parquet path to refresh (defaults to <store>/scorecard.parquet).",
    )
    p_shadow.add_argument(
        "--scorecard-json",
        type=Path,
        default=None,
        help="Public scorecard JSON path to refresh (defaults to <payloads-dir>/scorecard.json).",
    )

    p_dep = sub.add_parser(
        "deploy-check",
        help="Run R2/KV upload dry-run, gzip/schema budget verification, and launchd health checks.",
    )
    p_dep.add_argument(
        "--payloads-dir",
        type=Path,
        default=Path("snowfall/data/payloads"),
    )
    p_dep.add_argument("--bucket", default="ski-tracker-data")

    p_ui = sub.add_parser(
        "serve-ui",
        help="Serve the local interactive forecast visualization UI.",
    )
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    p_ui.add_argument("--port", type=int, default=8765, help="Bind port (default 8765).")
    p_ui.add_argument(
        "--payloads-dir",
        type=Path,
        default=Path("snowfall/data/payloads"),
        help="Directory holding generated forecast payloads.",
    )
    p_ui.add_argument(
        "--open",
        action="store_true",
        help="Open the UI in the default web browser after starting.",
    )

    p_cf = sub.add_parser(
        "deploy-cf",
        help="Build Snowfall Studio static + API bundle and deploy to Cloudflare (snow.immemorized.com).",
    )
    p_cf.add_argument(
        "--payloads-dir",
        type=Path,
        default=Path("snowfall/data/payloads"),
        help="Directory holding generated forecast payloads.",
    )
    p_cf.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_CF_DIST_DIR,
        help="Output directory for Cloudflare Workers Static Assets.",
    )
    p_cf.add_argument(
        "--dry-run",
        action="store_true",
        help="Build the static + API bundle without running wrangler deploy.",
    )

    return parser


def _load_calibration_artifacts(
    store_dir: Path,
) -> tuple[SnowfallMLBundle | None, EMOSCalibrator | None, dict[str, dict[str, Any]]]:
    ml_path = store_dir / "phase2_ml_bundle.joblib"
    emos_path = store_dir / "phase3_emos.joblib"
    terrain_path = store_dir / "terrain_features.parquet"

    ml_bundle = SnowfallMLBundle.load(ml_path) if ml_path.exists() else None
    emos = EMOSCalibrator.load(emos_path) if emos_path.exists() else None
    terrain_by_entity: dict[str, dict[str, Any]] = {}
    if terrain_path.exists():
        tdf = pd.read_parquet(terrain_path)
        for _, row in tdf.iterrows():
            terrain_by_entity[str(row["entity_id"])] = row.to_dict()
    return ml_bundle, emos, terrain_by_entity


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

        ml_bundle, emos, terrain_by_entity = (
            (None, None, {})
            if args.no_calibration
            else _load_calibration_artifacts(args.store)
        )

        init_ts = pd.Timestamp.now(tz="UTC").floor("6h")
        resort_payloads: dict[str, dict[str, Any]] = {}
        for resort in resorts:
            reg_6h, glb_6h, feed_ages = fetch_live_multimodel_point(
                resort, init_time_utc=init_ts
            )
            stitched = stitch_ensembles(reg_6h, glb_6h, n_target_members=31)
            if stitched.empty:
                print(f"WARN: no live feeds returned for {resort.slug}; skipping")
                continue

            stitched_cal, cal_applied = apply_live_calibration(
                stitched,
                terrain_row=terrain_by_entity.get(resort.slug),
                ml_bundle=ml_bundle,
                emos=emos,
            )
            active = [k for k, age in feed_ages.items() if age <= 12.0]
            weights = {k: (1.0 / len(active) if k in active and active else 0.0) for k in feed_ages}
            resort_payloads[resort.slug] = build_resort_payload(
                resort,
                stitched_cal,
                init_time_utc=init_ts,
                model_mix_weights=weights,
                feed_ages_hours=feed_ages,
                calibration_applied=cal_applied,
            )

        sc_path = args.scorecard_parquet or (args.store / "scorecard.parquet")
        sc_df = pd.read_parquet(sc_path) if sc_path.exists() else pd.DataFrame()
        scorecard_payload = build_public_scorecard_payload(sc_df)
        written = write_payload_bundle(args.out_dir, resort_payloads, scorecard_payload)
        archive_dir = args.archive_dir or (args.store / "payload_archive")
        snap = archive_payload_snapshot(args.out_dir, archive_dir)
        cal_summary = f"ml={ml_bundle is not None}, emos={emos is not None}"
        print(
            f"Wrote {len(resort_payloads)} resort payloads + scorecard/manifest "
            f"({len(written)} files, {cal_summary}) to {args.out_dir}"
            + (f" (archived snapshot: {snap})" if snap is not None else "")
        )
        return 0

    if args.cmd == "verify-shadow":
        archive_dir = args.archive_dir or (args.store / "payload_archive")
        sc_parquet = args.scorecard_parquet or (args.store / "scorecard.parquet")
        sc_json = args.scorecard_json or (args.payloads_dir / "scorecard.json")
        refreshed = run_shadow_verification(
            store,
            catalog,
            payloads_dir=args.payloads_dir,
            archive_dir=archive_dir,
            scorecard_parquet=sc_parquet,
            scorecard_json=sc_json,
        )
        modes = refreshed["eval_mode"].value_counts().to_dict() if "eval_mode" in refreshed.columns else {}
        print(f"Refreshed scorecard ({len(refreshed)} rows, modes={modes}) -> {sc_json}")
        return 0

    if args.cmd == "serve-ui":
        serve_ui(
            payloads_dir=args.payloads_dir,
            store_dir=args.store,
            host=args.host,
            port=args.port,
            open_browser=args.open,
        )
        return 0

    if args.cmd == "deploy-cf":
        res = deploy_cloudflare_site(
            payloads_dir=args.payloads_dir,
            store_dir=args.store,
            out_dir=args.out_dir,
            dry_run=args.dry_run,
        )
        kb = res["total_bytes"] / 1024.0
        mode = "DRY-RUN" if args.dry_run else "DEPLOYED"
        print(
            f"Cloudflare [{mode}]: {res['n_files']} files ({kb:.1f} KB), "
            f"{res['resorts']} resorts, DEMs={res['dem_sources']} -> {res['out_dir']}"
        )
        return 0

    if args.cmd == "deploy-check":
        report = inspect_payload_bundle(
            args.payloads_dir,
            expected_resorts=[r.slug for r in catalog.resorts],
        )
        launchd = check_launchd_health()
        plan = build_r2_upload_plan(report, bucket=args.bucket)
        print(
            f"Bundle: {'PASS' if report['passed'] else 'FAIL'} | "
            f"Launchd: {'PASS' if launchd['passed'] else 'FAIL'} | "
            f"R2 dry-run objects: {len(plan)} "
            f"({report['total_gzip_bytes'] / 1024.0:.1f} KB gzip, {report['overall_compression_ratio']:.2f}x)"
        )
        return 0 if (report["passed"] and launchd["passed"]) else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
