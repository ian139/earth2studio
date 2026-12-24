"""CLI entry point for Phase 0-4 snowfall pipeline operations."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from snowfall.catalog import PilotResort, filter_stations, load_pilot_catalog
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
    build_resort_payload,
    write_payload_bundle,
)
from snowfall.serve.shadow import (
    public_scorecard,
    run_shadow_verification,
    save_forecast_inputs,
)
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

    p_sync = sub.add_parser("sync-obs", aliases=["sync-data"], help="Fetch AWDB and GHCN observations.")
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

    replay = sub.add_parser("replay-forecast", help="Rebuild payloads offline from a forecast snapshot.")
    replay.add_argument("--snapshot-dir", "--snapshot", type=Path, required=True)
    replay.add_argument("--out-dir", type=Path, required=True)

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

    p_conus = sub.add_parser(
        "run-conus",
        help="Fetch NBM 2.5km CONUS + corridor cycle, pack WebGL2 binary blobs, and sample NA resorts.",
    )
    p_conus.add_argument(
        "--out-dir",
        type=Path,
        default=Path("snowfall/data/conus"),
        help="Output directory for cycles/<cycle_id>/ and latest.json.",
    )
    p_conus.add_argument(
        "--lut-cache",
        type=Path,
        default=Path("snowfall/data/conus/luts"),
        help="Directory for precomputed LCC->LatLon bilinear LUT cache files.",
    )
    p_conus.add_argument(
        "--max-lead-hours",
        type=int,
        default=264,
        help="Maximum forecast lead hour to ingest (default 264).",
    )
    p_conus.add_argument(
        "--corridors",
        default="all",
        help='Comma-separated mountain corridor IDs or "all" (default "all").',
    )
    p_conus.add_argument(
        "--resorts-json",
        type=Path,
        default=Path("/Users/ian/Projects/ski-tracker/worker/resorts.json"),
        help="Path to North America resorts JSON catalog (falls back to pilot catalog if missing).",
    )
    p_conus.add_argument(
        "--cycle-id",
        type=str,
        default=None,
        help="Explicit NBM cycle ID (e.g. 20261224T00Z); defaults to the newest complete cycle.",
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


def _publish_snapshot(snapshot: Path, out_dir: Path) -> list[Path]:
    inputs = json.loads((snapshot / "forecast_inputs.json").read_text())
    trajectories = pd.read_parquet(snapshot / "shadow_trajectories.parquet")
    payloads = {}
    for slug, frame in trajectories.groupby("resort_slug"):
        meta = inputs["resorts"][slug]
        applied = meta["calibration_applied"]
        payload = build_resort_payload(
            PilotResort(**meta["resort"]), frame,
            init_time_utc=inputs["init_time_utc"], generated_at_utc=inputs["generated_at_utc"],
            model_mix_weights=meta["model_mix_weights"], feed_ages_hours=meta["feed_ages_hours"],
            calibration_applied=applied,
        )
        payload["metadata"].update(
            ml_applied=applied["phase2_ml"], emos_applied=applied["phase3_emos"],
            rejection_reasons=[applied["reason"]] if applied.get("reason") else [],
        )
        payloads[slug] = payload
    return write_payload_bundle(out_dir, payloads, inputs["scorecard"])


def _run_conus_command(args: argparse.Namespace) -> int:
    from snowfall.conus.nbm_ingest import (
        DEFAULT_LEAD_HOURS,
        fetch_nbm_conus_cycle,
        parse_cycle_id,
    )
    from snowfall.conus.pack import (
        _iso_utc,
        write_conus_cycle_bundle,
        write_latest_cycle,
    )
    from snowfall.conus.regions import CORRIDOR_IDS
    from snowfall.conus.resorts import build_conus_resort_outputs
    from snowfall.nationwide import load_na_resorts

    t0 = time.perf_counter()
    lead_hours = tuple(h for h in DEFAULT_LEAD_HOURS if h <= int(args.max_lead_hours))
    if not lead_hours:
        raise ValueError(f"No lead hours <= {args.max_lead_hours}")

    if args.corridors == "all":
        corridors: tuple[str, ...] | None = CORRIDOR_IDS
    else:
        corridors = tuple(c.strip() for c in str(args.corridors).split(",") if c.strip())

    cycle = None
    if getattr(args, "cycle_id", None):
        cycle = (args.cycle_id, parse_cycle_id(args.cycle_id))

    t_fetch = time.perf_counter()
    cycle_data = fetch_nbm_conus_cycle(
        lead_hours=lead_hours,
        corridors=corridors,
        lut_cache_dir=args.lut_cache,
        cycle=cycle,
    )
    fetch_s = time.perf_counter() - t_fetch

    t_pack = time.perf_counter()
    cycle_dir = write_conus_cycle_bundle(cycle_data, args.out_dir)
    pack_s = time.perf_counter() - t_pack

    t_resorts = time.perf_counter()
    resorts = load_na_resorts(args.resorts_json, store_dir=args.store)
    conus_grids_dict = {
        gid: {
            "bounds": gdata.spec.bounds,
            "fields": {
                "snow_p50_in": gdata.snow_p50_in,
                "snow_p90_in": gdata.snow_p90_in,
                "snow_p10_in": gdata.snow_p10_in,
                "qpf_in": gdata.qpf_in,
                "snow_level_ft": gdata.snow_level_ft,
                "slr": gdata.slr,
                "ptype": gdata.ptype,
                "gust_mph": gdata.gust_mph,
            },
        }
        for gid, gdata in cycle_data.grids.items()
    }
    build_conus_resort_outputs(
        conus_grids_dict=conus_grids_dict,
        lead_hours=cycle_data.lead_hours,
        valid_times_utc=[_iso_utc(dt) for dt in cycle_data.valid_times_utc],
        init_time_utc=_iso_utc(cycle_data.init_time_utc),
        resorts=resorts,
        out_cycle_dir=cycle_dir,
        generated_at_utc=_iso_utc(cycle_data.generated_at_utc),
    )
    write_latest_cycle(cycle_dir, args.out_dir)
    resorts_s = time.perf_counter() - t_resorts

    total_bytes = sum(p.stat().st_size for p in cycle_dir.rglob("*") if p.is_file())
    summary_path = cycle_dir / "summary.json"
    summary_kb = summary_path.stat().st_size / 1024.0 if summary_path.is_file() else 0.0
    total_s = time.perf_counter() - t0
    print(
        f"CONUS cycle {cycle_data.cycle_id}: {len(cycle_data.grids)} grids, "
        f"{len(cycle_data.lead_hours)} frames, {len(resorts)} resorts -> {cycle_dir}\n"
        f"  timing: fetch={fetch_s:.2f}s pack={pack_s:.2f}s resorts={resorts_s:.2f}s total={total_s:.2f}s\n"
        f"  bytes:  bundle={total_bytes / (1024.0 * 1024.0):.2f} MiB summary={summary_kb:.1f} KiB"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "replay-forecast":
        _publish_snapshot(args.snapshot_dir, args.out_dir)
        return 0
    if args.cmd == "run-conus":
        return _run_conus_command(args)
    catalog = load_pilot_catalog(args.ski_tracker if args.ski_tracker.exists() else None)
    store = GroundTruthStore(args.store)
    store.write_catalog(catalog)

    if args.cmd in ("sync-obs", "sync-data"):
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
        metadata: dict[str, dict[str, Any]] = {}
        paths = []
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
            contributions: Counter[str] = Counter()
            for weights in stitched["source_weights"]:
                contributions.update(weights)
            metadata[resort.slug] = {
                "resort": asdict(resort),
                "model_mix_weights": {k: v / len(stitched) for k, v in contributions.items()},
                "feed_ages_hours": feed_ages,
                "calibration_applied": cal_applied,
            }
            paths.append(stitched_cal)

        if not paths:
            print("No forecast trajectories available; nothing published.")
            return 1
        sc_path = args.scorecard_parquet or (args.store / "scorecard.parquet")
        sc_df = pd.read_parquet(sc_path) if sc_path.exists() else pd.DataFrame()
        generated = pd.Timestamp.now(tz="UTC")
        archive_dir = args.archive_dir or (args.store / "payload_archive")
        snapshot = archive_dir / generated.strftime("%Y%m%dT%H%M%S%fZ")
        inputs = {
            "init_time_utc": init_ts.isoformat(), "generated_at_utc": generated.isoformat(),
            "resorts": metadata, "scorecard": public_scorecard(sc_df),
        }
        save_forecast_inputs(snapshot, pd.concat(paths, ignore_index=True), inputs)
        written = _publish_snapshot(snapshot, args.out_dir)
        print(f"Wrote {len(written)} files to {args.out_dir} (archived snapshot: {snapshot})")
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
