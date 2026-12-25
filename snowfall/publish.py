"""Publish the newest NBM forecast cycle to snow.immemorized.com.

One run fetches the cycle, packs the map grids, samples every resort, archives
the forecast for verification, refreshes the scorecard and deploys. It exits
early when the newest complete cycle is already live, so it can run on any
schedule. ski.immemorized.com proxies the result.

Needs a ski-tracker checkout with current data (``--ski-tracker``) and, to
deploy, ``wrangler`` with Cloudflare credentials.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import tempfile
import time
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from snowfall.catalog_na import SKI_TRACKER_DIR
from snowfall.conus import find_latest_nbm_cycle
from snowfall.conus.nbm_ingest import (
    ConusCycleData,
    fetch_nbm_conus_cycle,
    parse_cycle_id,
)
from snowfall.conus.pack import _iso_utc, write_conus_cycle_bundle, write_latest_cycle
from snowfall.conus.ranges import add_expected_and_ranges
from snowfall.conus.regions import CORRIDOR_IDS
from snowfall.conus.resorts import build_conus_resort_outputs
from snowfall.nationwide import NAResort, load_na_resorts
from snowfall.serve.cloudflare import deploy_cloudflare_site
from snowfall.verify.regional_scorecard import main as score

logger = logging.getLogger(__name__)

MANIFEST_URL = "https://snow.immemorized.com/api/conus/manifest"
_LIVE_CHECKS = 12
_LIVE_CHECK_INTERVAL_S = 10


def live_cycle_id() -> str | None:
    """Cycle the live site serves, or None when it cannot be read."""
    request = urllib.request.Request(  # noqa: S310 - fixed https URL
        f"{MANIFEST_URL}?t={time.time_ns()}", headers={"User-Agent": "snowfall-publish"}
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as resp:  # noqa: S310
            return json.load(resp).get("cycle_id")
    except (OSError, ValueError) as exc:
        logger.warning("Could not read the live cycle: %s", exc)
        return None


def load_cycle(
    cycle_id: str, data_dir: Path, ski_tracker: Path
) -> tuple[ConusCycleData, tuple[NAResort, ...]]:
    """Fetch one cycle with the forecast the sites show, and the resorts it is for."""
    conus_dir = data_dir / "conus"
    cycle = fetch_nbm_conus_cycle(
        corridors=CORRIDOR_IDS,
        lut_cache_dir=conus_dir / "luts",
        cycle=(cycle_id, parse_cycle_id(cycle_id)),
    )
    resorts_json = ski_tracker / "worker" / "resorts.json"
    if not resorts_json.is_file():
        raise FileNotFoundError(f"Resort list not found: {resorts_json}")
    resorts = load_na_resorts(resorts_json, store_dir=data_dir)
    add_expected_and_ranges(cycle, resorts)
    return cycle, resorts


def build_cycle(cycle: ConusCycleData, resorts: Sequence[NAResort], data_dir: Path) -> Path:
    """Pack a cycle into ``data_dir/conus``; returns its directory."""
    conus_dir = data_dir / "conus"
    cycle_dir = write_conus_cycle_bundle(cycle, conus_dir)
    fields = (
        "snow_p50_in",
        "snow_main_in",
        "qpf_in",
        "snow_level_ft",
        "slr",
        "ptype",
        "gust_mph",
    )
    build_conus_resort_outputs(
        conus_grids_dict={
            grid_id: {
                "bounds": grid.spec.bounds,
                "fields": {name: getattr(grid, name) for name in fields},
            }
            for grid_id, grid in cycle.grids.items()
        },
        lead_hours=cycle.lead_hours,
        valid_times_utc=[_iso_utc(dt) for dt in cycle.valid_times_utc],
        init_time_utc=_iso_utc(cycle.init_time_utc),
        resorts=resorts,
        out_cycle_dir=cycle_dir,
        generated_at_utc=_iso_utc(cycle.generated_at_utc),
    )
    write_latest_cycle(cycle_dir, conus_dir)
    for old in (conus_dir / "cycles").iterdir():
        if old != cycle_dir:
            shutil.rmtree(old)
    logger.info("Built %s: %d grids, %d resorts", cycle.cycle_id, len(cycle.grids), len(resorts))
    return cycle_dir


def publish(data_dir: Path, ski_tracker: Path, *, force: bool, dry_run: bool) -> bool:
    """Publish the newest complete cycle; False when it or a newer one is already live."""
    latest = find_latest_nbm_cycle()[0]
    live = live_cycle_id()
    # Never step back to an older cycle, e.g. when a newer one is briefly unreadable.
    if live is not None and live >= latest and not force:
        logger.info("Cycle %s is already live (newest complete: %s)", live, latest)
        return False
    logger.info("Publishing %s (live: %s)", latest, live)

    cycle, resorts = load_cycle(latest, data_dir, ski_tracker)
    cycle_dir = build_cycle(cycle, resorts, data_dir)
    try:
        score(
            [
                f"--data-dir={data_dir}",
                f"--cycle-dir={cycle_dir}",
                f"--history-dir={ski_tracker / 'public' / 'history'}",
                f"--ski-tracker-forecast={ski_tracker / 'public' / 'data' / 'forecast.json'}",
            ]
        )
    except Exception:
        # The forecast matters more than its scores; the previous scorecard stays up.
        logger.exception("Scorecard failed; publishing the forecast without a new one")

    with tempfile.TemporaryDirectory(prefix="snowfall-dist-") as out_dir:
        site = deploy_cloudflare_site(data_dir, Path(out_dir) / "site", dry_run=dry_run)
    logger.info(
        "%s: %d files, %.1f MB, %d resorts",
        "Dry run" if dry_run else "Deployed",
        site["n_files"],
        site["total_bytes"] / 1e6,
        site["resorts"],
    )
    if dry_run:
        return True

    for _ in range(_LIVE_CHECKS):
        live = live_cycle_id()
        if live == latest:
            logger.info("Cycle %s is live", latest)
            return True
        time.sleep(_LIVE_CHECK_INTERVAL_S)
    raise RuntimeError(f"Deployed {latest} but the live site reports {live}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m snowfall.publish", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("snowfall/data"))
    parser.add_argument("--ski-tracker", type=Path, default=SKI_TRACKER_DIR)
    parser.add_argument("--force", action="store_true", help="Publish even when the cycle is already live.")
    parser.add_argument("--dry-run", action="store_true", help="Build everything without deploying.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    publish(args.data_dir, args.ski_tracker, force=args.force, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
