"""Regional verification scorecard and automatic promotion gate for NA resorts."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import tempfile
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from snowfall.conus.ranges import exceedance_prob_from_quantiles, range_quantiles
from snowfall.ingest.na_stations import load_na_station_inventory
from snowfall.regions import NA_REGIONS
from snowfall.verify.metrics import brier_skill_score

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "2.0"
ARCHIVE_SCHEMA_VERSION = "3.0"
DEFAULT_MIN_PAIRS = 30
DEFAULT_MIN_DAYS = 10
DEFAULT_MIN_SNOW_DAYS = 5
BIAS_TOLERANCE_IN = 0.25
SNOW_DAY_THRESHOLD_IN = 1.0
NWS_MAX_OFFSET_H = 6.0
_BSS_THRESHOLD_IN = 6.0


def _finite_or_none(val: Any, *, digits: int | None = None) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return round(out, digits) if digits is not None else out


def _atomic_write_json(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, allow_nan=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _parse_range_quantiles(
    raw: Any, *, default: tuple[float, float]
) -> tuple[float, float]:
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        lo = _finite_or_none(raw[0])
        hi = _finite_or_none(raw[1])
        if lo is not None and hi is not None and 0.0 < lo < 0.5 < hi < 1.0:
            return (lo, hi)
    return default


def _parse_utc_iso(value: str) -> datetime:
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _load_ski_tracker_nws(
    forecast_path: Path | None,
) -> tuple[dict[str, float | None], datetime | None]:
    """Extract ``{slug: nws_or_hrdps_24h_in}`` and generated time from forecast.json."""
    out: dict[str, float | None] = {}
    if forecast_path is None or not forecast_path.exists():
        return out, None
    try:
        raw = json.loads(forecast_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read ski-tracker forecast %s: %s", forecast_path, exc)
        return out, None
    if not isinstance(raw, Mapping):
        return out, None
    gen_raw = raw.get("generatedAt")
    generated_at: datetime | None = None
    if isinstance(gen_raw, str) and gen_raw:
        try:
            generated_at = _parse_utc_iso(gen_raw)
        except ValueError:
            generated_at = None
    resorts = raw.get("resorts")
    if not isinstance(resorts, Mapping):
        return out, generated_at
    for slug, entry in resorts.items():
        if not isinstance(entry, Mapping):
            continue
        source = str(entry.get("source") or "").lower()
        snow24 = _finite_or_none(entry.get("snow24hIn"))
        out[str(slug)] = snow24 if source in ("nws", "hrdps") else None
    return out, generated_at


def _sum_24h_detail(
    detail: Mapping[str, Any],
) -> tuple[float, float, float, float | None] | None:
    """First-24h mid-mountain low, expected and high totals, and raw NBM P50."""
    steps = detail.get("steps")
    if not isinstance(steps, list) or not steps:
        return None
    try:
        day = detail["windows"]["24h"]["mid"]
    except (KeyError, TypeError):
        return None
    totals = [_finite_or_none(day.get(key)) for key in ("p10_in", "p50_in", "p90_in")]
    if any(v is None for v in totals):
        return None
    p10, p50, p90 = (float(v) for v in totals)
    nbm = 0.0
    nbm_complete = True
    seen = False
    for step in steps:
        if not isinstance(step, Mapping):
            continue
        try:
            lead = int(step.get("lead_hours"))
        except (TypeError, ValueError):
            continue
        if lead <= 0 or lead > 24:
            continue
        seen = True
        raw = _finite_or_none(step.get("nbm_raw_p50_in"))
        if raw is None:
            nbm_complete = False
        else:
            nbm += raw
    if not seen:
        return None
    return (
        round(p10, 4),
        round(p50, 4),
        round(p90, 4),
        round(nbm, 4) if nbm_complete else None,
    )


def archive_na_forecast_snapshot(
    cycle_dir: Path | str,
    archive_dir: Path | str,
    *,
    ski_tracker_forecast_path: Path | str | None = None,
    snapshot_time_utc: datetime | None = None,
) -> Path:
    """Archive a CONUS cycle's resorts/*.json as one idempotent file per cycle_id.

    ski-tracker refreshes NWS/HRDPS once a day, often after a cycle is first
    archived, so an existing archive is rewritten only while it lacks them.
    """
    cycle_path = Path(cycle_dir)
    resorts_dir = cycle_path / "resorts"
    if not resorts_dir.is_dir():
        raise FileNotFoundError(f"CONUS resorts directory not found: {resorts_dir}")

    archive_path = Path(archive_dir)
    fc_path = Path(ski_tracker_forecast_path) if ski_tracker_forecast_path else None
    nws_by_slug, fc_generated_at = _load_ski_tracker_nws(fc_path)

    manifest: Mapping[str, Any] = {}
    manifest_path = cycle_path / "manifest.json"
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, Mapping):
                manifest = loaded
        except (OSError, json.JSONDecodeError):
            manifest = {}

    detail_paths = sorted(resorts_dir.glob("*.json"))
    if not detail_paths:
        raise ValueError(f"No resort detail files found in {resorts_dir}")

    details: list[tuple[str, dict[str, Any]]] = []
    for path in detail_paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipping unreadable resort detail %s: %s", path, exc)
            continue
        if not isinstance(data, dict):
            continue
        meta = data.get("resort")
        slug = str((meta or {}).get("slug") or path.stem)
        details.append((slug, data))

    init_raw = manifest.get("init_time_utc")
    if not isinstance(init_raw, str) or not init_raw:
        for _, data in details:
            candidate = data.get("init_time_utc")
            if isinstance(candidate, str) and candidate:
                init_raw = candidate
                break
    if not isinstance(init_raw, str) or not init_raw:
        raise ValueError(f"Could not determine init_time_utc for {cycle_path}")
    init_dt = _parse_utc_iso(init_raw)

    cycle_id = manifest.get("cycle_id")
    if not isinstance(cycle_id, str) or not cycle_id:
        cycle_id = init_dt.strftime("%Y%m%dT%HZ")
    generated_raw = manifest.get("generated_at_utc")
    if not isinstance(generated_raw, str) or not generated_raw:
        generated_raw = next(
            (
                str(data["generated_at_utc"])
                for _, data in details
                if isinstance(data.get("generated_at_utc"), str)
            ),
            init_dt.isoformat(),
        )
    generated_dt = _parse_utc_iso(generated_raw)

    out_file = archive_path / f"{cycle_id}.json"
    if out_file.is_file():
        existing = json.loads(out_file.read_text(encoding="utf-8"))
        if existing.get("schema_version") == ARCHIVE_SCHEMA_VERSION and any(
            rec["nws_24h_in"] is not None for rec in existing["resorts"].values()
        ):
            return out_file

    # The NWS/HRDPS 24 h total starts when forecast.json was generated; drop it when that
    # window is too far from this cycle's to be scored against the same observation.
    nws_fresh = (
        fc_generated_at is not None
        and abs((fc_generated_at - init_dt).total_seconds()) <= NWS_MAX_OFFSET_H * 3600.0
    )

    ts = (snapshot_time_utc or datetime.now(tz=timezone.utc)).astimezone(timezone.utc)
    valid_date = (init_dt + timedelta(hours=24)).date().isoformat()
    window_end = (init_dt + timedelta(hours=24)).isoformat()

    resorts_out: dict[str, dict[str, Any]] = {}
    for slug, data in details:
        sums = _sum_24h_detail(data)
        if sums is None:
            continue
        p10, p50, p90, nbm = sums
        meta = data.get("resort")
        region = meta.get("score_region") if isinstance(meta, Mapping) else None
        resorts_out[slug] = {
            "init_time_utc": init_dt.isoformat(),
            "valid_date": valid_date,
            "window_end_utc": window_end,
            "region": str(region) if isinstance(region, str) else "",
            "our_p10_24h_in": p10,
            "our_p50_24h_in": p50,
            "our_p90_24h_in": p90,
            "nbm_24h_in": nbm,
            "nws_24h_in": nws_by_slug.get(slug) if nws_fresh else None,
        }

    q_lo, q_hi = _parse_range_quantiles(
        manifest.get("range_quantiles"), default=range_quantiles()
    )
    snapshot = {
        "schema_version": ARCHIVE_SCHEMA_VERSION,
        "cycle_id": cycle_id,
        "init_time_utc": init_dt.isoformat(),
        "generated_at_utc": generated_dt.isoformat(),
        "snapshot_time_utc": ts.isoformat(),
        "forecast_generated_at_utc": (
            fc_generated_at.isoformat() if fc_generated_at is not None else None
        ),
        "range_quantiles": [q_lo, q_hi],
        "resort_count": len(resorts_out),
        "resorts": resorts_out,
    }
    _atomic_write_json(snapshot, out_file)
    return out_file


def _pinball_crps(
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
    obs: np.ndarray,
    *,
    q_lo: np.ndarray | float = 0.1,
    q_hi: np.ndarray | float = 0.9,
) -> float | None:
    """Quantile-based CRPS approximation using low/p50/high pinball losses."""
    if obs.size == 0:
        return None
    losses = []
    for tau, q in ((q_lo, p10), (0.5, p50), (q_hi, p90)):
        err = obs - q
        pinball = np.where(err >= 0.0, tau * err, (tau - 1.0) * err)
        losses.append(pinball)
    return _finite_or_none(2.0 * float(np.mean(losses)), digits=4)


def _exceedance_prob_from_quantiles(
    p10: float,
    p50: float,
    p90: float,
    threshold: float,
    *,
    q_lo: float = 0.1,
    q_hi: float = 0.9,
) -> float:
    """Exceedance probability P(Y >= threshold) from a (low, p50, high) triplet."""
    return exceedance_prob_from_quantiles(
        p10, p50, p90, threshold, quantiles=(q_lo, q_hi)
    )


def _mae_and_bias(preds: Sequence[float], obs: Sequence[float]) -> tuple[float | None, float | None]:
    if not preds:
        return None, None
    p = np.asarray(preds, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64)
    diff = p - y
    return (
        _finite_or_none(float(np.mean(np.abs(diff))), digits=4),
        _finite_or_none(float(np.mean(diff)), digits=4),
    )


def evaluate_promotion(
    n_pairs: int,
    n_days: int,
    n_snow_days: int,
    our_mae: float | None,
    our_bias: float | None,
    nbm_mae: float | None,
    nbm_bias: float | None,
    nws_mae: float | None,
    *,
    min_pairs: int = DEFAULT_MIN_PAIRS,
    min_days: int = DEFAULT_MIN_DAYS,
    min_snow_days: int = DEFAULT_MIN_SNOW_DAYS,
) -> tuple[bool, str, str]:
    """Return ``(promoted, status, status_reason)`` for a region's verification metrics.

    A missing NBM or NWS baseline always blocks promotion rather than being
    skipped; all models are scored on the same complete matched set.
    """
    if n_pairs < min_pairs:
        return (
            False,
            "collecting_samples",
            f"Need {min_pairs} matched pairs with forecast, NBM, NWS and observation (have {n_pairs})",
        )
    if n_days < min_days:
        return (
            False,
            "collecting_samples",
            f"Need {min_days} distinct observation dates (have {n_days})",
        )
    if n_snow_days < min_snow_days:
        return (
            False,
            "collecting_samples",
            f"Need {min_snow_days} snow days with >= {SNOW_DAY_THRESHOLD_IN:.0f} in observed (have {n_snow_days})",
        )
    if our_mae is None:
        return (
            False,
            "collecting_samples",
            "Missing model MAE for promotion evaluation",
        )

    missing: list[str] = []
    if nbm_mae is None:
        missing.append("NBM")
    if nws_mae is None:
        missing.append("NWS")
    if missing:
        return (
            False,
            "blocked",
            f"Missing {' and '.join(missing)} baseline; promotion blocked",
        )

    failures: list[str] = []
    if not (our_mae < nbm_mae):
        failures.append(f"model MAE {our_mae:.2f} in >= NBM MAE {nbm_mae:.2f} in")
    if not (our_mae < nws_mae):
        failures.append(f"model MAE {our_mae:.2f} in >= NWS MAE {nws_mae:.2f} in")
    if (
        nbm_bias is not None
        and our_bias is not None
        and abs(our_bias) > abs(nbm_bias) + BIAS_TOLERANCE_IN
    ):
        failures.append(
            f"|model bias| {abs(our_bias):.2f} in > |NBM bias| {abs(nbm_bias):.2f} + {BIAS_TOLERANCE_IN:.2f} in"
        )

    if failures:
        return (False, "below_baseline", "; ".join(failures))
    return (
        True,
        "promoted",
        f"Beats baselines across {n_pairs} matched pairs on {n_days} dates (MAE {our_mae:.2f} in)",
    )


def _load_pilot_oos_by_region(pilot_scorecard_path: Path | None) -> dict[str, Any]:
    if pilot_scorecard_path is None or not pilot_scorecard_path.exists():
        return {}
    try:
        raw = json.loads(pilot_scorecard_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read pilot scorecard %s: %s", pilot_scorecard_path, exc)
        return {}
    if not isinstance(raw, Mapping):
        return {}
    rows = raw.get("rows")
    if isinstance(rows, list):
        by_region: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            region = row.get("region")
            if isinstance(region, str) and region:
                by_region.setdefault(region, []).append(dict(row))
        return by_region
    return {}


def compute_regional_scorecard(
    archive_dir: Path | str,
    history_dir: Path | str,
    *,
    pilot_scorecard_path: Path | str | None = None,
    min_pairs: int = DEFAULT_MIN_PAIRS,
    min_days: int = DEFAULT_MIN_DAYS,
    min_snow_days: int = DEFAULT_MIN_SNOW_DAYS,
    generated_at_utc: datetime | None = None,
) -> dict[str, Any]:
    """Match archived CONUS forecasts against station observations into scorecard v2.0."""
    arch_path = Path(archive_dir)
    hist_path = Path(history_dir)
    pilot_path = Path(pilot_scorecard_path) if pilot_scorecard_path else None

    inventory = load_na_station_inventory(hist_path)
    pilot_oos = _load_pilot_oos_by_region(pilot_path)

    candidates: dict[tuple[str, str], tuple[tuple[float, datetime], dict[str, Any]]] = {}
    if arch_path.is_dir():
        for snap_path in sorted(arch_path.glob("*.json")):
            try:
                snap = json.loads(snap_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Skipping unreadable snapshot %s: %s", snap_path, exc)
                continue
            if not isinstance(snap, Mapping):
                continue
            if snap.get("schema_version") != ARCHIVE_SCHEMA_VERSION:
                logger.info(
                    "Ignoring snapshot %s with schema_version=%r (expected %s)",
                    snap_path,
                    snap.get("schema_version"),
                    ARCHIVE_SCHEMA_VERSION,
                )
                continue
            snap_q_lo, snap_q_hi = _parse_range_quantiles(
                snap.get("range_quantiles"), default=(0.10, 0.90)
            )
            resorts_map = snap.get("resorts")
            if not isinstance(resorts_map, Mapping):
                continue
            for slug, rec in resorts_map.items():
                if not isinstance(rec, Mapping):
                    continue
                valid_date = rec.get("valid_date")
                p50 = _finite_or_none(rec.get("our_p50_24h_in"))
                if not isinstance(valid_date, str) or not valid_date or p50 is None:
                    continue
                obs = inventory.observed_snow_in(str(slug), valid_date)
                if obs is None:
                    continue
                region_id = rec.get("region")
                if region_id not in NA_REGIONS:
                    inv_rec = inventory.records.get(str(slug))
                    region_id = inv_rec.region if inv_rec else None
                if region_id not in NA_REGIONS:
                    continue
                init_raw = rec.get("init_time_utc")
                if not isinstance(init_raw, str) or not init_raw:
                    continue
                try:
                    init_dt = _parse_utc_iso(init_raw)
                except ValueError:
                    continue
                try:
                    obs_day = date.fromisoformat(valid_date)
                except ValueError:
                    continue
                window_end_raw = rec.get("window_end_utc")
                if isinstance(window_end_raw, str) and window_end_raw:
                    try:
                        window_end = _parse_utc_iso(window_end_raw)
                    except ValueError:
                        window_end = init_dt + timedelta(hours=24)
                else:
                    window_end = init_dt + timedelta(hours=24)
                # One cycle per resort and observation date: diurnal station snow
                # is keyed by the local calendar date of the morning reading, so
                # anchor the observation at 12:00 UTC on that date and pick the
                # cycle whose 24 h window ends closest to it (ties -> earlier init).
                ref = datetime.combine(obs_day, time(12, 0), tzinfo=timezone.utc)
                rank = (abs((window_end - ref).total_seconds()), init_dt)
                key = (str(slug), valid_date)
                prev = candidates.get(key)
                if prev is not None and prev[0] <= rank:
                    continue
                p10 = _finite_or_none(rec.get("our_p10_24h_in"))
                p90 = _finite_or_none(rec.get("our_p90_24h_in"))
                candidates[key] = (
                    rank,
                    {
                        "region": str(region_id),
                        "valid_date": valid_date,
                        "obs": float(obs),
                        "p10": p50 if p10 is None else float(p10),
                        "p50": float(p50),
                        "p90": p50 if p90 is None else float(p90),
                        "q_lo": snap_q_lo,
                        "q_hi": snap_q_hi,
                        "nbm": _finite_or_none(rec.get("nbm_24h_in")),
                        "nws": _finite_or_none(rec.get("nws_24h_in")),
                    },
                )

    selected = [row for _, row in candidates.values()]
    rows_by_region: dict[str, list[dict[str, Any]]] = {r: [] for r in NA_REGIONS}
    for row in selected:
        rows_by_region[row["region"]].append(row)

    regions_out: list[dict[str, Any]] = []
    regions_promoted = 0
    for region_id, spec in NA_REGIONS.items():
        reg_inv = inventory.regions[region_id]
        reg_rows = rows_by_region[region_id]
        complete_rows = [
            r
            for r in reg_rows
            if r["p50"] is not None
            and r["nbm"] is not None
            and r["nws"] is not None
            and r["obs"] is not None
        ]
        n_pairs = len(complete_rows)
        dates = sorted({r["valid_date"] for r in complete_rows})
        n_days = len(dates)
        snow_dates = {
            r["valid_date"]
            for r in complete_rows
            if r["obs"] >= SNOW_DAY_THRESHOLD_IN
        }
        n_snow_days = len(snow_dates)

        if n_pairs > 0:
            obs_arr = np.asarray([r["obs"] for r in complete_rows], dtype=np.float64)
            p10_arr = np.asarray([r["p10"] for r in complete_rows], dtype=np.float64)
            p50_arr = np.asarray([r["p50"] for r in complete_rows], dtype=np.float64)
            p90_arr = np.asarray([r["p90"] for r in complete_rows], dtype=np.float64)
            diff = p50_arr - obs_arr
            our_mae = _finite_or_none(float(np.mean(np.abs(diff))), digits=4)
            our_rmse = _finite_or_none(float(np.sqrt(np.mean(diff**2))), digits=4)
            our_bias = _finite_or_none(float(np.mean(diff)), digits=4)
            q_lo_arr = np.asarray([r["q_lo"] for r in complete_rows], dtype=np.float64)
            q_hi_arr = np.asarray([r["q_hi"] for r in complete_rows], dtype=np.float64)
            crps = _pinball_crps(
                p10_arr, p50_arr, p90_arr, obs_arr, q_lo=q_lo_arr, q_hi=q_hi_arr
            )

            probs_6 = np.asarray(
                [
                    _exceedance_prob_from_quantiles(
                        r["p10"],
                        r["p50"],
                        r["p90"],
                        _BSS_THRESHOLD_IN,
                        q_lo=r["q_lo"],
                        q_hi=r["q_hi"],
                    )
                    for r in complete_rows
                ],
                dtype=np.float64,
            )
            obs_bin = (obs_arr >= _BSS_THRESHOLD_IN).astype(np.float64)
            bss_6in = _finite_or_none(brier_skill_score(probs_6, obs_bin), digits=4)

            nbm_mae, nbm_bias = _mae_and_bias(
                [r["nbm"] for r in complete_rows],
                [r["obs"] for r in complete_rows],
            )
            nws_mae, nws_bias = _mae_and_bias(
                [r["nws"] for r in complete_rows],
                [r["obs"] for r in complete_rows],
            )
        else:
            our_mae = our_rmse = our_bias = crps = bss_6in = None
            nbm_mae = nbm_bias = nws_mae = nws_bias = None

        promoted, status, status_reason = evaluate_promotion(
            n_pairs,
            n_days,
            n_snow_days,
            our_mae,
            our_bias,
            nbm_mae,
            nbm_bias,
            nws_mae,
            min_pairs=min_pairs,
            min_days=min_days,
            min_snow_days=min_snow_days,
        )
        if promoted:
            regions_promoted += 1

        regions_out.append(
            {
                "region": region_id,
                "name": spec.name,
                "calibrated": False,
                "promoted": promoted,
                "status": status,
                "status_reason": status_reason,
                "resort_count": reg_inv["resort_count"],
                "station_count": reg_inv["station_count"],
                "networks": reg_inv["networks"],
                "n_pairs": n_pairs,
                "n_days": n_days,
                "n_snow_days": n_snow_days,
                "our_model": {
                    "qsf_mae_in": our_mae,
                    "qsf_rmse_in": our_rmse,
                    "qsf_bias_in": our_bias,
                    "crps_in": crps,
                    "bss_6in": bss_6in,
                },
                "baselines": {
                    "nbm": {"qsf_mae_in": nbm_mae, "qsf_bias_in": nbm_bias},
                    "nws": {"qsf_mae_in": nws_mae, "qsf_bias_in": nws_bias},
                },
                "historical_pilot_oos": pilot_oos.get(region_id),
            }
        )

    gen_ts = (generated_at_utc or datetime.now(tz=timezone.utc)).astimezone(timezone.utc)
    scorecard: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": gen_ts.isoformat(),
        "promotion_criteria": {
            "min_pairs": int(min_pairs),
            "min_days": int(min_days),
            "min_snow_days": int(min_snow_days),
            "must_beat_baselines": ["nbm", "nws"],
        },
        "summary": {
            "total_resorts": inventory.total_resorts,
            "station_backed_resorts": inventory.station_backed_resorts,
            "regions_total": len(NA_REGIONS),
            "regions_promoted": regions_promoted,
            "networks": inventory.networks,
        },
        "regions": regions_out,
    }
    json.dumps(scorecard, allow_nan=False)
    return scorecard


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for archiving CONUS cycles and computing regional scorecards."""
    parser = argparse.ArgumentParser(
        description="Archive CONUS forecast cycles and compute regional verification scorecards."
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument(
        "--cycle-dir",
        type=Path,
        default=None,
        help="CONUS cycle directory containing resorts/*.json to archive before scoring.",
    )
    parser.add_argument("--archive-dir", type=Path, default=None)
    parser.add_argument("--history-dir", type=Path, required=True)
    parser.add_argument("--ski-tracker-forecast", type=Path, default=None)
    parser.add_argument("--pilot-scorecard", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--min-pairs", type=int, default=DEFAULT_MIN_PAIRS)
    parser.add_argument("--min-days", type=int, default=DEFAULT_MIN_DAYS)
    parser.add_argument("--min-snow-days", type=int, default=DEFAULT_MIN_SNOW_DAYS)
    args = parser.parse_args(argv)

    data_dir = args.data_dir or Path(
        os.environ.get("SNOWFALL_DATA_DIR", "snowfall/data")
    )
    archive_dir = args.archive_dir or (data_dir / "na_forecast_archive")
    out_path = args.out or (data_dir / "na_scorecard.json")

    if args.cycle_dir is not None:
        snap_path = archive_na_forecast_snapshot(
            args.cycle_dir,
            archive_dir,
            ski_tracker_forecast_path=args.ski_tracker_forecast,
        )
        logger.info("Archived CONUS cycle to %s", snap_path)

    scorecard = compute_regional_scorecard(
        archive_dir,
        args.history_dir,
        pilot_scorecard_path=args.pilot_scorecard,
        min_pairs=args.min_pairs,
        min_days=args.min_days,
        min_snow_days=args.min_snow_days,
    )
    _atomic_write_json(scorecard, out_path)
    logger.info("Wrote regional scorecard to %s", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
