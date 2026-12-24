"""Regional verification scorecard and automatic promotion gate for NA resorts."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from snowfall.ingest.na_stations import load_na_station_inventory
from snowfall.regions import NA_REGIONS
from snowfall.verify.metrics import brier_skill_score

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "2.0"
DEFAULT_MIN_SAMPLES = 30
BIAS_TOLERANCE_IN = 0.25
_BSS_THRESHOLD_IN = 6.0
_SKIP_PAYLOAD_FILES = frozenset({"manifest.json", "scorecard.json", "index.json"})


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


def _parse_utc_iso(value: str) -> datetime:
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _load_ski_tracker_baselines(
    forecast_path: Path | None,
) -> dict[str, dict[str, float | None]]:
    """Extract ``{slug: {"nws_24h_in": ..., "nbm_24h_in": ...}}`` from forecast.json."""
    out: dict[str, dict[str, float | None]] = {}
    if forecast_path is None or not forecast_path.exists():
        return out
    try:
        raw = json.loads(forecast_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read ski-tracker forecast %s: %s", forecast_path, exc)
        return out
    resorts = raw.get("resorts") if isinstance(raw, Mapping) else None
    if not isinstance(resorts, Mapping):
        return out
    for slug, entry in resorts.items():
        if not isinstance(entry, Mapping):
            continue
        source = str(entry.get("source") or "").lower()
        snow24 = _finite_or_none(entry.get("snow24hIn"))
        nbm24 = _finite_or_none(entry.get("nbm24hIn"))
        nws_val: float | None = None
        nbm_val: float | None = nbm24
        if source in ("nws", "hrdps"):
            nws_val = snow24
        elif source == "nbm":
            nbm_val = snow24 if nbm_val is None else nbm_val
            nws_val = snow24
        out[str(slug)] = {"nws_24h_in": nws_val, "nbm_24h_in": nbm_val}
    return out


def _iter_resort_payloads(payloads_dir: Path) -> list[dict[str, Any]]:
    resorts_dir = payloads_dir / "resorts"
    if resorts_dir.is_dir():
        candidates = sorted(resorts_dir.glob("*.json"))
    else:
        candidates = [
            p
            for p in sorted(payloads_dir.glob("*.json"))
            if p.name not in _SKIP_PAYLOAD_FILES
        ]
    payloads: list[dict[str, Any]] = []
    for path in candidates:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipping unreadable payload %s: %s", path, exc)
            continue
        if isinstance(data, dict) and data.get("resort_slug"):
            payloads.append(data)
    return payloads


def _extract_24h_quantiles(payload: Mapping[str, Any]) -> tuple[float | None, float | None, float | None]:
    elevs = payload.get("elevations")
    if isinstance(elevs, Mapping):
        mid = elevs.get("mid") or elevs.get("base") or elevs.get("summit")
        if isinstance(mid, Mapping):
            totals = mid.get("totals")
            if isinstance(totals, Mapping):
                w24 = totals.get("24h")
                if isinstance(w24, Mapping):
                    return (
                        _finite_or_none(w24.get("p10_in")),
                        _finite_or_none(w24.get("p50_in")),
                        _finite_or_none(w24.get("p90_in")),
                    )
    return (
        _finite_or_none(payload.get("our_p10_24h_in")),
        _finite_or_none(payload.get("our_p50_24h_in")),
        _finite_or_none(payload.get("our_p90_24h_in")),
    )


def archive_na_forecast_snapshot(
    payloads_dir: Path | str,
    archive_dir: Path | str,
    *,
    ski_tracker_forecast_path: Path | str | None = None,
    snapshot_time_utc: datetime | None = None,
) -> Path:
    """Archive a compact timestamped forecast snapshot for future verification."""
    payloads_path = Path(payloads_dir)
    archive_path = Path(archive_dir)
    fc_path = Path(ski_tracker_forecast_path) if ski_tracker_forecast_path else None
    baselines = _load_ski_tracker_baselines(fc_path)

    ts = (snapshot_time_utc or datetime.now(tz=timezone.utc)).astimezone(timezone.utc)
    stamp = ts.strftime("%Y%m%dT%H%M%SZ")
    out_file = archive_path / f"{stamp}.json"

    resorts_out: dict[str, dict[str, Any]] = {}
    for payload in _iter_resort_payloads(payloads_path):
        slug = str(payload["resort_slug"])
        region = str(payload.get("region") or "")
        init_raw = payload.get("init_time_utc")
        if not isinstance(init_raw, str) or not init_raw:
            continue
        try:
            init_dt = _parse_utc_iso(init_raw)
        except ValueError:
            logger.warning("Skipping payload %s with invalid init_time_utc %r", slug, init_raw)
            continue
        valid_date = (init_dt + timedelta(hours=24)).date().isoformat()
        p10, p50, p90 = _extract_24h_quantiles(payload)
        if p50 is None:
            continue
        bl = baselines.get(slug, {})
        payload_nbm = _finite_or_none(payload.get("nbm_24h_in"))
        if payload_nbm is None and isinstance(payload.get("baselines"), Mapping):
            payload_nbm = _finite_or_none(payload["baselines"].get("nbm_24h_in"))
        resorts_out[slug] = {
            "init_time_utc": init_dt.isoformat(),
            "valid_date": valid_date,
            "region": region,
            "our_p10_24h_in": p10,
            "our_p50_24h_in": p50,
            "our_p90_24h_in": p90,
            "nws_24h_in": bl.get("nws_24h_in"),
            "nbm_24h_in": payload_nbm if payload_nbm is not None else bl.get("nbm_24h_in"),
        }

    snapshot = {
        "schema_version": SCHEMA_VERSION,
        "snapshot_time_utc": ts.isoformat(),
        "resort_count": len(resorts_out),
        "resorts": resorts_out,
    }
    _atomic_write_json(snapshot, out_file)
    return out_file


def _pinball_crps(
    p10: np.ndarray, p50: np.ndarray, p90: np.ndarray, obs: np.ndarray
) -> float | None:
    """Quantile-based CRPS approximation using p10/p50/p90 pinball losses."""
    if obs.size == 0:
        return None
    losses = []
    for tau, q in ((0.1, p10), (0.5, p50), (0.9, p90)):
        err = obs - q
        pinball = np.where(err >= 0.0, tau * err, (tau - 1.0) * err)
        losses.append(pinball)
    return _finite_or_none(2.0 * float(np.mean(losses)), digits=4)


def _exceedance_prob_from_quantiles(
    p10: float, p50: float, p90: float, threshold: float
) -> float:
    """Piecewise-linear exceedance probability P(Y >= threshold) from p10/p50/p90."""
    if threshold <= p10:
        return 0.9 if p90 > p10 else (1.0 if p50 >= threshold else 0.0)
    if threshold >= p90:
        return 0.1 if p90 > p10 else (1.0 if p50 >= threshold else 0.0)
    if threshold <= p50:
        if p50 <= p10:
            return 0.5
        cdf = 0.1 + 0.4 * (threshold - p10) / (p50 - p10)
    else:
        if p90 <= p50:
            return 0.5
        cdf = 0.5 + 0.4 * (threshold - p50) / (p90 - p50)
    return float(min(max(1.0 - cdf, 0.0), 1.0))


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
    our_mae: float | None,
    our_bias: float | None,
    nbm_mae: float | None,
    nbm_bias: float | None,
    nws_mae: float | None,
    *,
    min_samples: int = DEFAULT_MIN_SAMPLES,
) -> tuple[bool, str, str]:
    """Return ``(promoted, status, status_reason)`` for a region's verification metrics.

    Promotes ONLY when ``n_pairs >= min_samples``, ``our_mae < nbm_mae`` (if
    available), ``our_mae < nws_mae`` (if available), and
    ``abs(our_bias) <= abs(nbm_bias) + 0.25`` (if available).
    """
    if n_pairs < min_samples:
        return (
            False,
            "collecting_samples",
            f"Need {min_samples} matched forecast/observation pairs (have {n_pairs})",
        )
    if our_mae is None:
        return (
            False,
            "collecting_samples",
            "Missing model MAE for promotion evaluation",
        )

    failures: list[str] = []
    if nbm_mae is not None and not (our_mae < nbm_mae):
        failures.append(f"model MAE {our_mae:.2f} in >= NBM MAE {nbm_mae:.2f} in")
    if nws_mae is not None and not (our_mae < nws_mae):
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
        f"Beats baselines across {n_pairs} matched pairs (MAE {our_mae:.2f} in)",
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
    min_samples: int = DEFAULT_MIN_SAMPLES,
    generated_at_utc: datetime | None = None,
) -> dict[str, Any]:
    """Match archived forecast snapshots against station observations into scorecard v2.0."""
    arch_path = Path(archive_dir)
    hist_path = Path(history_dir)
    pilot_path = Path(pilot_scorecard_path) if pilot_scorecard_path else None

    inventory = load_na_station_inventory(hist_path)
    pilot_oos = _load_pilot_oos_by_region(pilot_path)

    # Deduplicate matches by (slug, valid_date), keeping latest snapshot value.
    matched: dict[tuple[str, str], dict[str, Any]] = {}
    if arch_path.is_dir():
        for snap_path in sorted(arch_path.glob("*.json")):
            try:
                snap = json.loads(snap_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Skipping unreadable snapshot %s: %s", snap_path, exc)
                continue
            resorts_map = snap.get("resorts") if isinstance(snap, Mapping) else None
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
                p10 = _finite_or_none(rec.get("our_p10_24h_in"))
                p90 = _finite_or_none(rec.get("our_p90_24h_in"))
                matched[(str(slug), valid_date)] = {
                    "region": str(region_id),
                    "obs": float(obs),
                    "p10": p50 if p10 is None else float(p10),
                    "p50": float(p50),
                    "p90": p50 if p90 is None else float(p90),
                    "nbm": _finite_or_none(rec.get("nbm_24h_in")),
                    "nws": _finite_or_none(rec.get("nws_24h_in")),
                }

    rows_by_region: dict[str, list[dict[str, Any]]] = {r: [] for r in NA_REGIONS}
    for row in matched.values():
        rows_by_region[row["region"]].append(row)

    regions_out: list[dict[str, Any]] = []
    regions_promoted = 0
    for region_id, spec in NA_REGIONS.items():
        reg_inv = inventory.regions[region_id]
        reg_rows = rows_by_region[region_id]
        n_pairs = len(reg_rows)

        if n_pairs > 0:
            obs_arr = np.asarray([r["obs"] for r in reg_rows], dtype=np.float64)
            p10_arr = np.asarray([r["p10"] for r in reg_rows], dtype=np.float64)
            p50_arr = np.asarray([r["p50"] for r in reg_rows], dtype=np.float64)
            p90_arr = np.asarray([r["p90"] for r in reg_rows], dtype=np.float64)
            diff = p50_arr - obs_arr
            our_mae = _finite_or_none(float(np.mean(np.abs(diff))), digits=4)
            our_rmse = _finite_or_none(float(np.sqrt(np.mean(diff**2))), digits=4)
            our_bias = _finite_or_none(float(np.mean(diff)), digits=4)
            crps = _pinball_crps(p10_arr, p50_arr, p90_arr, obs_arr)

            probs_6 = np.asarray(
                [
                    _exceedance_prob_from_quantiles(
                        r["p10"], r["p50"], r["p90"], _BSS_THRESHOLD_IN
                    )
                    for r in reg_rows
                ],
                dtype=np.float64,
            )
            obs_bin = (obs_arr >= _BSS_THRESHOLD_IN).astype(np.float64)
            bss_6in = _finite_or_none(brier_skill_score(probs_6, obs_bin), digits=4)
        else:
            our_mae = our_rmse = our_bias = crps = bss_6in = None

        nbm_preds = [r["nbm"] for r in reg_rows if r["nbm"] is not None]
        nbm_obs = [r["obs"] for r in reg_rows if r["nbm"] is not None]
        nbm_mae, nbm_bias = _mae_and_bias(nbm_preds, nbm_obs)

        nws_preds = [r["nws"] for r in reg_rows if r["nws"] is not None]
        nws_obs = [r["obs"] for r in reg_rows if r["nws"] is not None]
        nws_mae, nws_bias = _mae_and_bias(nws_preds, nws_obs)

        promoted, status, status_reason = evaluate_promotion(
            n_pairs,
            our_mae,
            our_bias,
            nbm_mae,
            nbm_bias,
            nws_mae,
            min_samples=min_samples,
        )
        if promoted:
            regions_promoted += 1

        regions_out.append(
            {
                "region": region_id,
                "name": spec.name,
                "calibrated": bool(spec.calibrated),
                "promoted": promoted,
                "status": status,
                "status_reason": status_reason,
                "resort_count": reg_inv["resort_count"],
                "station_count": reg_inv["station_count"],
                "networks": reg_inv["networks"],
                "n_pairs": n_pairs,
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
            "min_samples": int(min_samples),
            "must_beat_baselines": ["nbm", "nws"],
            "primary_metric": "qsf_mae_in",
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
    """CLI entrypoint for archiving snapshots and computing regional scorecards."""
    parser = argparse.ArgumentParser(
        description="Archive NA forecast snapshots and compute regional verification scorecards."
    )
    parser.add_argument("--payloads-dir", type=Path, default=None)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--history-dir", type=Path, required=True)
    parser.add_argument("--ski-tracker-forecast", type=Path, default=None)
    parser.add_argument("--pilot-scorecard", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-samples", type=int, default=DEFAULT_MIN_SAMPLES)
    args = parser.parse_args(argv)

    if args.payloads_dir is not None:
        snap_path = archive_na_forecast_snapshot(
            args.payloads_dir,
            args.archive_dir,
            ski_tracker_forecast_path=args.ski_tracker_forecast,
        )
        logger.info("Archived forecast snapshot to %s", snap_path)

    scorecard = compute_regional_scorecard(
        args.archive_dir,
        args.history_dir,
        pilot_scorecard_path=args.pilot_scorecard,
        min_samples=args.min_samples,
    )
    _atomic_write_json(scorecard, args.out)
    logger.info("Wrote regional scorecard to %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
