"""Compact, schema-validated JSON payload and public verification scorecard generators."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from snowfall.catalog import PilotResort
from snowfall.ensemble.elevation import (
    EXCEEDANCE_THRESHOLDS_IN,
    FT_TO_M,
    downscale_elevation_profile,
)
from snowfall.verify.metrics import INCHES_TO_MM

SCHEMA_VERSION = "1.0"
SUMMARY_WINDOWS_H: tuple[tuple[str, int], ...] = (
    ("24h", 24),
    ("72h", 72),
    ("7d", 168),
    ("15d", 360),
)


def _finite_or_none(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return None if not math.isfinite(f) else round(f, 4)


def build_resort_payload(
    resort: PilotResort,
    stitched_df: pd.DataFrame,
    *,
    init_time_utc: pd.Timestamp | str,
    model_mix_weights: Mapping[str, float],
    feed_ages_hours: Mapping[str, float],
    max_staleness_hours: float = 12.0,
    generated_at_utc: pd.Timestamp | str | None = None,
    calibration_applied: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Build a compact, schema-validated per-resort 0-15d JSON payload for R2/KV serving."""
    init_ts = pd.to_datetime(init_time_utc, utc=True)
    gen_ts = (
        pd.Timestamp.now(tz="UTC")
        if generated_at_utc is None
        else pd.to_datetime(generated_at_utc, utc=True)
    )

    df = stitched_df[stitched_df["resort_slug"] == resort.slug].copy()
    if df.empty:
        raise ValueError(f"No stitched forecast rows found for resort {resort.slug!r}")
    df["valid_end_utc"] = pd.to_datetime(df["valid_end_utc"], utc=True)
    df = df.sort_values(["lead_hours", "member_id"])

    ref_elev_m = resort.mid_ft * FT_TO_M
    member_ids = sorted(int(m) for m in df["member_id"].unique())
    n_members = len(member_ids)

    # Track per-member cumulative snowfall per elevation band for window summaries
    cum_band_mm: dict[str, dict[int, np.ndarray]] = {
        band: {w_h: np.zeros(n_members, dtype=np.float64) for _, w_h in SUMMARY_WINDOWS_H}
        for band in ("base", "mid", "summit")
    }

    timeline: list[dict[str, Any]] = []
    for lh, grp in df.groupby("lead_hours", sort=True):
        lh_int = int(lh)
        grp_sorted = grp.set_index("member_id").reindex(member_ids)
        snow_m = np.nan_to_num(grp_sorted["snowfall_mm"].to_numpy(dtype=np.float64), nan=0.0)
        qpf_m = np.nan_to_num(grp_sorted["qpf_mm"].to_numpy(dtype=np.float64), nan=0.0)
        slr_m = np.nan_to_num(grp_sorted["slr"].to_numpy(dtype=np.float64), nan=10.0)
        tw_ref = float(np.nanmedian(grp_sorted["tw2m_c"].to_numpy(dtype=np.float64)))
        sl_m = float(np.nanmedian(grp_sorted["snow_level_m"].to_numpy(dtype=np.float64)))
        gust_mps = float(np.nanmedian(grp_sorted["wind_gust_mps"].to_numpy(dtype=np.float64)))

        prof = downscale_elevation_profile(
            resort,
            snow_m,
            qpf_m,
            slr_m,
            tw_ref_c=tw_ref,
            ref_elev_m=ref_elev_m,
            snow_level_m=sl_m,
            wind_gust_mps=gust_mps,
        )

        # Accumulate band totals per member (scaling member vector by band p50 ratio)
        raw_p50 = max(float(np.percentile(snow_m, 50)), 1e-6)
        for band in ("base", "mid", "summit"):
            b_p50 = prof["bands"][band]["p50_mm"]
            if np.any(snow_m > 0.0) and raw_p50 > 1e-6:
                band_vec = snow_m * (b_p50 / raw_p50)
            else:
                band_vec = np.full(n_members, b_p50, dtype=np.float64)
            for _, w_h in SUMMARY_WINDOWS_H:
                if lh_int <= w_h:
                    cum_band_mm[band][w_h] += band_vec

        valid_end_iso = pd.to_datetime(grp["valid_end_utc"].iloc[0], utc=True).isoformat()
        timeline.append(
            {
                "valid_end_utc": valid_end_iso,
                "lead_hours": lh_int,
                "snow_level_ft": int(round(prof["snow_level_ft"])),
                "slr": prof["bands"]["mid"]["expected_slr"],
                "precip_type": prof["bands"]["mid"]["precip_type"],
                "rime_risk": prof["bands"]["summit"]["rime_risk"],
                "wind_gust_mph": prof["bands"]["summit"]["wind_gust_mph"],
                "wind_hold_risk": prof["bands"]["summit"]["wind_hold_risk"],
                "base": {
                    "p10_in": prof["bands"]["base"]["p10_in"],
                    "p50_in": prof["bands"]["base"]["p50_in"],
                    "p90_in": prof["bands"]["base"]["p90_in"],
                    "precip_type": prof["bands"]["base"]["precip_type"],
                },
                "mid": {
                    "p10_in": prof["bands"]["mid"]["p10_in"],
                    "p50_in": prof["bands"]["mid"]["p50_in"],
                    "p90_in": prof["bands"]["mid"]["p90_in"],
                    "precip_type": prof["bands"]["mid"]["precip_type"],
                },
                "summit": {
                    "p10_in": prof["bands"]["summit"]["p10_in"],
                    "p50_in": prof["bands"]["summit"]["p50_in"],
                    "p90_in": prof["bands"]["summit"]["p90_in"],
                    "precip_type": prof["bands"]["summit"]["precip_type"],
                },
            }
        )

    elevations_summary: dict[str, Any] = {}
    band_elevs = {
        "base": round(resort.base_ft, 1),
        "mid": round(resort.mid_ft, 1),
        "summit": round(resort.summit_ft, 1),
    }
    for band in ("base", "mid", "summit"):
        windows: dict[str, Any] = {}
        for label, w_h in SUMMARY_WINDOWS_H:
            vec = cum_band_mm[band][w_h]
            p10, p50, p90 = (
                float(np.percentile(vec, 10)),
                float(np.percentile(vec, 50)),
                float(np.percentile(vec, 90)),
            )
            windows[label] = {
                "p10_in": round(p10 / INCHES_TO_MM, 2),
                "p50_in": round(p50 / INCHES_TO_MM, 2),
                "p90_in": round(p90 / INCHES_TO_MM, 2),
                **{
                    f"prob_{thr}in": round(
                        float(np.mean(vec >= thr * INCHES_TO_MM)), 4
                    )
                    for thr in EXCEEDANCE_THRESHOLDS_IN
                },
            }
        elevations_summary[band] = {
            "elevation_ft": band_elevs[band],
            "totals": windows,
        }

    stale_feeds = sorted(
        feed for feed, age in feed_ages_hours.items() if float(age) > max_staleness_hours
    )
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "resort_slug": resort.slug,
        "name": resort.name,
        "region": resort.region,
        "init_time_utc": init_ts.isoformat(),
        "generated_at_utc": gen_ts.isoformat(),
        "metadata": {
            "model_mix_weights": {k: round(float(v), 4) for k, v in model_mix_weights.items()},
            "feed_ages_hours": {k: round(float(v), 2) for k, v in feed_ages_hours.items()},
            "stale_feeds": stale_feeds,
            "degraded": len(stale_feeds) > 0,
            "n_members": n_members,
            "calibration_applied": dict(
                calibration_applied or {"phase2_ml": False, "phase3_emos": False}
            ),
        },
        "elevations": elevations_summary,
        "timeline": timeline,
    }
    validate_resort_payload(payload)
    return payload


def validate_resort_payload(payload: Mapping[str, Any]) -> None:
    """Validate schema invariants, monotonic P10<=P50<=P90, and JSON-finite values."""
    required_top = (
        "schema_version",
        "resort_slug",
        "name",
        "region",
        "init_time_utc",
        "generated_at_utc",
        "metadata",
        "elevations",
        "timeline",
    )
    for key in required_top:
        if key not in payload:
            raise ValueError(f"Resort payload missing required key {key!r}")

    elevations = payload["elevations"]
    for band in ("base", "mid", "summit"):
        if band not in elevations:
            raise ValueError(f"Resort payload missing elevation band {band!r}")
        totals = elevations[band].get("totals") or {}
        for label, _ in SUMMARY_WINDOWS_H:
            if label not in totals:
                raise ValueError(f"Missing summary window {label!r} for band {band!r}")
            w = totals[label]
            p10, p50, p90 = float(w["p10_in"]), float(w["p50_in"]), float(w["p90_in"])
            if not (0.0 <= p10 <= p50 + 1e-6 and p50 <= p90 + 1e-6):
                raise ValueError(
                    f"Non-monotonic quantiles for {band}/{label}: ({p10}, {p50}, {p90})"
                )
            for thr in EXCEEDANCE_THRESHOLDS_IN:
                prob = float(w[f"prob_{thr}in"])
                if not (0.0 <= prob <= 1.0):
                    raise ValueError(f"Invalid exceedance probability {prob} for {band}/{label}")

    if not payload["timeline"]:
        raise ValueError("Resort payload timeline must be non-empty")

    # Ensure strict JSON serialization with allow_nan=False
    json.dumps(payload, allow_nan=False)


def build_public_scorecard_payload(
    scorecard_df: pd.DataFrame,
    *,
    generated_at_utc: pd.Timestamp | str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Build compact public verification scorecard JSON comparing our model vs NWS/NBM."""
    gen_ts = (
        pd.Timestamp.now(tz="UTC")
        if generated_at_utc is None
        else pd.to_datetime(generated_at_utc, utc=True)
    )
    rows: list[dict[str, Any]] = []
    if not scorecard_df.empty:
        for _, r in scorecard_df.iterrows():
            entry: dict[str, Any] = {}
            for col in scorecard_df.columns:
                val = r[col]
                if isinstance(val, (str, bool)):
                    entry[col] = val
                elif isinstance(val, (int, np.integer)):
                    entry[col] = int(val)
                else:
                    entry[col] = _finite_or_none(val)
            rows.append(entry)
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": gen_ts.isoformat(),
        "notes": notes or "Out-of-sample verification across Wasatch (UT) and Green Mountains (VT).",
        "rows": rows,
    }
    json.dumps(payload, allow_nan=False)
    return payload


def _atomic_write_json(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def write_payload_bundle(
    out_dir: Path | str,
    resort_payloads: Mapping[str, Mapping[str, Any]],
    scorecard_payload: Mapping[str, Any],
) -> list[Path]:
    """Atomically write compact per-resort JSON payloads, an index manifest, and scorecard."""
    root = Path(out_dir)
    resorts_dir = root / "resorts"
    written: list[Path] = []

    for slug, payload in sorted(resort_payloads.items()):
        validate_resort_payload(payload)
        p = resorts_dir / f"{slug}.json"
        _atomic_write_json(payload, p)
        written.append(p)

    scorecard_path = root / "scorecard.json"
    _atomic_write_json(scorecard_payload, scorecard_path)
    written.append(scorecard_path)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": scorecard_payload["generated_at_utc"],
        "resorts": sorted(resort_payloads.keys()),
        "degraded_resorts": sorted(
            slug for slug, p in resort_payloads.items() if p["metadata"]["degraded"]
        ),
    }
    manifest_path = root / "manifest.json"
    _atomic_write_json(manifest, manifest_path)
    written.append(manifest_path)
    return written
