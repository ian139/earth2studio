"""Shadow-mode operational payload archiving and live verification scorecard refresh."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from snowfall.catalog import PilotCatalog, PilotResort
from snowfall.ensemble.elevation import FT_TO_M, downscale_elevation_profile
from snowfall.serve.payload import build_public_scorecard_payload
from snowfall.store import (
    GroundTruthStore,
    compute_water_year,
    derive_daily_snow_events,
)
from snowfall.verify.harness import VerificationHarness
from snowfall.verify.metrics import INCHES_TO_MM

SHADOW_WINDOWS: tuple[tuple[str, int], ...] = (
    ("24h", 24),
    ("72h", 72),
    ("7d", 168),
)

FORECAST_COLUMNS: tuple[str, ...] = (
    "init_time_utc",
    "valid_end_utc",
    "lead_hours",
    "resort_slug",
    "region",
    "source",
    "snowfall_mm",
    "qpf_mm",
    "slr",
    "member_id",
)

TRUTH_COLUMNS: tuple[str, ...] = (
    "resort_slug",
    "region",
    "station_id",
    "obs_time_utc",
    "window_hours",
    "water_year",
    "qpf_mm",
    "qsf_mm",
    "slr",
    "slr_qc_passed",
)

_VALID_BANDS = ("base", "mid", "summit")


def save_forecast_inputs(
    snapshot: Path, trajectories: pd.DataFrame, inputs: dict[str, Any]
) -> None:
    """Persist private payload inputs and actual elevation-adjusted member paths."""
    df = trajectories.copy().reset_index(drop=True)
    for slug, resort_rows in df.groupby("resort_slug"):
        meta = inputs["resorts"][slug]
        resort = PilotResort(**meta["resort"])
        for _, step in resort_rows.groupby("lead_hours"):
            profile = downscale_elevation_profile(
                resort, step.snowfall_mm.to_numpy(), step.qpf_mm.to_numpy(),
                step.slr.fillna(10.0).to_numpy(), tw_ref_c=float(step.tw2m_c.median()),
                ref_elev_m=resort.mid_ft * FT_TO_M, snow_level_m=float(step.snow_level_m.median()),
                wind_gust_mps=float(step.wind_gust_mps.median()),
            )
            for band, snow in profile["band_member_snow_in"].items():
                df.loc[step.index, f"{band}_snowfall_mm"] = snow * INCHES_TO_MM
        cal = meta["calibration_applied"]
        df.loc[resort_rows.index, "calibration_status"] = (
            "rejected" if cal.get("reason") else
            "+".join(k for k in ("phase2_ml", "phase3_emos") if cal[k]) or "uncalibrated"
        )
    _atomic_write_parquet(df, snapshot / "shadow_trajectories.parquet")
    _atomic_write_json(inputs, snapshot / "forecast_inputs.json")


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_parquet(tmp_path, index=False, engine="pyarrow")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, allow_nan=False, indent=2)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(text + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _to_utc_ns(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True).dt.as_unit("ns")


def archive_payload_snapshot(payloads_dir: Path, archive_dir: Path) -> Path | None:
    """Copy `resorts/*.json` and `manifest.json` into `<archive_dir>/<init_time_compact>/`.

    Idempotent: if the target snapshot directory already contains the archived resort
    payloads (and manifest when present), returns the existing path without rewriting.
    Returns `None` if `payloads_dir` has no resort JSON payloads.
    """
    src_root = Path(payloads_dir)
    dst_root = Path(archive_dir)
    resorts_dir = src_root / "resorts"
    if not resorts_dir.is_dir():
        return None

    resort_files = sorted(resorts_dir.glob("*.json"))
    if not resort_files:
        return None

    init_ts: pd.Timestamp | None = None
    for rf in resort_files:
        data = json.loads(rf.read_text(encoding="utf-8"))
        raw_init = data.get("init_time_utc")
        if raw_init is not None:
            init_ts = pd.to_datetime(raw_init, utc=True)
            break

    manifest_src = src_root / "manifest.json"
    if init_ts is None and manifest_src.is_file():
        manifest_data = json.loads(manifest_src.read_text(encoding="utf-8"))
        raw_gen = manifest_data.get("generated_at_utc")
        if raw_gen is not None:
            init_ts = pd.to_datetime(raw_gen, utc=True)

    if init_ts is None:
        return None

    init_time_compact = init_ts.strftime("%Y%m%dT%H%M%SZ")
    snap_dir = dst_root / init_time_compact
    snap_resorts_dir = snap_dir / "resorts"

    manifest_dst = snap_dir / "manifest.json"
    already_archived = (
        snap_resorts_dir.is_dir()
        and all((snap_resorts_dir / rf.name).is_file() for rf in resort_files)
        and (not manifest_src.is_file() or manifest_dst.is_file())
    )
    if already_archived:
        return snap_dir

    snap_resorts_dir.mkdir(parents=True, exist_ok=True)
    for rf in resort_files:
        dst_file = snap_resorts_dir / rf.name
        if not dst_file.is_file():
            shutil.copy2(rf, dst_file)

    if manifest_src.is_file() and not manifest_dst.is_file():
        shutil.copy2(manifest_src, manifest_dst)

    return snap_dir


def _empty_forecasts_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "init_time_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            "valid_end_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            "lead_hours": pd.Series(dtype="int32"),
            "resort_slug": pd.Series(dtype="object"),
            "region": pd.Series(dtype="object"),
            "source": pd.Series(dtype="object"),
            "snowfall_mm": pd.Series(dtype="float64"),
            "qpf_mm": pd.Series(dtype="float64"),
            "slr": pd.Series(dtype="float64"),
            "member_id": pd.Series(dtype="int32"),
        }
    )


def load_archived_payload_forecasts(
    archive_or_payloads_dir: Path,
    *,
    band: str = "mid",
) -> pd.DataFrame:
    """Sum complete, observed member paths only; display-only archives are unscorable."""
    if band not in _VALID_BANDS:
        raise ValueError(f"Unsupported elevation band {band!r}")
    root = Path(archive_or_payloads_dir)
    name = "shadow_trajectories.parquet"
    files = [root / name] if (root / name).is_file() else sorted(root.glob(f"*/{name}"))
    parts = []
    keys = ["init_time_utc", "resort_slug", "region", "member_id", "calibration_status"]
    for path in files:
        df = pd.read_parquet(path)
        df["snowfall_mm"] = df[f"{band}_snowfall_mm"]
        expected_end = df.init_time_utc + pd.to_timedelta(df.lead_hours, unit="h")
        df = df[
            df.valid_end_utc.eq(expected_end) & df.lead_hours.gt(0) & df.lead_hours.mod(6).eq(0)
            & df.valid_start_utc.eq(expected_end - pd.Timedelta(hours=6))
        ]
        for _, hours in SHADOW_WINDOWS:
            groups = df[df.lead_hours <= hours].groupby(keys)
            totals = groups[["snowfall_mm", "qpf_mm"]].sum(min_count=hours // 6)
            complete = groups.lead_hours.nunique().eq(hours // 6) & groups.size().eq(hours // 6)
            totals = totals[complete].dropna().reset_index()
            if totals.empty:
                continue
            totals["lead_hours"] = hours
            totals["valid_end_utc"] = totals.init_time_utc + pd.Timedelta(hours=hours)
            totals["source"] = "snowfall_live"
            totals["slr"] = totals.snowfall_mm / totals.qpf_mm.where(totals.qpf_mm > 0)
            parts.append(totals[[*FORECAST_COLUMNS, "calibration_status"]])
    if not parts:
        return _empty_forecasts_df()
    return pd.concat(parts, ignore_index=True).drop_duplicates(
        ["init_time_utc", "resort_slug", "lead_hours", "member_id"], keep="last"
    )


def _empty_truth_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "resort_slug": pd.Series(dtype="object"),
            "region": pd.Series(dtype="object"),
            "station_id": pd.Series(dtype="object"),
            "obs_time_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            "window_hours": pd.Series(dtype="int32"),
            "water_year": pd.Series(dtype="int32"),
            "qpf_mm": pd.Series(dtype="float64"),
            "qsf_mm": pd.Series(dtype="float64"),
            "slr": pd.Series(dtype="float64"),
            "slr_qc_passed": pd.Series(dtype="bool"),
        }
    )


def build_resort_truth_from_store(
    store: GroundTruthStore,
    catalog: PilotCatalog,
    *,
    window_hours: tuple[int, ...] = (24, 72, 168),
) -> pd.DataFrame:
    """Build rolling 24h / 72h / 168h observed resort truth from daily station observations.

    Derives daily snow events via `derive_daily_snow_events`, maps each pilot resort to
    its `primary_station_id`, and computes complete-window rolling sums of `qsf_mm` and
    `qpf_mm` aligned on `obs_time_utc` (window end).
    """
    obs_daily = store.read_observations("daily", qc_only=True)
    if obs_daily.empty:
        return _empty_truth_df()

    events = derive_daily_snow_events(obs_daily)
    if events.empty:
        return _empty_truth_df()

    events["obs_time_utc"] = _to_utc_ns(events["obs_time_utc"])
    station_groups = {
        str(sid): grp.drop_duplicates(subset=["obs_time_utc"], keep="last")
        .sort_values("obs_time_utc", kind="mergesort")
        .set_index("obs_time_utc")
        for sid, grp in events.groupby("station_id", sort=False)
    }

    parts: list[pd.DataFrame] = []
    for resort in catalog.resorts:
        sid = resort.primary_station_id
        if not sid or sid not in station_groups:
            continue
        s_df = station_groups[sid]
        if s_df.empty:
            continue

        full_idx = pd.date_range(
            start=s_df.index.min(),
            end=s_df.index.max(),
            freq="1D",
            tz="UTC",
        ).as_unit("ns")
        qsf_series = s_df["qsf_mm"].reindex(full_idx)
        qpf_series = s_df["qpf_mm"].reindex(full_idx)

        for w_h in window_hours:
            n_days = max(1, int(round(int(w_h) / 24)))
            qsf_roll = qsf_series.rolling(window=n_days, min_periods=n_days).sum()
            qpf_roll = qpf_series.rolling(window=n_days, min_periods=n_days).sum()

            valid_mask = qsf_roll.notna() | qpf_roll.notna()
            if not valid_mask.any():
                continue

            times = full_idx[valid_mask]
            qsf_vals = qsf_roll.loc[valid_mask].to_numpy(dtype=np.float64)
            qpf_vals = qpf_roll.loc[valid_mask].to_numpy(dtype=np.float64)

            valid_slr = (qpf_vals >= 2.54) & (qsf_vals > 0.0) & np.isfinite(qpf_vals) & np.isfinite(qsf_vals)
            slr_vals = np.full(len(times), np.nan, dtype=np.float64)
            slr_vals[valid_slr] = qsf_vals[valid_slr] / qpf_vals[valid_slr]
            slr_qc = valid_slr & (slr_vals >= 1.0) & (slr_vals <= 50.0)

            parts.append(
                pd.DataFrame(
                    {
                        "resort_slug": resort.slug,
                        "region": resort.region,
                        "station_id": sid,
                        "obs_time_utc": times,
                        "window_hours": np.full(len(times), int(w_h), dtype=np.int32),
                        "water_year": compute_water_year(times),
                        "qpf_mm": qpf_vals,
                        "qsf_mm": qsf_vals,
                        "slr": slr_vals,
                        "slr_qc_passed": slr_qc.astype(bool),
                    }
                )
            )

    if not parts:
        return _empty_truth_df()

    out = pd.concat(parts, ignore_index=True)[list(TRUTH_COLUMNS)]
    out["obs_time_utc"] = _to_utc_ns(out["obs_time_utc"])
    return out.sort_values(
        ["resort_slug", "window_hours", "obs_time_utc"], kind="mergesort"
    ).reset_index(drop=True)


def _scorecard_modes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "eval_mode" not in out:
        out["eval_mode"] = "historical_diagnostic"
    # Legacy shadow rows were reconstructed from quantiles, not real members.
    out = out[out.eval_mode.ne("shadow_live") | out.eval_mode.isna()].copy()
    out.loc[out.eval_mode.ne("operational_shadow") | out.eval_mode.isna(), "eval_mode"] = "historical_diagnostic"
    return out


def public_scorecard(df: pd.DataFrame) -> dict[str, Any]:
    payload = build_public_scorecard_payload(
        _scorecard_modes(df), notes="Historical diagnostics are not operational shadow verification."
    )
    for mode in ("historical_diagnostic", "operational_shadow"):
        rows = [row for row in payload["rows"] if row["eval_mode"] == mode]
        for row in rows:
            row["calibration_status"] = row.get("calibration_status") or "unknown"
            if not row.get("n_paired_baseline"):
                row.update(status="insufficient_baseline_coverage", n_paired_baseline=0, skill_vs_nbm=None)
        cases = [r for r in rows if mode == "historical_diagnostic" or r["source"] == "snowfall_live"]
        paired = sum(int(r["n_paired_baseline"]) for r in cases)
        payload[mode] = {
            "rows": rows, "n": sum(int(r.get("n") or 0) for r in cases),
            "n_paired_baseline": paired,
            "baseline_status": "paired" if paired else "insufficient_baseline_coverage",
            "calibration_status": sorted({r["calibration_status"] for r in cases}),
        }
    # Legacy readers consume only rows; never present diagnostics as operational scores.
    payload["rows"] = payload["operational_shadow"]["rows"]
    return payload


def run_shadow_verification(
    store: GroundTruthStore,
    catalog: PilotCatalog,
    *,
    payloads_dir: Path,
    archive_dir: Path | None = None,
    scorecard_parquet: Path | None = None,
    scorecard_json: Path | None = None,
) -> pd.DataFrame:
    """Verify actual members and eligible baselines against identical observation intervals."""
    payloads_path = Path(payloads_dir)
    if archive_dir is not None:
        archive_path = Path(archive_dir)
        archive_payload_snapshot(payloads_path, archive_path)
        live_df = load_archived_payload_forecasts(archive_path)
    else:
        live_df = load_archived_payload_forecasts(payloads_path)

    shadow_df = pd.DataFrame()
    if not live_df.empty:
        live_df["window_hours"] = live_df.lead_hours
        live_df["forecast_cutoff_utc"] = live_df.init_time_utc
        keys = ["resort_slug", "valid_end_utc", "window_hours"]
        baselines = store.read_baselines()
        if not baselines.empty:
            baselines = baselines.merge(live_df[keys + ["forecast_cutoff_utc"]].drop_duplicates(), on=keys)
            baselines = baselines[baselines.init_time_utc <= baselines.forecast_cutoff_utc]
            groups = baselines.groupby([*keys, "source"])
            baselines = baselines[baselines.init_time_utc == groups.init_time_utc.transform("max")].copy()
            baselines["calibration_status"] = "baseline"
        forecasts = pd.concat([live_df, baselines], ignore_index=True) if not baselines.empty else live_df
        shadow_df = VerificationHarness().score(
            forecasts, build_resort_truth_from_store(store, catalog),
            group_by=("source", "region", "window_hours", "calibration_status"),
        )
        if not shadow_df.empty:
            shadow_df["eval_mode"] = "operational_shadow"

    sc_parquet_path = (
        Path(scorecard_parquet) if scorecard_parquet is not None else (store.root / "scorecard.parquet")
    )
    sc_json_path = (
        Path(scorecard_json) if scorecard_json is not None else (payloads_path / "scorecard.json")
    )

    hist_df = pd.DataFrame()
    if sc_parquet_path.is_file():
        existing_df = _scorecard_modes(pd.read_parquet(sc_parquet_path, engine="pyarrow"))
        hist_df = existing_df[existing_df.eval_mode == "historical_diagnostic"]

    if not hist_df.empty and not shadow_df.empty:
        combined = pd.concat([hist_df, shadow_df], ignore_index=True)
    elif not hist_df.empty:
        combined = hist_df.reset_index(drop=True)
    elif not shadow_df.empty:
        combined = shadow_df.reset_index(drop=True)
    else:
        combined = pd.DataFrame(columns=["source", "region", "eval_mode", "n"])

    _atomic_write_parquet(combined, sc_parquet_path)

    _atomic_write_json(public_scorecard(combined), sc_json_path)

    return combined
