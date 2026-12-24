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

from snowfall.catalog import PilotCatalog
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

_N_QUANTILE_MEMBERS = 21
_QUANTILE_GRID = np.linspace(0.0, 1.0, _N_QUANTILE_MEMBERS, dtype=np.float64)
_VALID_BANDS = frozenset(("base", "mid", "summit"))


def _expand_quantiles_to_members_mm(
    p10_in: float,
    p50_in: float,
    p90_in: float,
) -> np.ndarray:
    """Expand `(p10_in, p50_in, p90_in)` into a monotonic 21-member ensemble in mm.

    Uses piecewise-linear interpolation on `u in [0, 1]` (step 0.05) so that indices
    2, 10, and 18 reproduce `p10`, `p50`, and `p90` exactly, with lower tail clipped
    at zero.
    """
    p10 = max(0.0, float(p10_in)) * INCHES_TO_MM
    p50 = max(p10, float(p50_in) * INCHES_TO_MM)
    p90 = max(p50, float(p90_in) * INCHES_TO_MM)

    slope_lo = (p50 - p10) / 0.40
    slope_hi = (p90 - p50) / 0.40

    u = _QUANTILE_GRID
    members = np.where(
        u <= 0.50,
        p10 + (u - 0.10) * slope_lo,
        p50 + (u - 0.50) * slope_hi,
    )
    return np.maximum(0.0, members)


def _extract_window_slr(payload: dict[str, Any], window_hours: int) -> float:
    """Return mean positive finite SLR from payload timeline steps within `window_hours`."""
    timeline = payload.get("timeline")
    if not isinstance(timeline, list) or not timeline:
        return float("nan")
    vals: list[float] = []
    for step in timeline:
        if not isinstance(step, dict):
            continue
        lh = step.get("lead_hours")
        slr = step.get("slr")
        if lh is None or slr is None:
            continue
        try:
            lh_f = float(lh)
            slr_f = float(slr)
        except (TypeError, ValueError):
            continue
        if lh_f <= float(window_hours) and np.isfinite(slr_f) and slr_f > 0.0:
            vals.append(slr_f)
    if not vals:
        return float("nan")
    return float(np.mean(vals))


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
    """Load resort JSON payloads into canonical `VerificationHarness` forecast schema.

    Supports both a single payload directory (`<dir>/resorts/*.json`) and a multi-snapshot
    archive directory (`<dir>/*/resorts/*.json`). Expands `(p10_in, p50_in, p90_in)` for
    each `24h` / `72h` / `7d` total window into a 21-member quantile ensemble in mm.
    """
    if band not in _VALID_BANDS:
        raise ValueError(f"Unsupported elevation band {band!r}; expected one of {sorted(_VALID_BANDS)}")

    root = Path(archive_or_payloads_dir)
    if not root.exists():
        return _empty_forecasts_df()

    seen: set[Path] = set()
    json_files: list[Path] = []
    candidates = list((root / "resorts").glob("*.json")) if (root / "resorts").is_dir() else []
    candidates.extend(root.glob("*/resorts/*.json"))
    for p in sorted(candidates):
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            json_files.append(p)

    if not json_files:
        return _empty_forecasts_df()

    records: list[dict[str, Any]] = []
    for jf in json_files:
        payload = json.loads(jf.read_text(encoding="utf-8"))
        init_ts = pd.to_datetime(payload["init_time_utc"], utc=True)
        resort_slug = str(payload["resort_slug"])
        region = str(payload["region"])
        totals = payload.get("elevations", {}).get(band, {}).get("totals", {})

        for label, window_h in SHADOW_WINDOWS:
            w = totals.get(label)
            if not isinstance(w, dict):
                continue
            members_mm = _expand_quantiles_to_members_mm(
                w["p10_in"],
                w["p50_in"],
                w["p90_in"],
            )
            valid_end = init_ts + pd.Timedelta(hours=window_h)
            slr = _extract_window_slr(payload, window_h)
            has_slr = np.isfinite(slr) and slr > 0.0

            for member_id, qsf_mm in enumerate(members_mm):
                qsf_val = float(qsf_mm)
                qpf_val = qsf_val / slr if has_slr else float("nan")
                records.append(
                    {
                        "init_time_utc": init_ts,
                        "valid_end_utc": valid_end,
                        "lead_hours": window_h,
                        "resort_slug": resort_slug,
                        "region": region,
                        "source": "snowfall_live",
                        "snowfall_mm": qsf_val,
                        "qpf_mm": qpf_val,
                        "slr": slr,
                        "member_id": member_id,
                    }
                )

    if not records:
        return _empty_forecasts_df()

    df = pd.DataFrame.from_records(records, columns=list(FORECAST_COLUMNS))
    df["init_time_utc"] = _to_utc_ns(df["init_time_utc"])
    df["valid_end_utc"] = _to_utc_ns(df["valid_end_utc"])
    df["lead_hours"] = df["lead_hours"].astype("int32")
    df["member_id"] = df["member_id"].astype("int32")
    df["snowfall_mm"] = df["snowfall_mm"].astype("float64")
    df["qpf_mm"] = df["qpf_mm"].astype("float64")
    df["slr"] = df["slr"].astype("float64")

    df = (
        df.drop_duplicates(
            subset=["init_time_utc", "valid_end_utc", "lead_hours", "resort_slug", "member_id"],
            keep="last",
        )
        .sort_values(
            ["init_time_utc", "resort_slug", "lead_hours", "member_id"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )
    return df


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


def _align_forecasts_tolerant(
    fc_df: pd.DataFrame,
    obs_df: pd.DataFrame,
    *,
    tolerance_hours: float = 12.0,
) -> pd.DataFrame:
    """Snap forecast `valid_end_utc` to nearest `obs_time_utc` per resort within tolerance."""
    if fc_df.empty or obs_df.empty:
        return pd.DataFrame(columns=fc_df.columns)

    left = fc_df.copy()
    left["valid_end_utc"] = _to_utc_ns(left["valid_end_utc"])
    left["resort_slug"] = left["resort_slug"].astype(str)
    left = left.sort_values("valid_end_utc", kind="mergesort").reset_index(drop=True)

    right = (
        obs_df[["resort_slug", "obs_time_utc"]]
        .drop_duplicates(subset=["resort_slug", "obs_time_utc"])
        .copy()
    )
    right["obs_time_utc"] = _to_utc_ns(right["obs_time_utc"])
    right["resort_slug"] = right["resort_slug"].astype(str)
    right = right.sort_values("obs_time_utc", kind="mergesort").reset_index(drop=True)

    matched = pd.merge_asof(
        left,
        right,
        left_on="valid_end_utc",
        right_on="obs_time_utc",
        by="resort_slug",
        direction="nearest",
        tolerance=pd.Timedelta(hours=tolerance_hours),
    )
    matched = matched[matched["obs_time_utc"].notna()].copy()
    if matched.empty:
        return pd.DataFrame(columns=fc_df.columns)

    matched["valid_end_utc"] = matched["obs_time_utc"]
    return matched.drop(columns=["obs_time_utc"]).reset_index(drop=True)


def _prepare_baselines_for_shadow(baselines_df: pd.DataFrame) -> pd.DataFrame:
    if baselines_df.empty:
        return pd.DataFrame(columns=[*FORECAST_COLUMNS, "window_hours"])

    df = baselines_df.copy()
    df["init_time_utc"] = _to_utc_ns(df["init_time_utc"])
    df["valid_end_utc"] = _to_utc_ns(df["valid_end_utc"])

    if "window_hours" not in df.columns or df["window_hours"].isna().any():
        inferred = pd.Series(np.nan, index=df.index, dtype="float64")
        if "valid_start_utc" in df.columns:
            vs = _to_utc_ns(df["valid_start_utc"])
            inferred = (df["valid_end_utc"] - vs).dt.total_seconds() / 3600.0
        if "lead_hours" in df.columns:
            inferred = inferred.fillna(pd.to_numeric(df["lead_hours"], errors="coerce"))
        inferred = inferred.fillna(24.0)
        if "window_hours" in df.columns:
            df["window_hours"] = pd.to_numeric(df["window_hours"], errors="coerce").fillna(inferred)
        else:
            df["window_hours"] = inferred
    df["window_hours"] = df["window_hours"].round().astype("int32")

    if "lead_hours" not in df.columns:
        df["lead_hours"] = df["window_hours"]
    else:
        df["lead_hours"] = (
            pd.to_numeric(df["lead_hours"], errors="coerce")
            .fillna(df["window_hours"])
            .round()
            .astype("int32")
        )

    if "member_id" not in df.columns:
        df["member_id"] = -1
    df["member_id"] = pd.to_numeric(df["member_id"], errors="coerce").fillna(-1).astype("int32")

    for col in ("snowfall_mm", "qpf_mm", "slr"):
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    return df[[*FORECAST_COLUMNS, "window_hours"]].reset_index(drop=True)


def run_shadow_verification(
    store: GroundTruthStore,
    catalog: PilotCatalog,
    *,
    payloads_dir: Path,
    archive_dir: Path | None = None,
    scorecard_parquet: Path | None = None,
    scorecard_json: Path | None = None,
) -> pd.DataFrame:
    """Archive live payloads, score overlapping shadow forecasts vs daily obs, and refresh scorecards.

    Combines archived `snowfall_live` payloads with `store.read_baselines()` (NWS/NBM/HRDPS),
    matches forecast `valid_end_utc` within +/-12h of daily observation dates per window
    (24h / 72h / 168h), tags new shadow rows with `eval_mode="shadow_live"`, preserves
    existing `eval_mode="historical_oos"` rows from `scorecard_parquet`, and writes both
    updated `scorecard.parquet` and `scorecard.json`.
    """
    payloads_path = Path(payloads_dir)
    if archive_dir is not None:
        archive_path = Path(archive_dir)
        archive_payload_snapshot(payloads_path, archive_path)
        live_df = load_archived_payload_forecasts(archive_path)
    else:
        live_df = load_archived_payload_forecasts(payloads_path)

    forecast_parts: list[pd.DataFrame] = []
    if not live_df.empty:
        live_with_w = live_df.copy()
        live_with_w["window_hours"] = live_with_w["lead_hours"].astype("int32")
        forecast_parts.append(live_with_w)

    baselines_df = _prepare_baselines_for_shadow(store.read_baselines())
    if not baselines_df.empty:
        forecast_parts.append(baselines_df)

    all_forecasts = (
        pd.concat(forecast_parts, ignore_index=True)
        if forecast_parts
        else pd.DataFrame(columns=[*FORECAST_COLUMNS, "window_hours"])
    )

    window_set = tuple(sorted({int(w) for _, w in SHADOW_WINDOWS} | (
        set(int(w) for w in all_forecasts["window_hours"].dropna().unique())
        if not all_forecasts.empty
        else set()
    )))
    truth_df = build_resort_truth_from_store(store, catalog, window_hours=window_set)

    harness = VerificationHarness()
    shadow_parts: list[pd.DataFrame] = []
    if not all_forecasts.empty and not truth_df.empty:
        for w_h in window_set:
            fc_w = all_forecasts[all_forecasts["window_hours"] == w_h]
            obs_w = truth_df[truth_df["window_hours"] == w_h]
            if fc_w.empty or obs_w.empty:
                continue
            snapped_fc = _align_forecasts_tolerant(fc_w, obs_w, tolerance_hours=12.0)
            if snapped_fc.empty:
                continue
            snapped_fc = snapped_fc.drop_duplicates(
                subset=["source", "init_time_utc", "valid_end_utc", "lead_hours", "resort_slug", "member_id"],
                keep="last",
            )
            sc_w = harness.score(snapped_fc, obs_w, group_by=("source", "region"))
            if not sc_w.empty:
                sc_w["window_hours"] = int(w_h)
                sc_w["eval_mode"] = "shadow_live"
                shadow_parts.append(sc_w)

    shadow_df = pd.concat(shadow_parts, ignore_index=True) if shadow_parts else pd.DataFrame()

    sc_parquet_path = (
        Path(scorecard_parquet) if scorecard_parquet is not None else (store.root / "scorecard.parquet")
    )
    sc_json_path = (
        Path(scorecard_json) if scorecard_json is not None else (payloads_path / "scorecard.json")
    )

    hist_df = pd.DataFrame()
    if sc_parquet_path.is_file():
        existing_df = pd.read_parquet(sc_parquet_path, engine="pyarrow")
        if not existing_df.empty:
            if "eval_mode" not in existing_df.columns:
                existing_df["eval_mode"] = "historical_oos"
            else:
                existing_df["eval_mode"] = existing_df["eval_mode"].fillna("historical_oos")
            hist_df = existing_df[existing_df["eval_mode"] != "shadow_live"].copy()

    if not hist_df.empty and not shadow_df.empty:
        combined = pd.concat([hist_df, shadow_df], ignore_index=True)
    elif not hist_df.empty:
        combined = hist_df.reset_index(drop=True)
    elif not shadow_df.empty:
        combined = shadow_df.reset_index(drop=True)
    else:
        combined = pd.DataFrame(columns=["source", "region", "eval_mode", "n"])

    _atomic_write_parquet(combined, sc_parquet_path)

    scorecard_payload = build_public_scorecard_payload(
        combined,
        notes=(
            "Historical out-of-sample CV (historical_oos) and live shadow-mode verification "
            "(shadow_live) across Wasatch (UT) and Green Mountains (VT)."
        ),
    )
    _atomic_write_json(scorecard_payload, sc_json_path)

    return combined
