"""Issue-time-causal scoring engine and current-production replay for the pilot scoreboard."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from snowfall.backtest.backfill import FORECASTS_DIR
from snowfall.backtest.splits import assign_split
from snowfall.backtest.truth import BACKTEST_DATA_DIR, SNOW_DAY_THRESHOLD_IN, load_truth
from snowfall.catalog import load_pilot_catalog
from snowfall.verify.metrics import fair_crps, storm_block_bootstrap_ci

REPORTS_DIR = Path(
    os.environ.get("SNOWFALL_REPORTS_DIR") or Path(__file__).resolve().parents[1] / "reports"
)
SCORES_CSV = REPORTS_DIR / "scores.csv"
DIAG_JSON = REPORTS_DIR / "diagnostics.json"

LEAD_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("d1-3", 24, 72),
    ("d4-6", 96, 144),
    ("d7-10", 168, 240),
    ("d11-15", 264, 360),
    ("all", 24, 360),
)

# Representative symmetric quantiles used to convert (P10, P50, P90) into a CRPS ensemble
# via piecewise linear normal-equivalent interpolation (deterministic -> 1 member).
_QUANTILE_LEVELS = np.linspace(0.05, 0.95, 19)
_Z_LEVELS = np.array(
    [
        -1.6449, -1.2816, -1.0364, -0.8416, -0.6745, -0.5244, -0.3853, -0.2533, -0.1257,
        0.0,
        0.1257, 0.2533, 0.3853, 0.5244, 0.6745, 0.8416, 1.0364, 1.2816, 1.6449,
    ],
    dtype=np.float64,
)
_Z_90 = 1.28155

SCORE_COLUMNS: tuple[str, ...] = (
    "experiment_id",
    "timestamp_utc",
    "commit",
    "split",
    "region",
    "lead_bucket",
    "model",
    "n_pairs",
    "n_snow_days",
    "crps_in",
    "crps_skill_vs_nbm",
    "crps_skill_ci_lo",
    "crps_skill_ci_hi",
    "mae_in",
    "rmse_in",
    "bias_in",
    "snow_day_mae_in",
    "snow_day_bias_in",
    "bss_6in",
    "bss_12in",
    "coverage_80",
    "pit_mean",
    "pit_std",
)


def git_short_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(Path(__file__).parent), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _assign_lead_bucket(lead_hours: pd.Series) -> pd.Series:
    lh = lead_hours.to_numpy(dtype=np.int32)
    out = np.full(len(lh), "other", dtype=object)
    for name, lo, hi in LEAD_BUCKETS:
        if name == "all":
            continue
        out[(lh >= lo) & (lh <= hi)] = name
    return pd.Series(out, index=lead_hours.index, name="lead_bucket")


def _quantiles_to_members(
    p10: np.ndarray, p50: np.ndarray, p90: np.ndarray
) -> np.ndarray:
    """Expand (P10, P50, P90) triplets to 19 pseudo-members clamped >= 0."""
    # Asymmetric split-normal around P50 matching P10 and P90 exactly.
    sig_lo = np.maximum(0.0, (p50 - p10) / _Z_90)
    sig_hi = np.maximum(0.0, (p90 - p50) / _Z_90)
    z = _Z_LEVELS[None, :]
    m = np.where(z < 0, p50[:, None] + sig_lo[:, None] * z, p50[:, None] + sig_hi[:, None] * z)
    return np.maximum(0.0, m)


def _compute_crps_array(df: pd.DataFrame) -> np.ndarray:
    """Compute per-row CRPS in inches (ensemble CRPS if members or P10/P50/P90 exist, else MAE)."""
    y = df["obs_snow_in"].to_numpy(dtype=np.float64)
    if "member_matrix" in df.attrs:
        pass
    has_q = (
        {"snow_p10_in", "snow_p50_in", "snow_p90_in"}.issubset(df.columns)
        and df["snow_p50_in"].notna().all()
    )
    if has_q:
        p10 = df["snow_p10_in"].to_numpy(dtype=np.float64)
        p50 = df["snow_p50_in"].to_numpy(dtype=np.float64)
        p90 = df["snow_p90_in"].to_numpy(dtype=np.float64)
        members = _quantiles_to_members(p10, p50, p90)
        return fair_crps(members, y, member_axis=-1)
    # Mixed deterministic + probabilistic rows (e.g. NBM has P10/P50/P90 for f024/f048, det for f072+)
    pred = df["snow_in"].to_numpy(dtype=np.float64)
    crps = np.abs(pred - y)
    if {"snow_p10_in", "snow_p50_in", "snow_p90_in"}.issubset(df.columns):
        mask = (
            df["snow_p10_in"].notna()
            & df["snow_p50_in"].notna()
            & df["snow_p90_in"].notna()
        ).to_numpy()
        if mask.any():
            members = _quantiles_to_members(
                df["snow_p10_in"].to_numpy(dtype=np.float64)[mask],
                df["snow_p50_in"].to_numpy(dtype=np.float64)[mask],
                df["snow_p90_in"].to_numpy(dtype=np.float64)[mask],
            )
            crps[mask] = fair_crps(members, y[mask], member_axis=-1)
    return crps


def _prob_exceed(df: pd.DataFrame, threshold_in: float) -> np.ndarray:
    """Compute exceedance probability P(X >= threshold_in) per row."""
    pred = df["snow_in"].to_numpy(dtype=np.float64)
    probs = (pred >= threshold_in).astype(np.float64)
    if {"snow_p10_in", "snow_p50_in", "snow_p90_in"}.issubset(df.columns):
        mask = (
            df["snow_p10_in"].notna()
            & df["snow_p50_in"].notna()
            & df["snow_p90_in"].notna()
        ).to_numpy()
        if mask.any():
            members = _quantiles_to_members(
                df["snow_p10_in"].to_numpy(dtype=np.float64)[mask],
                df["snow_p50_in"].to_numpy(dtype=np.float64)[mask],
                df["snow_p90_in"].to_numpy(dtype=np.float64)[mask],
            )
            probs[mask] = np.mean(members >= threshold_in, axis=-1)
    return probs


def _brier_skill(prob: np.ndarray, obs: np.ndarray, threshold_in: float) -> float:
    y = (obs >= threshold_in).astype(np.float64)
    if len(y) == 0:
        return float("nan")
    p_bar = float(np.mean(y))
    bs_ref = float(np.mean((y - p_bar) ** 2))
    if bs_ref <= 0.0:
        return float("nan")
    bs = float(np.mean((prob - y) ** 2))
    return float(1.0 - bs / bs_ref)


def _pit_stats(df: pd.DataFrame, seed: int = 0) -> tuple[float, float, float]:
    """Return (coverage_80, pit_mean, pit_std) on rows with valid P10/P50/P90."""
    if not {"snow_p10_in", "snow_p50_in", "snow_p90_in"}.issubset(df.columns):
        return float("nan"), float("nan"), float("nan")
    mask = (
        df["snow_p10_in"].notna()
        & df["snow_p50_in"].notna()
        & df["snow_p90_in"].notna()
    ).to_numpy()
    if not np.any(mask):
        return float("nan"), float("nan"), float("nan")
    p10 = df["snow_p10_in"].to_numpy(dtype=np.float64)[mask]
    p50 = df["snow_p50_in"].to_numpy(dtype=np.float64)[mask]
    p90 = df["snow_p90_in"].to_numpy(dtype=np.float64)[mask]
    y = df["obs_snow_in"].to_numpy(dtype=np.float64)[mask]

    cov = float(np.mean((y >= p10) & (y <= p90)))
    members = _quantiles_to_members(p10, p50, p90)
    # Randomized tie-breaking PIT for zero-inflated snowfall
    rng = np.random.default_rng(seed)
    below = np.sum(members < y[:, None], axis=-1)
    ties = np.sum(members == y[:, None], axis=-1)
    offset = np.where(ties > 0, rng.random(len(y)) * (ties + 1), rng.random(len(y)))
    pit = (below + offset) / (members.shape[1] + 1.0)
    return cov, float(np.mean(pit)), float(np.std(pit))


def replay_prod_current(nbm_df: pd.DataFrame, stations_df: pd.DataFrame) -> pd.DataFrame:
    """Faithfully replay snowfall/conus/resorts.py's _elevation_scale on NBM output.

    In conus/resorts.py, _elevation_scale(elev_ft, mid_ft, snow_level_ft) scales NBM
    relative to the nearest resort's mid_ft instead of the NBM source grid cell elevation.
    """
    catalog = load_pilot_catalog()
    resorts = catalog.resorts
    r_lats = np.array([r.lat for r in resorts], dtype=np.float64)
    r_lons = np.array([r.lon for r in resorts], dtype=np.float64)
    r_mids = np.array([r.mid_ft for r in resorts], dtype=np.float64)

    mid_map: dict[str, float] = {}
    for row in stations_df.itertuples(index=False):
        d2 = (r_lats - row.lat) ** 2 + ((r_lons - row.lon) * np.cos(np.radians(row.lat))) ** 2
        mid_map[str(row.station_id)] = float(r_mids[int(np.argmin(d2))])

    out = nbm_df.copy()
    out["source"] = "prod_current"
    st_elev = out["station_id"].map(
        dict(zip(stations_df["station_id"], stations_df["elevation_ft"]))
    ).to_numpy(dtype=np.float64)
    mid_ft = out["station_id"].map(mid_map).to_numpy(dtype=np.float64)
    snow_lvl = pd.to_numeric(out["snow_level_ft"], errors="coerce").to_numpy(dtype=np.float64)

    # Exact formula from snowfall/conus/resorts.py:137-147
    orographic = np.clip(1.0 + (st_elev - mid_ft) / 12000.0, 0.88, 1.15)
    below_sl = np.clip(0.5 + (st_elev - snow_lvl) / 2000.0, 0.1, 1.0)
    has_sl = np.isfinite(snow_lvl)
    scale = np.where(~has_sl | (st_elev >= snow_lvl), orographic, orographic * below_sl)

    for col in ("snow_in", "snow_p10_in", "snow_p50_in", "snow_p90_in"):
        if col in out.columns:
            out[col] = np.maximum(0.0, pd.to_numeric(out[col], errors="coerce").to_numpy() * scale)
    # Keep quantile monotonicity
    if {"snow_p10_in", "snow_p50_in", "snow_p90_in"}.issubset(out.columns):
        m = out["snow_p50_in"].notna()
        out.loc[m, "snow_p50_in"] = np.maximum(out.loc[m, "snow_p50_in"], out.loc[m, "snow_p10_in"])
        out.loc[m, "snow_p90_in"] = np.maximum(out.loc[m, "snow_p90_in"], out.loc[m, "snow_p50_in"])
    return out


def load_baseline_forecasts() -> dict[str, pd.DataFrame]:
    """Load all cached baseline forecast parquet files."""
    frames: dict[str, pd.DataFrame] = {}
    for name in ("nbm", "hrrr", "gfs", "ifs"):
        p = FORECASTS_DIR / f"{name}.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            df["init_time_utc"] = pd.to_datetime(df["init_time_utc"], utc=True)
            df["valid_end_utc"] = pd.to_datetime(df["valid_end_utc"], utc=True)
            df["lead_hours"] = df["lead_hours"].astype(int)
            frames[name] = df
    return frames


def _score_subset(
    df: pd.DataFrame,
    nbm_ref: pd.DataFrame,
    *,
    model_name: str,
    n_boot: int = 500,
) -> dict[str, object]:
    """Score one (split, region, lead_bucket, model) subset strictly paired against NBM."""
    pair_keys = ["station_id", "init_time_utc", "valid_end_utc"]
    # Strict pair alignment with NBM
    joined = df.merge(
        nbm_ref[pair_keys + ["_nbm_crps"]].drop_duplicates(subset=pair_keys),
        on=pair_keys,
        how="inner",
    )
    if joined.empty:
        return {}

    crps_arr = _compute_crps_array(joined)
    nbm_crps_arr = joined["_nbm_crps"].to_numpy(dtype=np.float64)
    y = joined["obs_snow_in"].to_numpy(dtype=np.float64)
    pred = joined["snow_in"].to_numpy(dtype=np.float64)

    ok = np.isfinite(crps_arr) & np.isfinite(nbm_crps_arr) & np.isfinite(y) & np.isfinite(pred)
    if not np.any(ok):
        return {}

    j = joined.loc[ok].copy()
    c = crps_arr[ok]
    c_ref = nbm_crps_arr[ok]
    yv = y[ok]
    pv = pred[ok]

    diff = pv - yv
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    bias = float(np.mean(diff))
    crps_mean = float(np.mean(c))
    ref_sum = float(np.sum(c_ref))

    if model_name == "nbm":
        skill = 0.0
        ci_lo = 0.0
        ci_hi = 0.0
    elif ref_sum > 0.0:
        skill = float(1.0 - np.sum(c) / ref_sum)
        # Storm-block bootstrap on relative error reduction normalized by block-mean ref CRPS
        storm_ids = pd.to_datetime(j["valid_end_utc"], utc=True).dt.strftime("%Y-%m-%d").to_numpy()
        # Use paired skill bootstrap directly
        _, blocks = np.unique(storm_ids, return_inverse=True)
        n_blk = int(blocks.max()) + 1
        if n_blk >= 2:
            sum_c = np.bincount(blocks, weights=c, minlength=n_blk)
            sum_r = np.bincount(blocks, weights=c_ref, minlength=n_blk)
            rng = np.random.default_rng(0)
            boot_skills = np.empty(n_boot, dtype=np.float64)
            for b in range(n_boot):
                idx = rng.integers(0, n_blk, size=n_blk)
                sr = sum_r[idx].sum()
                boot_skills[b] = (1.0 - sum_c[idx].sum() / sr) if sr > 0 else np.nan
            ci_lo, ci_hi = (float(x) for x in np.nanquantile(boot_skills, [0.025, 0.975]))
        else:
            ci_lo, ci_hi = float("nan"), float("nan")
    else:
        skill, ci_lo, ci_hi = float("nan"), float("nan"), float("nan")

    snow_mask = yv >= SNOW_DAY_THRESHOLD_IN
    n_snow = int(np.sum(snow_mask))
    if n_snow > 0:
        sd_diff = pv[snow_mask] - yv[snow_mask]
        sd_mae = float(np.mean(np.abs(sd_diff)))
        sd_bias = float(np.mean(sd_diff))
    else:
        sd_mae = float("nan")
        sd_bias = float("nan")

    p6 = _prob_exceed(j, 6.0)
    p12 = _prob_exceed(j, 12.0)
    bss_6 = _brier_skill(p6, yv, 6.0)
    bss_12 = _brier_skill(p12, yv, 12.0)
    cov_80, pit_mean, pit_std = _pit_stats(j)

    return {
        "n_pairs": int(len(j)),
        "n_snow_days": n_snow,
        "crps_in": round(crps_mean, 4),
        "crps_skill_vs_nbm": round(skill, 4) if np.isfinite(skill) else None,
        "crps_skill_ci_lo": round(ci_lo, 4) if np.isfinite(ci_lo) else None,
        "crps_skill_ci_hi": round(ci_hi, 4) if np.isfinite(ci_hi) else None,
        "mae_in": round(mae, 4),
        "rmse_in": round(rmse, 4),
        "bias_in": round(bias, 4),
        "snow_day_mae_in": round(sd_mae, 4) if np.isfinite(sd_mae) else None,
        "snow_day_bias_in": round(sd_bias, 4) if np.isfinite(sd_bias) else None,
        "bss_6in": round(bss_6, 4) if np.isfinite(bss_6) else None,
        "bss_12in": round(bss_12, 4) if np.isfinite(bss_12) else None,
        "coverage_80": round(cov_80, 4) if np.isfinite(cov_80) else None,
        "pit_mean": round(pit_mean, 4) if np.isfinite(pit_mean) else None,
        "pit_std": round(pit_std, 4) if np.isfinite(pit_std) else None,
    }


def score_models(
    model_frames: dict[str, pd.DataFrame],
    *,
    experiment_id: str,
    include_test: bool = False,
    commit: str | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Score a dict of `{model_name: forecast_df}` against frozen truth on dev (and optionally test)."""
    _, truth = load_truth()
    truth = truth.copy()
    truth["valid_end_utc"] = pd.to_datetime(truth["valid_end_utc"], utc=True)
    truth["split"] = assign_split(truth)
    truth = truth[truth["split"].isin(["dev", "test"] if include_test else ["dev"])].copy()

    if "nbm" not in model_frames:
        raise ValueError("model_frames must include 'nbm' as the reference baseline")

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rev = commit or git_short_commit()

    # Align NBM with truth once for paired reference CRPS.
    t_cols = ["station_id", "valid_end_utc", "region", "split", "obs_snow_in", "is_snow_day", "elevation_ft"]
    nbm_aligned = model_frames["nbm"].merge(
        truth[t_cols],
        on=["station_id", "valid_end_utc"],
        how="inner",
        suffixes=("", "_t"),
    )
    if "region_t" in nbm_aligned.columns:
        nbm_aligned["region"] = nbm_aligned["region_t"]
        nbm_aligned = nbm_aligned.drop(columns=["region_t"])
    nbm_aligned["lead_bucket"] = _assign_lead_bucket(nbm_aligned["lead_hours"])
    nbm_aligned["_nbm_crps"] = _compute_crps_array(nbm_aligned)

    rows: list[dict[str, object]] = []
    splits_to_score = ["dev", "test"] if include_test else ["dev"]
    regions = ["wasatch", "green_mountains"]

    # Collect scatter & calibration diagnostics for HTML report.
    diag: dict[str, object] = {"experiment_id": experiment_id, "scatter": {}, "calibration": {}}

    for model_name, fc_df in model_frames.items():
        al = fc_df.merge(
            truth[t_cols],
            on=["station_id", "valid_end_utc"],
            how="inner",
            suffixes=("", "_t"),
        )
        if "region_t" in al.columns:
            al["region"] = al["region_t"]
            al = al.drop(columns=["region_t"])
        al["lead_bucket"] = _assign_lead_bucket(al["lead_hours"])

        for sp in splits_to_score:
            al_sp = al[al["split"] == sp]
            nbm_sp = nbm_aligned[nbm_aligned["split"] == sp]

            for bucket_name, _, _ in LEAD_BUCKETS:
                if bucket_name == "all":
                    al_b = al_sp
                    nbm_b = nbm_sp
                else:
                    al_b = al_sp[al_sp["lead_bucket"] == bucket_name]
                    nbm_b = nbm_sp[nbm_sp["lead_bucket"] == bucket_name]
                if al_b.empty or nbm_b.empty:
                    continue

                reg_stats: list[dict[str, object]] = []
                for reg in regions:
                    sub = al_b[al_b["region"] == reg]
                    ref = nbm_b[nbm_b["region"] == reg]
                    if sub.empty or ref.empty:
                        continue
                    stats = _score_subset(sub, ref, model_name=model_name)
                    if not stats:
                        continue
                    rec = {
                        "experiment_id": experiment_id,
                        "timestamp_utc": now_utc,
                        "commit": rev,
                        "split": sp,
                        "region": reg,
                        "lead_bucket": bucket_name,
                        "model": model_name,
                        **stats,
                    }
                    rows.append(rec)
                    reg_stats.append(rec)

                # Equal-weight pilot headline (pilot_eq = mean of Wasatch & Green Mountains)
                if len(reg_stats) == 2:
                    def _mean_col(k: str) -> float | None:
                        vals = [float(r[k]) for r in reg_stats if r.get(k) is not None and np.isfinite(float(r[k]))]
                        return round(float(np.mean(vals)), 4) if vals else None

                    rows.append(
                        {
                            "experiment_id": experiment_id,
                            "timestamp_utc": now_utc,
                            "commit": rev,
                            "split": sp,
                            "region": "pilot_eq",
                            "lead_bucket": bucket_name,
                            "model": model_name,
                            "n_pairs": int(sum(int(r["n_pairs"]) for r in reg_stats)),
                            "n_snow_days": int(sum(int(r["n_snow_days"]) for r in reg_stats)),
                            "crps_in": _mean_col("crps_in"),
                            "crps_skill_vs_nbm": _mean_col("crps_skill_vs_nbm"),
                            "crps_skill_ci_lo": _mean_col("crps_skill_ci_lo"),
                            "crps_skill_ci_hi": _mean_col("crps_skill_ci_hi"),
                            "mae_in": _mean_col("mae_in"),
                            "rmse_in": _mean_col("rmse_in"),
                            "bias_in": _mean_col("bias_in"),
                            "snow_day_mae_in": _mean_col("snow_day_mae_in"),
                            "snow_day_bias_in": _mean_col("snow_day_bias_in"),
                            "bss_6in": _mean_col("bss_6in"),
                            "bss_12in": _mean_col("bss_12in"),
                            "coverage_80": _mean_col("coverage_80"),
                            "pit_mean": _mean_col("pit_mean"),
                            "pit_std": _mean_col("pit_std"),
                        }
                    )

        # Save downsampled scatter and PIT histogram for dev d1-3 (never leak test points into tuning visuals)
        if model_name in ("nbm", "prod_current") or model_name.startswith("model_"):
            dev_sub = al[(al["split"] == "dev") & (al["lead_bucket"] == "d1-3")].copy()
            if not dev_sub.empty:
                # Sample up to 600 points deterministically (keep all snow days up to 350)
                sd = dev_sub[dev_sub["obs_snow_in"] >= SNOW_DAY_THRESHOLD_IN]
                nd = dev_sub[dev_sub["obs_snow_in"] < SNOW_DAY_THRESHOLD_IN]
                if len(sd) > 350:
                    sd = sd.sample(350, random_state=0)
                if len(nd) > 250:
                    nd = nd.sample(250, random_state=0)
                sample = pd.concat([sd, nd], ignore_index=True)
                diag["scatter"][model_name] = [  # type: ignore[index]
                    {
                        "obs": round(float(r.obs_snow_in), 2),
                        "pred": round(float(r.snow_in), 2),
                        "reg": str(r.region)[0],
                    }
                    for r in sample.itertuples(index=False)
                ]
                # Reliability bins (10 bins of P10/P50/P90 exceedance or PIT histogram)
                if {"snow_p10_in", "snow_p50_in", "snow_p90_in"}.issubset(dev_sub.columns):
                    m = dev_sub["snow_p50_in"].notna()
                    if m.any():
                        sub_q = dev_sub.loc[m]
                        members = _quantiles_to_members(
                            sub_q["snow_p10_in"].to_numpy(dtype=np.float64),
                            sub_q["snow_p50_in"].to_numpy(dtype=np.float64),
                            sub_q["snow_p90_in"].to_numpy(dtype=np.float64),
                        )
                        y = sub_q["obs_snow_in"].to_numpy(dtype=np.float64)
                        rng = np.random.default_rng(0)
                        below = np.sum(members < y[:, None], axis=-1)
                        ties = np.sum(members == y[:, None], axis=-1)
                        offset = np.where(ties > 0, rng.random(len(y)) * (ties + 1), rng.random(len(y)))
                        pit = np.clip((below + offset) / (members.shape[1] + 1.0), 0.0, 0.9999)
                        hist, edges = np.histogram(pit, bins=10, range=(0.0, 1.0))
                        diag["calibration"][model_name] = {  # type: ignore[index]
                            "pit_counts": [int(x) for x in hist],
                            "pit_edges": [round(float(x), 2) for x in edges],
                            "n": int(len(pit)),
                        }

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df = out_df[list(SCORE_COLUMNS)]
    return out_df, diag


def upsert_scores_csv(new_df: pd.DataFrame) -> pd.DataFrame:
    """Upsert rows for `(experiment_id, split)` into reports/scores.csv."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if SCORES_CSV.exists():
        existing = pd.read_csv(SCORES_CSV)
        # Drop matching (experiment_id, split, region, lead_bucket, model) keys before appending.
        key_cols = ["experiment_id", "split", "region", "lead_bucket", "model"]
        existing_key = existing[key_cols].astype(str).agg("|".join, axis=1)
        new_key = set(new_df[key_cols].astype(str).agg("|".join, axis=1))
        existing = existing.loc[~existing_key.isin(new_key)]
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df.copy()
    combined.to_csv(SCORES_CSV, index=False)
    return combined
