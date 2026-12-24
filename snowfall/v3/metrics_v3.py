"""Shared scoring, storm-block bootstrap CIs, and verdict logic for snowfall v3.

Implements Rules 1, 4, 5, 6, 7 strictly:
  - Scores 1d, 3d, 7d, 11d cumulative totals directly on identical pairs.
  - Verifies 1d <= 3d <= 7d <= 11d and 0 <= P10 <= P50 <= P90.
  - Scores both P50 (MAE, bias, snow-day bias, 6in+ bias) and the full P10-P90 range
    (CRPS, all-day 80% coverage, snow-day 80% coverage, 6in/12in BSS).
  - Resamples 7-day storm blocks (1,000 draws) for 95% CIs on every skill score.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from snowfall.backtest.score import _brier_skill, _compute_crps_array, _prob_exceed
from snowfall.backtest.windows import (
    count_window_monotonicity_violations,
    enforce_window_monotonicity,
)

WINDOWS_DAYS: tuple[int, ...] = (1, 3, 7, 11)
DEFAULT_MONOTONIC_TRIPLETS: list[tuple[str, str, str, str | None]] = [
    ("snow_p10_in", "snow_p50_in", "snow_p90_in", "snow_in"),
]


def _storm_block_ids(valid_end_utc: pd.Series, block_days: int = 7) -> np.ndarray:
    ts = pd.to_datetime(valid_end_utc, utc=True)
    epoch_days = (ts.astype("int64") // 86_400_000_000_000).to_numpy(dtype=np.int64)
    return epoch_days // int(block_days)


def storm_block_skill_ci(
    crps_cand: np.ndarray,
    crps_ref: np.ndarray,
    valid_end_utc: pd.Series,
    *,
    n_boot: int = 1000,
    block_days: int = 7,
    seed: int = 42,
) -> tuple[float, float, float, int]:
    """Return (skill_point, ci_lo_95, ci_hi_95, n_blocks) resampling 7-day storm blocks."""
    ref_tot = float(np.sum(crps_ref))
    if ref_tot <= 0.0 or len(crps_cand) == 0:
        return float("nan"), float("nan"), float("nan"), 0
    point = 1.0 - float(np.sum(crps_cand)) / ref_tot

    blk = _storm_block_ids(valid_end_utc, block_days=block_days)
    uniq, inv = np.unique(blk, return_inverse=True)
    nb = len(uniq)
    if nb < 3:
        return point, float("nan"), float("nan"), nb

    sum_c = np.bincount(inv, weights=crps_cand, minlength=nb)
    sum_r = np.bincount(inv, weights=crps_ref, minlength=nb)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nb, size=(n_boot, nb))
    bc = sum_c[idx].sum(axis=1)
    br = sum_r[idx].sum(axis=1)
    valid = br > 0.0
    if not np.any(valid):
        return point, float("nan"), float("nan"), nb
    boots = 1.0 - bc[valid] / br[valid]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return point, float(lo), float(hi), nb


def score_region_window(
    eval_df: pd.DataFrame,
    cand_df: pd.DataFrame,
    refs: dict[str, pd.DataFrame],
    *,
    region: str,
    window_days: int,
    model_name: str,
    split_label: str,
    n_boot: int = 1000,
    primary_ref: str = "site_current",
) -> dict[str, Any]:
    """Score one model on one (region, window_days) slice on identical aligned rows."""
    y = eval_df["obs_total_in"].to_numpy(dtype=np.float64)
    ve = eval_df["valid_end_utc"]
    assert len(eval_df) == len(cand_df), "Misaligned candidate frame"
    assert np.all(np.isfinite(y)), "Non-finite observations in score_region_window"

    cf = cand_df.assign(obs_snow_in=y)
    c_cand = _compute_crps_array(cf)

    has_q = (
        {"snow_p10_in", "snow_p50_in", "snow_p90_in"}.issubset(cand_df.columns)
        and cand_df["snow_p50_in"].notna().all()
    )
    p10 = cand_df["snow_p10_in"].to_numpy(dtype=np.float64) if has_q else None
    p50 = cand_df["snow_p50_in"].to_numpy(dtype=np.float64) if has_q else cand_df["snow_in"].to_numpy(dtype=np.float64)
    p90 = cand_df["snow_p90_in"].to_numpy(dtype=np.float64) if has_q else None

    diff_p50 = p50 - y
    sd_mask = y >= 1.0
    b6_mask = y >= 6.0
    p6 = _prob_exceed(cf, 6.0)
    p12 = _prob_exceed(cf, 12.0)
    bss6 = _brier_skill(p6, y, 6.0)
    bss12 = _brier_skill(p12, y, 12.0)

    rec: dict[str, Any] = {
        "split": split_label,
        "region": region,
        "window_days": int(window_days),
        "model": model_name,
        "n_pairs": int(len(y)),
        "n_snow_days": int(np.sum(sd_mask)),
        "n_6in_plus": int(np.sum(b6_mask)),
        "crps_in": round(float(np.mean(c_cand)), 4),
        "p50_mae_in": round(float(np.mean(np.abs(diff_p50))), 4),
        "p50_bias_in": round(float(np.mean(diff_p50)), 4),
        "p50_bias_snow_day": round(float(np.mean(diff_p50[sd_mask])), 4) if np.any(sd_mask) else None,
        "p50_bias_6in_plus": round(float(np.mean(diff_p50[b6_mask])), 4) if np.any(b6_mask) else None,
        "cov80_all": round(float(np.mean((y >= p10) & (y <= p90))), 4) if (p10 is not None and p90 is not None) else None,
        "cov80_snow_day": round(float(np.mean((y[sd_mask] >= p10[sd_mask]) & (y[sd_mask] <= p90[sd_mask]))), 4)
        if (p10 is not None and p90 is not None and np.any(sd_mask))
        else None,
        "bss_6in": round(bss6, 4) if math.isfinite(bss6) else None,
        "bss_12in": round(bss12, 4) if math.isfinite(bss12) else None,
    }

    for ref_name, ref_df in refs.items():
        c_ref = _compute_crps_array(ref_df.assign(obs_snow_in=y))
        pt, lo, hi, nb = storm_block_skill_ci(c_cand, c_ref, ve, n_boot=n_boot)
        rec["n_blocks"] = int(nb)
        rec[f"skill_vs_{ref_name}"] = round(pt, 4) if math.isfinite(pt) else None
        rec[f"ci_lo_vs_{ref_name}"] = round(lo, 4) if math.isfinite(lo) else None
        rec[f"ci_hi_vs_{ref_name}"] = round(hi, 4) if math.isfinite(hi) else None
    return rec


def region_verdict(
    reg_df: pd.DataFrame,
    *,
    ref_name: str = "site_current",
    is_borrowed: bool = False,
    min_pairs: int = 40,
    min_snow_days: int = 15,
    min_blocks: int = 6,
) -> str:
    """Assign plain Rule 6/7 verdict for a region across 1d/3d/7d/11d windows."""
    if reg_df.empty:
        return "not enough data"
    lo_col = f"ci_lo_vs_{ref_name}"
    hi_col = f"ci_hi_vs_{ref_name}"
    if lo_col not in reg_df.columns:
        return "not enough data"
    if reg_df["n_pairs"].min() < min_pairs or reg_df["n_snow_days"].sum() < min_snow_days:
        return "not enough data"
    if "n_blocks" in reg_df.columns and reg_df["n_blocks"].min() < min_blocks:
        return "not enough data"
    if is_borrowed:
        return "not enough data"

    wins = int((reg_df[lo_col].dropna() > 0.0).sum())
    losses = int((reg_df[hi_col].dropna() < 0.0).sum())
    if wins >= 2 and losses == 0:
        return "better"
    if losses >= 2 and wins == 0:
        return "worse"
    if losses >= 1 and wins == 0:
        return "worse"
    return "no clear difference"


def assert_monotonic_windows(df: pd.DataFrame, triplets: list[tuple[str, str, str, str | None]] | None = None) -> None:
    viols = count_window_monotonicity_violations(df, triplets=triplets or DEFAULT_MONOTONIC_TRIPLETS)
    if viols != 0:
        raise AssertionError(f"Window monotonicity check failed with {viols} violation(s)")


__all__ = [
    "WINDOWS_DAYS",
    "assert_monotonic_windows",
    "enforce_window_monotonicity",
    "region_verdict",
    "score_region_window",
    "storm_block_skill_ci",
]
