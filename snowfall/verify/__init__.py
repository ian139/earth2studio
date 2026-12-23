"""Verification metrics, leakage-free holdout splits, and scoring harness."""

from snowfall.verify.harness import VerificationHarness
from snowfall.verify.metrics import (
    DEFAULT_SNOW_THRESHOLDS_MM,
    INCHES_TO_MM,
    brier_score,
    brier_skill_score,
    deterministic_metrics,
    exceedance_brier_scores,
    fair_crps,
    rank_histogram,
)
from snowfall.verify.splits import (
    HoldoutSplit,
    cross_region_splits,
    leave_one_resort_out,
    leave_one_water_year_out,
    water_year,
)

__all__ = [
    "DEFAULT_SNOW_THRESHOLDS_MM",
    "HoldoutSplit",
    "INCHES_TO_MM",
    "VerificationHarness",
    "brier_score",
    "brier_skill_score",
    "cross_region_splits",
    "deterministic_metrics",
    "exceedance_brier_scores",
    "fair_crps",
    "leave_one_resort_out",
    "leave_one_water_year_out",
    "rank_histogram",
    "water_year",
]
