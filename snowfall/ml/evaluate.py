"""Strict out-of-sample CV evaluation comparing Phase 2 ML against Phase 1 physics."""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from snowfall.ml.models import SnowfallMLBundle
from snowfall.verify.harness import VerificationHarness
from snowfall.verify.splits import (
    HoldoutSplit,
    cross_region_splits,
    leave_one_resort_out,
    leave_one_water_year_out,
)


def _phase1_forecast_frame(
    df: pd.DataFrame, *, resort_col: str, source: str = "phase1_physics"
) -> pd.DataFrame:
    valid_end = pd.to_datetime(df["obs_time_utc"], utc=True)
    return pd.DataFrame(
        {
            "init_time_utc": (valid_end - pd.Timedelta(hours=24)).to_numpy(),
            "valid_end_utc": valid_end.to_numpy(),
            "lead_hours": 24,
            "resort_slug": df[resort_col].astype(str).to_numpy(),
            "region": df["region"].astype(str).to_numpy(),
            "source": source,
            "snowfall_mm": df["qsf_physics_mm"].to_numpy(dtype=float),
            "qpf_mm": df["tp_mm"].to_numpy(dtype=float),
            "slr": df["slr_physics"].to_numpy(dtype=float),
            "member_id": -1,
        }
    )


def _obs_frame(df: pd.DataFrame, *, resort_col: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "resort_slug": df[resort_col].astype(str).to_numpy(),
            "region": df["region"].astype(str).to_numpy(),
            "obs_time_utc": pd.to_datetime(df["obs_time_utc"], utc=True).to_numpy(),
            "water_year": df["water_year"].to_numpy(dtype=int),
            "qpf_mm": df["qpf_mm"].to_numpy(dtype=float),
            "qsf_mm": df["qsf_mm"].to_numpy(dtype=float),
            "slr": df["slr"].to_numpy(dtype=float),
            "slr_qc_passed": df["slr_qc_passed"].fillna(False).to_numpy(dtype=bool),
        }
    )


def _make_splits(
    df: pd.DataFrame, scheme: str, *, resort_col: str
) -> list[HoldoutSplit]:
    if scheme == "leave_one_water_year_out":
        return leave_one_water_year_out(df)
    if scheme == "leave_one_resort_out":
        return leave_one_resort_out(df, resort_col=resort_col)
    if scheme == "cross_region":
        return cross_region_splits(df)
    raise ValueError(f"Unknown holdout scheme {scheme!r}")


def evaluate_out_of_sample(
    training_df: pd.DataFrame,
    *,
    schemes: Sequence[str] = (
        "leave_one_water_year_out",
        "leave_one_resort_out",
        "cross_region",
    ),
    resort_col: str = "station_id",
    n_members: int = 21,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """Run strict out-of-sample CV comparing Phase 1 physics vs Phase 2 ML.

    Fits a fresh `SnowfallMLBundle` on each fold's `train_mask`, predicts strictly
    on `test_mask`, pools out-of-sample predictions across folds, and scores via
    `VerificationHarness`.
    """
    harness = VerificationHarness()
    obs_all = _obs_frame(training_df, resort_col=resort_col)
    p1_all = _phase1_forecast_frame(training_df, resort_col=resort_col)

    results: dict[str, pd.DataFrame] = {}
    for scheme in schemes:
        splits = _make_splits(training_df, scheme, resort_col=resort_col)
        oos_ml_frames: list[pd.DataFrame] = []
        for split in splits:
            train_fold = training_df.loc[split.train_mask]
            test_fold = training_df.loc[split.test_mask]
            if len(train_fold) < 15 or test_fold.empty:
                continue
            bundle = SnowfallMLBundle(random_state=random_state).fit(train_fold)
            oos_ml_frames.append(
                bundle.predict_ensemble(
                    test_fold,
                    n_members=n_members,
                    source="phase2_ml",
                    resort_col=resort_col,
                )
            )
        if not oos_ml_frames:
            results[scheme] = pd.DataFrame()
            continue

        ml_all = pd.concat(oos_ml_frames, ignore_index=True)
        combined = pd.concat([p1_all, ml_all], ignore_index=True)
        scorecard = harness.score(combined, obs_all, group_by=("source", "region"))
        overall = harness.score(combined, obs_all, group_by=("source",))
        overall.insert(1, "region", "ALL")
        results[scheme] = pd.concat([overall, scorecard], ignore_index=True)
    return results
