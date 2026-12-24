"""Strict leakage-free holdout splits: water year, resort, and cross-region."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def water_year(times: pd.Series | pd.DatetimeIndex | np.ndarray) -> np.ndarray:
    """Compute USGS/NRCS water year (Oct 1 - Sep 30) as int32."""
    dt = pd.to_datetime(times, utc=True)
    if isinstance(dt, pd.Series):
        years = dt.dt.year.to_numpy(dtype=np.int32)
        months = dt.dt.month.to_numpy(dtype=np.int32)
    else:
        years = dt.year.to_numpy(dtype=np.int32)
        months = dt.month.to_numpy(dtype=np.int32)
    return (years + (months >= 10).astype(np.int32)).astype(np.int32)


@dataclass(frozen=True)
class HoldoutSplit:
    """Disjoint train/test boolean masks for one cross-validation fold."""

    scheme: str
    holdout_key: str
    train_mask: np.ndarray
    test_mask: np.ndarray
    train_cutoff_utc: pd.Timestamp | None = None

    def __post_init__(self) -> None:
        if self.train_mask.dtype != np.bool_ or self.test_mask.dtype != np.bool_:
            raise TypeError("train_mask and test_mask must be boolean numpy arrays")
        if self.train_mask.shape != self.test_mask.shape:
            raise ValueError("train_mask and test_mask must have identical shapes")
        if np.any(self.train_mask & self.test_mask):
            raise ValueError(
                f"Leakage detected in split {self.scheme}:{self.holdout_key}: "
                "train_mask and test_mask overlap"
            )


def leave_one_water_year_out(
    df: pd.DataFrame,
    *,
    water_year_col: str = "water_year",
    time_col: str = "obs_time_utc",
) -> list[HoldoutSplit]:
    """Return one disjoint train/test split per unique water year."""
    if df.empty:
        return []
    if water_year_col in df.columns:
        wy = df[water_year_col].to_numpy(dtype=np.int32)
    elif time_col in df.columns:
        wy = water_year(df[time_col])
    else:
        raise KeyError(
            f"DataFrame must contain either {water_year_col!r} or {time_col!r}"
        )

    splits: list[HoldoutSplit] = []
    for yr in sorted(np.unique(wy).tolist()):
        test_mask = wy == yr
        train_mask = ~test_mask
        splits.append(
            HoldoutSplit(
                scheme="leave_one_water_year_out",
                holdout_key=f"WY{yr}",
                train_mask=train_mask,
                test_mask=test_mask,
            )
        )
    return splits


def rolling_origin_water_year_splits(
    df: pd.DataFrame, *, time_col: str = "obs_time_utc", water_year_col: str = "water_year"
) -> list[HoldoutSplit]:
    """Expanding training history ending strictly before each October 1 origin."""
    if df.empty:
        return []
    times = pd.to_datetime(df[time_col], utc=True) if time_col in df else None
    years = water_year(times) if times is not None else df[water_year_col].to_numpy()
    splits = []
    for year in np.unique(years)[1:]:
        cutoff = pd.Timestamp(year=int(year) - 1, month=10, day=1, tz="UTC")
        train = (times < cutoff).to_numpy() if times is not None else years < year
        splits.append(HoldoutSplit("rolling_origin_water_year", f"WY{year}", train, years == year, cutoff))
    return splits


def leave_one_resort_out(
    df: pd.DataFrame,
    *,
    resort_col: str = "resort_slug",
) -> list[HoldoutSplit]:
    """Return one disjoint train/test split per unique resort."""
    if df.empty:
        return []
    if resort_col not in df.columns:
        raise KeyError(f"DataFrame missing required column {resort_col!r}")
    resorts = df[resort_col].astype(str).to_numpy()
    splits: list[HoldoutSplit] = []
    for slug in sorted(np.unique(resorts).tolist()):
        test_mask = resorts == slug
        train_mask = ~test_mask
        splits.append(
            HoldoutSplit(
                scheme="leave_one_resort_out",
                holdout_key=slug,
                train_mask=train_mask,
                test_mask=test_mask,
            )
        )
    return splits


def cross_region_splits(
    df: pd.DataFrame,
    *,
    region_col: str = "region",
) -> list[HoldoutSplit]:
    """Return train-on-other-region -> test-on-held-out-region splits."""
    if df.empty:
        return []
    if region_col not in df.columns:
        raise KeyError(f"DataFrame missing required column {region_col!r}")
    regions = df[region_col].astype(str).to_numpy()
    splits: list[HoldoutSplit] = []
    for reg in sorted(np.unique(regions).tolist()):
        test_mask = regions == reg
        train_mask = ~test_mask
        splits.append(
            HoldoutSplit(
                scheme="cross_region",
                holdout_key=reg,
                train_mask=train_mask,
                test_mask=test_mask,
            )
        )
    return splits
