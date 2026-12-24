"""Unit and artifact tests for frozen snowfall model v2."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from snowfall.backtest.live_forward import (
    FROZEN_MANIFEST_V2,
    LIVE_FC_DIR_V2,
    _V2_MONOTONIC_TRIPLETS,
)
from snowfall.backtest.site_current import build_site_current_windows
from snowfall.backtest.windows import (
    MODEL_REGIONS,
    NBM_ONLY_REGIONS,
    count_window_monotonicity_violations,
    enforce_window_monotonicity,
    predict_window_hurdle_model,
)


def test_enforce_window_monotonicity_synthetic_decreasing() -> None:
    """Decreasing 1d/3d/7d/11d predictions (like v1 VT bug) become strictly non-decreasing."""
    df = pd.DataFrame(
        {
            "station_id": ["VT1", "VT1", "VT1", "VT1", "UT1", "UT1", "UT1", "UT1"],
            "init_time_utc": pd.Timestamp("2026-12-24T12:00:00Z"),
            "window_days": [11, 7, 3, 1, 1, 3, 7, 11],
            "snow_in": [10.3, 12.6, 5.0, 2.0, 1.0, 3.5, 3.0, 2.8],
            "snow_p10_in": [4.0, 6.0, 2.0, 0.5, 0.0, 1.5, 1.0, 0.8],
            "snow_p50_in": [10.3, 12.6, 5.0, 2.0, 1.0, 3.5, 3.0, 2.8],
            "snow_p90_in": [15.0, 18.0, 9.0, 4.0, 3.0, 6.0, 5.2, 4.9],
        }
    )
    assert count_window_monotonicity_violations(df) > 0

    fixed = enforce_window_monotonicity(df)
    assert count_window_monotonicity_violations(fixed) == 0

    # Original row order preserved
    assert list(fixed["station_id"]) == list(df["station_id"])
    assert list(fixed["window_days"]) == list(df["window_days"])

    vt = fixed[fixed["station_id"] == "VT1"].sort_values("window_days")
    assert list(vt["window_days"]) == [1, 3, 7, 11]
    assert vt["snow_p50_in"].to_list() == [2.0, 5.0, 12.6, 12.6]
    assert vt["snow_in"].to_list() == [2.0, 5.0, 12.6, 12.6]
    assert vt["snow_p10_in"].to_list() == [0.5, 2.0, 6.0, 6.0]
    assert vt["snow_p90_in"].to_list() == [4.0, 9.0, 18.0, 18.0]


def test_enforce_window_monotonicity_quantile_ordering_after_accumulate() -> None:
    """Guarantees 0 <= p10 <= p50 <= p90 even when p10 climbs past a later raw p50."""
    df = pd.DataFrame(
        {
            "station_id": ["S1", "S1"],
            "init_time_utc": pd.Timestamp("2026-12-24T12:00:00Z"),
            "window_days": [7, 11],
            "snow_in": [5.0, 4.0],
            "snow_p10_in": [4.0, 1.0],
            "snow_p50_in": [5.0, 3.0],
            "snow_p90_in": [6.0, 3.5],
        }
    )
    fixed = enforce_window_monotonicity(df)
    assert count_window_monotonicity_violations(fixed) == 0
    assert (fixed["snow_p10_in"] <= fixed["snow_p50_in"]).all()
    assert (fixed["snow_p50_in"] <= fixed["snow_p90_in"]).all()


class _ConstClf:
    def __init__(self, probs: np.ndarray) -> None:
        self._p = np.asarray(probs, dtype=np.float64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.column_stack([1.0 - self._p, self._p])


class _ConstReg:
    def __init__(self, val: float) -> None:
        self._v = float(val)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self._v, dtype=np.float64)


def test_storm_fix_moves_p50_and_range_and_preserves_dry_zero_inflation() -> None:
    """Storm fix raises P50, P90, and wet P10 when nbm>=3.0, leaving dry days untouched."""
    q_grid = (0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95)
    # Row 0: dry day (nbm=0.5, prob_wet=0.30)
    # Row 1: big storm, uncertain onset (nbm=8.0, prob_wet=0.80 -> p10 stays 0.0)
    # Row 2: big storm, high confidence (nbm=10.0, prob_wet=0.98 -> p10 > 0 shifts up)
    bundle = {
        "window_days": 1,
        "feat_cols": ["nbm_total_in"],
        "wet_thr": 0.1,
        "tail_scale": 1.0,
        "clf": _ConstClf([0.30, 0.80, 0.98]),
        "raw_q_models": {q: _ConstReg(4.0) for q in q_grid},
        "res_q_models": {q: _ConstReg(-4.0) for q in q_grid},
        "raw_mean": _ConstReg(4.0),
        "res_mean": _ConstReg(-4.0),
    }
    eval_df = pd.DataFrame(
        {
            "station_id": ["A", "B", "C"],
            "init_time_utc": pd.Timestamp("2026-12-24T12:00:00Z"),
            "valid_end_utc": pd.Timestamp("2026-12-25T12:00:00Z"),
            "region": ["wasatch", "wasatch", "wasatch"],
            "nbm_total_in": [0.5, 8.0, 10.0],
        }
    )

    base = predict_window_hurdle_model(bundle, eval_df, anchor_nbm_storms=False, storm_weight=0.5, storm_thr=3.0)
    fixed = predict_window_hurdle_model(bundle, eval_df, anchor_nbm_storms=True, storm_weight=0.5, storm_thr=3.0)

    # Row 0 (nbm < 3.0): completely unchanged
    for col in ("snow_in", "snow_p10_in", "snow_p50_in", "snow_p90_in"):
        assert fixed.loc[0, col] == pytest.approx(base.loc[0, col])

    # Row 1 (nbm=8.0, prob_wet=0.80 < 0.90): P50, P90, mean rise; P10 stays exact 0.0
    assert fixed.loc[1, "snow_p50_in"] > base.loc[1, "snow_p50_in"]
    assert fixed.loc[1, "snow_p90_in"] > base.loc[1, "snow_p90_in"]
    assert fixed.loc[1, "snow_in"] > base.loc[1, "snow_in"]
    assert fixed.loc[1, "snow_p10_in"] == 0.0

    # Row 2 (nbm=10.0, prob_wet=0.98 >= 0.90): P10, P50, P90, and mean all rise
    assert base.loc[2, "snow_p10_in"] > 0.0
    for col in ("snow_in", "snow_p10_in", "snow_p50_in", "snow_p90_in"):
        assert fixed.loc[2, col] > base.loc[2, col]
    assert fixed.loc[2, "snow_p10_in"] <= fixed.loc[2, "snow_p50_in"] <= fixed.loc[2, "snow_p90_in"]


def test_site_current_windows_rho_and_snow_level() -> None:
    """build_site_current_windows matches resorts.py rho=0.75 spread and below_sl scaling."""
    init = pd.Timestamp("2026-12-24T12:00:00Z")
    daily = pd.DataFrame(
        {
            "station_id": ["ST1", "ST1", "ST1"],
            "init_time_utc": init,
            "lead_hours": [24, 48, 72],
            "elevation_ft": [6000.0, 6000.0, 6000.0],
            "nbm_snow_in": [2.0, 2.0, 4.0],
            "nbm_p10_in": [1.0, 1.0, np.nan],
            "nbm_p50_in": [2.0, 2.0, np.nan],
            "nbm_p90_in": [3.0, 3.0, np.nan],
            "nbm_snow_level_ft": [5000.0, 5000.0, 7000.0],  # day 3 is 1000 ft below SL -> 0.5x? 0.5 + (-1000)/2000 = 0.1
        }
    )
    out = build_site_current_windows(daily, 3)
    assert len(out) == 1
    # Check manual calculation:
    # sigma_rel_base from f024, f048: ((3-1)/2.5631)/2.0 = 1/2.5631 = 0.39015255
    sig_rel = float(np.clip((2.0 / 2.5631) / 2.0, 0.15, 0.85))
    # Day 1, 2 native above SL: p10=1, p50=2, p90=3 -> step_sigma = 2/2.5631
    s12 = 2.0 / 2.5631
    # Day 3 synthetic at lh=72, elev=6000 < sl=7000 -> below_sl = clip(0.5 - 0.5, 0.1, 1.0) = 0.1
    rel3 = min(0.85, sig_rel * math.sqrt(72.0 / 54.0))
    d3_50 = 4.0 * 0.1
    d3_10 = max(0.0, 4.0 * max(0.0, 1.0 - 1.28155 * rel3)) * 0.1
    d3_90 = 4.0 * (1.0 + 1.28155 * rel3) * 0.1
    s3 = (d3_90 - d3_10) / 2.5631

    exp_50 = 2.0 + 2.0 + d3_50
    sum_s = s12 + s12 + s3
    sum_s2 = s12**2 + s12**2 + s3**2
    cum_s = math.sqrt(0.75 * sum_s**2 + 0.25 * sum_s2)
    exp_10 = max(0.0, exp_50 - 1.28155 * cum_s)
    exp_90 = exp_50 + 1.28155 * cum_s

    assert out.loc[0, "snow_p50_in"] == pytest.approx(exp_50, rel=1e-6)
    assert out.loc[0, "snow_p10_in"] == pytest.approx(exp_10, rel=1e-6)
    assert out.loc[0, "snow_p90_in"] == pytest.approx(exp_90, rel=1e-6)


def test_region_routing_policy() -> None:
    """Only Wasatch and Green Mountains use frozen_model_v2; PNW, CO, Sierra route to NBM."""
    assert set(MODEL_REGIONS) == {"wasatch", "green_mountains"}
    assert set(NBM_ONLY_REGIONS) == {"pacific_northwest", "colorado_rockies", "sierra_california"}


def test_live_v2_forecast_artifact_monotonic_and_complete() -> None:
    """Verify issued v2 forecast parquet has 0 monotonicity violations and site_current columns."""
    fc_files = sorted(LIVE_FC_DIR_V2.glob("*.parquet"))
    assert fc_files, f"No v2 live forecast parquet found in {LIVE_FC_DIR_V2}"
    assert FROZEN_MANIFEST_V2.exists(), f"Missing manifest {FROZEN_MANIFEST_V2}"

    import json
    manifest = json.loads(FROZEN_MANIFEST_V2.read_text(encoding="utf-8"))
    assert manifest["routing"]["wasatch"] == "frozen_model_v2"
    assert manifest["routing"]["green_mountains"] == "frozen_model_v2"
    assert manifest["routing"]["pacific_northwest"] == "nbm"
    assert manifest["routing"]["colorado_rockies"] == "nbm"
    assert manifest["routing"]["sierra_california"] == "nbm"

    for p in fc_files:
        df = pd.read_parquet(p)
        assert len(df) == 43 * 4, f"{p}: expected 172 rows, got {len(df)}"
        assert count_window_monotonicity_violations(df, triplets=_V2_MONOTONIC_TRIPLETS) == 0
        for col in ("site_p10_in", "site_p50_in", "site_p90_in", "routed_p10_in", "routed_p50_in", "routed_p90_in", "routed_snow_in"):
            assert col in df.columns, f"Missing column {col}"
            assert df[col].notna().all(), f"NaN values in {col}"
        # PNW, CO, Sierra must be routed to nbm
        nbm_rows = df[df["region"].isin(NBM_ONLY_REGIONS)]
        assert (nbm_rows["routed_model"] == "nbm").all()
        mod_rows = df[df["region"].isin(MODEL_REGIONS)]
        assert (mod_rows["routed_model"] == "frozen_model_v2").all()
