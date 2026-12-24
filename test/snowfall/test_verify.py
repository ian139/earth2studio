"""Unit tests for snowfall.verify metrics, holdout splits, and VerificationHarness."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from snowfall.verify.harness import VerificationHarness
from snowfall.verify.metrics import (
    DEFAULT_SNOW_THRESHOLDS_MM,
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
    rolling_origin_water_year_splits,
    water_year,
)


def _brute_force_fair_crps(ens: np.ndarray, truth: np.ndarray) -> np.ndarray:
    m = ens.shape[-1]
    mae = np.mean(np.abs(ens - truth[..., None]), axis=-1)
    if m == 1:
        return mae
    pair_sum = np.sum(np.abs(ens[..., :, None] - ens[..., None, :]), axis=(-2, -1))
    return mae - pair_sum / (2.0 * m * (m - 1))


def test_fair_crps_matches_bruteforce_and_reduces_to_mae_for_m1() -> None:
    rng = np.random.default_rng(42)
    ens = rng.normal(loc=200.0, scale=40.0, size=(30, 17))
    truth = rng.normal(loc=205.0, scale=40.0, size=(30,))

    fast = fair_crps(ens, truth, member_axis=-1)
    exact = _brute_force_fair_crps(ens, truth)
    np.testing.assert_allclose(fast, exact, rtol=1e-12, atol=1e-12)

    # M=1 reduces to MAE
    det = ens[:, :1]
    np.testing.assert_allclose(fair_crps(det, truth), np.abs(det[:, 0] - truth), atol=1e-12)

    # NaN propagation
    ens_nan = ens.copy()
    ens_nan[3, 2] = np.nan
    out_nan = fair_crps(ens_nan, truth)
    assert np.isnan(out_nan[3])
    assert np.isfinite(out_nan[0])


def test_fair_crps_is_unbiased_across_ensemble_sizes() -> None:
    """When members and truth are i.i.d. N(0, 1), E[fair_crps] == 1/sqrt(pi) regardless of M."""
    rng = np.random.default_rng(7)
    n = 15_000
    truth = rng.standard_normal(n)
    ens_small = rng.standard_normal((n, 5))
    ens_large = rng.standard_normal((n, 50))

    c_small = float(np.mean(fair_crps(ens_small, truth)))
    c_large = float(np.mean(fair_crps(ens_large, truth)))
    analytic = 1.0 / np.sqrt(np.pi)  # ~0.56419
    assert abs(c_small - analytic) < 0.015
    assert abs(c_large - analytic) < 0.015
    assert abs(c_small - c_large) < 0.015


def test_brier_score_and_bss_edge_cases() -> None:
    obs = np.array([0, 1, 0, 1, 1], dtype=float)
    assert brier_score(obs, obs) == pytest.approx(0.0)
    assert brier_skill_score(obs, obs) == pytest.approx(1.0)

    clim = np.full_like(obs, np.mean(obs))
    assert brier_skill_score(clim, obs) == pytest.approx(0.0)

    # Degenerate all-zero event -> BS_ref == 0 -> BSS is NaN
    all_zero = np.zeros(5)
    assert np.isnan(brier_skill_score(np.full(5, 0.1), all_zero))

    # Exceedance Brier scores at 6", 12", 24"
    truth = np.array([0.0, 200.0, 400.0, 700.0])
    ens = np.repeat(truth[:, None], 5, axis=1)
    res = exceedance_brier_scores(ens, truth, DEFAULT_SNOW_THRESHOLDS_MM, member_axis=-1)
    for thr in DEFAULT_SNOW_THRESHOLDS_MM:
        assert res[thr]["bs"] == pytest.approx(0.0)
        assert res[thr]["bss"] == pytest.approx(1.0)


def test_rank_histogram_tie_breaking_and_underdispersion() -> None:
    # All-zero dry days should NOT pile into bin 0 thanks to randomized tie-breaking.
    n = 2000
    zeros_ens = np.zeros((n, 9))
    zeros_y = np.zeros(n)
    rh_zero = rank_histogram(zeros_ens, zeros_y, rng=np.random.default_rng(123))
    assert rh_zero["n"] == n
    assert 0.45 < rh_zero["pit_mean"] < 0.55
    assert 0.85 < rh_zero["underdispersion_ratio"] < 1.15

    # Underdispersed ensemble (sigma=0.3 vs truth sigma=1.0) -> U-shaped -> underdispersion_ratio >> 1.5
    rng = np.random.default_rng(99)
    truth = rng.standard_normal(n)
    narrow_ens = rng.normal(0.0, 0.3, size=(n, 10))
    rh_narrow = rank_histogram(narrow_ens, truth, rng=np.random.default_rng(99))
    assert rh_narrow["underdispersion_ratio"] > 2.0


def test_holdout_splits_disjoint_and_complete() -> None:
    df = pd.DataFrame(
        {
            "obs_time_utc": pd.to_datetime(
                ["2024-09-30", "2024-10-01", "2025-02-15", "2026-01-10"], utc=True
            ),
            "resort_slug": ["alta-ski-area", "snowbird", "stowe-mountain-resort", "alta-ski-area"],
            "region": ["wasatch", "wasatch", "green_mountains", "wasatch"],
        }
    )
    wy = water_year(df["obs_time_utc"])
    assert wy.tolist() == [2024, 2025, 2025, 2026]

    rolling = rolling_origin_water_year_splits(df)
    assert len(rolling) == 2
    assert rolling[0].train_mask.tolist() == [True, False, False, False]
    assert rolling[0].train_cutoff_utc == pd.Timestamp("2024-10-01", tz="UTC")

    wy_splits = leave_one_water_year_out(df)
    assert [s.holdout_key for s in wy_splits] == ["WY2024", "WY2025", "WY2026"]
    assert sum(int(s.test_mask.sum()) for s in wy_splits) == len(df)

    resort_splits = leave_one_resort_out(df)
    assert len(resort_splits) == 3
    for s in resort_splits:
        assert not np.any(s.train_mask & s.test_mask)
        assert np.all(s.train_mask | s.test_mask)

    reg_splits = cross_region_splits(df)
    assert {s.holdout_key for s in reg_splits} == {"wasatch", "green_mountains"}

    with pytest.raises(ValueError, match="Leakage detected"):
        HoldoutSplit(
            scheme="bad",
            holdout_key="x",
            train_mask=np.array([True, False]),
            test_mask=np.array([True, True]),
        )


def test_exact_intervals_and_forecast_cutoff() -> None:
    init = pd.Timestamp("2025-01-01", tz="UTC")
    end = init + pd.Timedelta(days=1)
    obs = pd.DataFrame([{"resort_slug": "alta", "obs_time_utc": end, "qsf_mm": 120.0}])
    model = {"resort_slug": "alta", "valid_end_utc": end, "init_time_utc": init,
             "source": "live", "snowfall_mm": 110.0, "window_hours": 24}
    late = dict(model, source="nbm", init_time_utc=init + pd.Timedelta(hours=1))
    shifted = dict(model, valid_end_utc=end + pd.Timedelta(hours=12))
    wrong_window = dict(model, valid_start_utc=end - pd.Timedelta(hours=6))
    harness = VerificationHarness()
    score = harness.score(pd.DataFrame([model, late, shifted, wrong_window]), obs, forecast_cutoff_utc=init)
    assert score.source.tolist() == ["live"]
    assert score.iloc[0]["n"] == 1
    assert score.iloc[0].status == "insufficient_baseline_coverage"
    assert score.iloc[0].n_paired_baseline == 0
    assert score.iloc[0].skill_vs_nbm is None
    early = dict(model, source="nbm", snowfall_mm=100.0)
    paired = harness.score(pd.DataFrame([model, early, late]), obs)
    live = paired[paired.source == "live"].iloc[0]
    assert live.n_paired_baseline == 1
    assert live.skill_vs_nbm == pytest.approx(0.5)


def test_verification_harness_deterministic_and_ensemble() -> None:
    obs = pd.DataFrame(
        {
            "resort_slug": ["alta-ski-area", "alta-ski-area", "stowe-mountain-resort", "stowe-mountain-resort"],
            "region": ["wasatch", "wasatch", "green_mountains", "green_mountains"],
            "obs_time_utc": pd.to_datetime(
                ["2025-01-10", "2025-01-11", "2025-01-10", "2025-01-11"], utc=True
            ),
            "water_year": [2025, 2025, 2025, 2025],
            "qpf_mm": [20.0, 5.0, 15.0, 0.0],
            "qsf_mm": [320.0, 80.0, 180.0, 0.0],
            "slr": [16.0, 16.0, 12.0, np.nan],
            "slr_qc_passed": [True, True, True, False],
        }
    )

    # Deterministic NWS baseline
    fc_det = pd.DataFrame(
        {
            "init_time_utc": pd.to_datetime(
                ["2025-01-09", "2025-01-10", "2025-01-09", "2025-01-10"], utc=True
            ),
            "valid_end_utc": obs["obs_time_utc"],
            "lead_hours": [24, 24, 24, 24],
            "resort_slug": obs["resort_slug"],
            "region": obs["region"],
            "source": "nws",
            "snowfall_mm": [300.0, 100.0, 160.0, 10.0],
            "qpf_mm": [20.0, 6.0, 14.0, 1.0],
            "slr": [15.0, 16.7, 11.4, 10.0],
            "member_id": -1,
        }
    )

    # 3-member ensemble forecast
    ens_rows = []
    for m, offset in enumerate([-20.0, 0.0, 20.0]):
        chunk = fc_det.copy()
        chunk["source"] = "test_ens"
        chunk["member_id"] = m
        chunk["snowfall_mm"] = (obs["qsf_mm"] + offset).clip(lower=0.0)
        chunk["qpf_mm"] = obs["qpf_mm"]
        chunk["slr"] = obs["slr"]
        ens_rows.append(chunk)
    fc_all = pd.concat([fc_det, *ens_rows], ignore_index=True)

    harness = VerificationHarness()
    sc = harness.score(fc_all, obs, group_by=("source", "region"))
    assert len(sc) == 4  # 2 sources x 2 regions

    nws_ut = sc[(sc["source"] == "nws") & (sc["region"] == "wasatch")].iloc[0]
    assert int(nws_ut["n"]) == 2
    assert nws_ut["qsf_mae"] == pytest.approx(20.0)
    assert nws_ut["qsf_crps"] == pytest.approx(20.0)  # deterministic CRPS == MAE
    assert np.isnan(nws_ut["pit_underdispersion"])
    assert int(nws_ut["slr_n"]) == 2

    ens_ut = sc[(sc["source"] == "test_ens") & (sc["region"] == "wasatch")].iloc[0]
    assert ens_ut["qsf_mae"] == pytest.approx(0.0)  # ensemble mean == truth
    assert ens_ut["qsf_crps"] < 10.0
    assert np.isfinite(ens_ut["pit_underdispersion"])

    # Leave-one-resort-out holdout scoring
    splits = leave_one_resort_out(obs)
    sc_ho = harness.score_by_holdout(fc_all, obs, splits, group_by=("source",))
    assert set(sc_ho["holdout_key"]) == {"alta-ski-area", "stowe-mountain-resort"}
    assert len(sc_ho) == 4  # 2 resorts x 2 sources

    # Check deterministic_metrics helper directly on empty input
    empty = deterministic_metrics(np.array([np.nan]), np.array([1.0]))
    assert empty["n"] == 0 and np.isnan(empty["mae"])
