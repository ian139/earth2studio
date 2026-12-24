"""Unit and invariant tests for snowfall v3 (Stages 2-5)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from snowfall.v3.honest_range import (
    CLIMATE_GROUPS,
    apply_honest_range_table,
    fit_honest_range_table,
)
from snowfall.v3.metrics_v3 import (
    assert_monotonic_windows,
    enforce_window_monotonicity,
    region_verdict,
    storm_block_skill_ci,
)
from snowfall.v3.splits_v3 import assign_split_column

V3_DIR = Path(__file__).resolve().parent


def test_no_machine_specific_paths_in_v3() -> None:
    """Rule 10: zero /Users/ian or machine-specific paths anywhere in snowfall/v3/."""
    bad = []
    for py in sorted(V3_DIR.glob("*.py")):
        if py.name == "test_v3.py":
            continue
        txt = py.read_text(encoding="utf-8")
        if "/Users/" in txt or "/home/" in txt:
            bad.append(py.name)
    assert not bad, f"Hardcoded user paths found in: {bad}"


def test_splits_v3_zero_leakage() -> None:
    """Rule 2: previously_used never in sealed_test; sealed_stations never in dev; WY2023 never in dev."""
    splits = {
        "sealed_winter_wy": 2023,
        "dev_winters": [2022, 2024, 2025, 2026],
        "previously_used_station_ids": ["USED1"],
        "sealed_station_ids": ["SEAL1"],
    }
    df = pd.DataFrame(
        {
            "station_id": ["USED1", "USED1", "DEV1", "DEV1", "SEAL1", "SEAL1"],
            "water_year": [2023, 2024, 2023, 2024, 2023, 2024],
        }
    )
    sp = assign_split_column(df, splits)
    assert list(sp) == ["excluded", "dev", "sealed_test", "dev", "sealed_test", "sealed_test"]


def test_honest_range_eb_shrinkage_and_monotonicity() -> None:
    """EB table shrinks sparse regions toward climate group and keeps totals monotonic."""
    rng = np.random.default_rng(7)
    rows = []
    for w in (1, 3, 7, 11):
        for i in range(120):
            reg = "wasatch" if i < 100 else "canadian_rockies"
            nbm = float(rng.exponential(2.0 * np.sqrt(w)))
            obs = max(0.0, nbm * 1.15 + rng.normal(0.0, 1.0 * np.sqrt(w)))
            rows.append(
                {
                    "station_id": f"S{i%6}",
                    "init_time_utc": pd.Timestamp("2024-01-01T12:00:00Z") + pd.Timedelta(days=i % 20),
                    "region": reg,
                    "climate_group": CLIMATE_GROUPS[reg],
                    "window_days": w,
                    "nbm_total_in": nbm,
                    "obs_total_in": obs,
                }
            )
    df = pd.DataFrame(rows)
    preds = []
    for w in (1, 3, 7, 11):
        sub = df[df["window_days"] == w]
        tbl = fit_honest_range_table(sub, window_days=w, mode="eb", shrink_k=60.0)
        assert "canadian_rockies" in tbl["borrowed_regions"]
        assert "wasatch" not in tbl["borrowed_regions"]
        preds.append(apply_honest_range_table(tbl, sub))
    full = enforce_window_monotonicity(pd.concat(preds, ignore_index=True))
    assert_monotonic_windows(full)


def test_storm_block_bootstrap_ci_detects_clear_win() -> None:
    """Bootstrap CI returns strictly positive interval when candidate clearly beats reference."""
    ve = pd.date_range("2023-01-01", periods=100, freq="D", tz="UTC")
    c_ref = np.full(100, 2.0)
    c_cand = np.full(100, 1.2)
    pt, lo, hi, nb = storm_block_skill_ci(c_cand, c_ref, pd.Series(ve), n_boot=500)
    assert nb >= 10
    assert pt == pytest.approx(0.4, abs=1e-6)
    assert lo > 0.35 and hi < 0.45


def test_region_verdict_rules() -> None:
    df_win = pd.DataFrame(
        {
            "n_pairs": [100, 100, 100, 100],
            "n_snow_days": [30, 40, 50, 60],
            "n_blocks": [10, 10, 10, 10],
            "ci_lo_vs_site_current": [0.05, 0.08, 0.12, 0.04],
            "ci_hi_vs_site_current": [0.20, 0.25, 0.28, 0.19],
        }
    )
    assert region_verdict(df_win, ref_name="site_current") == "better"
    assert region_verdict(df_win, ref_name="site_current", is_borrowed=True) == "not enough data"

    df_loss = df_win.copy()
    df_loss["ci_lo_vs_site_current"] = [-0.20, -0.15, -0.10, -0.02]
    df_loss["ci_hi_vs_site_current"] = [-0.05, -0.03, 0.04, 0.08]
    assert region_verdict(df_loss, ref_name="site_current") == "worse"

    df_tie = df_win.copy()
    df_tie["ci_lo_vs_site_current"] = [-0.05, -0.04, -0.06, -0.02]
    df_tie["ci_hi_vs_site_current"] = [0.08, 0.09, 0.07, 0.10]
    assert region_verdict(df_tie, ref_name="site_current") == "no clear difference"


def test_predict_resorts_v3_and_frozen_artifact() -> None:
    """Verify frozen_model_v3 integrity, routing, monotonicity, and graceful fallbacks."""
    import hashlib
    from snowfall.v3.freeze_v3 import FROZEN_V3_JOBLIB, FROZEN_V3_MANIFEST
    from snowfall.v3.inference_api import predict_resorts_v3

    if not FROZEN_V3_JOBLIB.exists() or not FROZEN_V3_MANIFEST.exists():
        pytest.skip("frozen_model_v3 artifact not present locally")

    manifest = json.loads(FROZEN_V3_MANIFEST.read_text(encoding="utf-8"))
    sha = hashlib.sha256(FROZEN_V3_JOBLIB.read_bytes()).hexdigest()
    assert sha == manifest["joblib_sha256"]
    assert manifest["routing"]["quebec"] == "s3_eb_rel_k60"
    assert manifest["routing"]["northern_rockies"] == "h6_blend_tree_emos_s3"
    assert manifest["routing"]["wasatch"] == "h4_nbm_hrrr_gfs_gefs"

    init = pd.Timestamp("2026-12-24T12:00:00Z")
    resorts_df = pd.DataFrame(
        [
            {"station_id": "r-ut", "region": "wasatch", "elevation_ft": 8500.0, "nbm_elev_ft": 7500.0},
            {"station_id": "r-qc", "region": "quebec", "elevation_ft": 1800.0, "nbm_elev_ft": 1600.0},
            {"station_id": "r-nr", "region": "northern_rockies", "elevation_ft": 7200.0, "nbm_elev_ft": 6400.0},
        ]
    )
    nbm_rows = []
    for sid in ("r-ut", "r-qc", "r-nr"):
        for d in range(1, 12):
            nbm_rows.append(
                {
                    "station_id": sid, "init_time_utc": init, "lead_hours": 24 * d,
                    "nbm_snow_in": 1.5, "nbm_qpf_in": 0.15, "nbm_t2m_c": -4.0,
                    "nbm_slr": 11.0, "nbm_snow_level_ft": 6000.0, "nbm_gust_mph": 15.0,
                    "nbm_p10_in": 0.8 if d <= 2 else np.nan,
                    "nbm_p50_in": 1.5 if d <= 2 else np.nan,
                    "nbm_p90_in": 2.4 if d <= 2 else np.nan,
                }
            )
    nbm_df = pd.DataFrame(nbm_rows)

    # 1. NBM-only call falls back cleanly for ML regions
    out_nbm = predict_resorts_v3(nbm_df, resorts_df, model_path=FROZEN_V3_JOBLIB, extra_models=None)
    assert len(out_nbm) == 12
    assert_monotonic_windows(out_nbm)
    assert set(out_nbm[out_nbm["region"] == "quebec"]["routed_model"]) == {"s3_eb_rel_k60"}
    assert set(out_nbm[out_nbm["region"] == "wasatch"]["routed_model"]) == {"s3_eb_rel_k60_fallback"}

    # 2. Missing model path falls back cleanly to site_current
    out_miss = predict_resorts_v3(nbm_df, resorts_df, model_path=Path("/nonexistent/v3.joblib"))
    assert len(out_miss) == 12
    assert_monotonic_windows(out_miss)
    assert set(out_miss["routed_model"]) == {"site_current_fallback"}

