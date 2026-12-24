"""Unit tests for Milestone 3 ablation harness (`snowfall/ablation.py`)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from snowfall.ablation import (
    CORRDIFF_PRESSURE_HYBRID_LEVELS,
    corrdiff_hybrid_to_sounding_row,
    evaluate_ablation_candidates,
    run_atlas_crps_storm_ablation,
    run_corrdiff_storm_ablation,
    select_heldout_wy2025_storms,
    sounding_rows_to_physics_dataarray,
)
from snowfall.catalog import PilotStation
from snowfall.ml.features import PRESSURE_LEVELS_HPA, compute_sounding_features
from snowfall.physics.diagnostic import OUTPUT_VARIABLES, SnowfallPhysicsDiagnostic


def _make_sample_corrdiff_point(*, refc_dbz: float = 28.0) -> dict[str, float]:
    """Build a realistic winter-storm CorrDiff-ERA5-HRRR hybrid-level point."""
    # Pressure decreases from 850 hPa at hybrid level 1 up to 420 hPa at hybrid level 20
    # (typical for a high-elevation Wasatch station).
    pressures_pa = np.linspace(86000.0, 42000.0, len(CORRDIFF_PRESSURE_HYBRID_LEVELS))
    temps_k = np.linspace(269.0, 240.0, len(CORRDIFF_PRESSURE_HYBRID_LEVELS))
    q_kg_kg = np.linspace(0.0026, 0.0004, len(CORRDIFF_PRESSURE_HYBRID_LEVELS))
    # Geopotential height in meters (converted internally to geopotential m^2/s^2)
    z_m = np.linspace(1450.0, 6800.0, len(CORRDIFF_PRESSURE_HYBRID_LEVELS))
    u_mps = np.linspace(4.0, 22.0, len(CORRDIFF_PRESSURE_HYBRID_LEVELS))
    v_mps = np.linspace(-2.0, -8.0, len(CORRDIFF_PRESSURE_HYBRID_LEVELS))

    pt: dict[str, float] = {
        "t2m": 268.5,
        "u10m": 5.0,
        "v10m": -3.0,
        "mslp": 101200.0,
        "refc": refc_dbz,
    }
    for i, lvl in enumerate(CORRDIFF_PRESSURE_HYBRID_LEVELS):
        pt[f"p{lvl}hl"] = float(pressures_pa[i])
        pt[f"t{lvl}hl"] = float(temps_k[i])
        pt[f"q{lvl}hl"] = float(q_kg_kg[i])
        pt[f"Z{lvl}hl"] = float(z_m[i])
        pt[f"u{lvl}hl"] = float(u_mps[i])
        pt[f"v{lvl}hl"] = float(v_mps[i])
    return pt


def _make_synthetic_obs_and_forecasts(
    *,
    cand_error_scale: float,
    source: str,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create paired WY2025 ground-truth observations and 10-member ensemble forecasts."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-05", periods=16, freq="3D", tz="UTC")
    resorts = [
        ("alta", "wasatch"),
        ("snowbird", "wasatch"),
        ("stowe", "green_mountains"),
        ("jay-peak", "green_mountains"),
    ]

    obs_rows = []
    fc_rows = []
    for dt in dates:
        for slug, region in resorts:
            truth_qsf = float(rng.choice([0.0, 40.0, 120.0, 220.0, 360.0]))
            truth_qpf = truth_qsf / 12.0 if truth_qsf > 0 else 0.0
            obs_rows.append(
                {
                    "resort_slug": slug,
                    "region": region,
                    "obs_time_utc": dt,
                    "water_year": 2025,
                    "qpf_mm": truth_qpf,
                    "qsf_mm": truth_qsf,
                    "slr": 12.0 if truth_qsf > 0 else np.nan,
                    "slr_qc_passed": truth_qsf > 0,
                }
            )
            for m in range(10):
                noise = float(rng.normal(0.0, cand_error_scale))
                pred_qsf = max(0.0, truth_qsf + noise)
                fc_rows.append(
                    {
                        "init_time_utc": dt - pd.Timedelta(hours=24),
                        "valid_start_utc": dt - pd.Timedelta(hours=24),
                        "valid_end_utc": dt,
                        "window_hours": 24,
                        "lead_hours": 24,
                        "resort_slug": slug,
                        "region": region,
                        "source": source,
                        "snowfall_mm": pred_qsf,
                        "qpf_mm": pred_qsf / 12.0,
                        "slr": 12.0,
                        "member_id": m,
                    }
                )
    return pd.DataFrame(obs_rows), pd.DataFrame(fc_rows)


def test_select_heldout_wy2025_storms_balanced_regions() -> None:
    """Selects top n_per_region storm days strictly from WY2025 for both regions."""
    # WY2024 events (must be excluded even with huge qsf_mm)
    rows = [
        {
            "station_id": "766:UT:SNTL",
            "region": "wasatch",
            "obs_time_utc": pd.Timestamp(f"2024-02-0{d}T12:00:00Z"),
            "water_year": 2024,
            "qpf_mm": 60.0,
            "qsf_mm": 900.0,
        }
        for d in range(1, 6)
    ]

    # WY2025 events: 12 storm days in Wasatch and 12 in Green Mountains
    for i in range(12):
        day_w = pd.Timestamp("2024-12-01T12:00:00Z") + pd.Timedelta(days=i * 5)
        rows.append(
            {
                "station_id": "766:UT:SNTL",
                "region": "wasatch",
                "obs_time_utc": day_w,
                "qpf_mm": 10.0 + i * 2.0,
                "qsf_mm": 100.0 + i * 35.0,
            }
        )
        # Second station on same day with smaller qsf_mm to test regional max aggregation
        rows.append(
            {
                "station_id": "366:UT:SNTL",
                "region": "wasatch",
                "obs_time_utc": day_w,
                "qpf_mm": 5.0 + i,
                "qsf_mm": 50.0 + i * 10.0,
            }
        )
        day_g = pd.Timestamp("2025-01-02T12:00:00Z") + pd.Timedelta(days=i * 4)
        rows.append(
            {
                "station_id": "2040:VT:SCAN",
                "region": "green_mountains",
                "obs_time_utc": day_g,
                "qpf_mm": 8.0 + i * 1.5,
                "qsf_mm": 80.0 + i * 25.0,
            }
        )

    events_df = pd.DataFrame(rows)
    storms = select_heldout_wy2025_storms(events_df, n_per_region=8)

    assert len(storms) == 16
    assert set(storms["water_year"].unique()) == {2025}
    assert (storms["region"] == "wasatch").sum() == 8
    assert (storms["region"] == "green_mountains").sum() == 8

    # Verify descending order of max_qsf_mm within each region
    for region in ("wasatch", "green_mountains"):
        sub = storms[storms["region"] == region]
        assert list(sub["storm_rank"]) == list(range(1, 9))
        assert sub["max_qsf_mm"].is_monotonic_decreasing

    # Wasatch top storm must be day i=11 (100 + 11*35 = 485 mm) with 2 stations
    top_wasatch = storms[storms["region"] == "wasatch"].iloc[0]
    assert top_wasatch["max_qsf_mm"] == pytest.approx(485.0)
    assert int(top_wasatch["n_stations"]) == 2


def test_corrdiff_hybrid_to_sounding_row_and_physics_diagnostic() -> None:
    """Interpolates hybrid levels to 1000..500 hPa and executes SnowfallPhysicsDiagnostic cleanly."""
    station = PilotStation(
        station_id="766:UT:SNTL",
        network="SNOTEL",
        name="Snowbird",
        region="wasatch",
        lat=40.56,
        lon=-111.66,
        elevation_ft=9170.0,
        linked_resorts=("snowbird", "alta"),
    )
    pt_strong = _make_sample_corrdiff_point(refc_dbz=30.0)
    pt_weak = _make_sample_corrdiff_point(refc_dbz=0.0)

    row_strong = corrdiff_hybrid_to_sounding_row(
        pt_strong,
        base_qpf_mm=25.4,
        station=station,
        obs_time_utc="2025-02-14T12:00:00Z",
    )
    row_weak = corrdiff_hybrid_to_sounding_row(
        pt_weak,
        base_qpf_mm=25.4,
        station=station,
        obs_time_utc="2025-02-14T12:00:00Z",
    )

    # All canonical pressure levels 1000..500 hPa must be present and finite
    for lvl in PRESSURE_LEVELS_HPA:
        for prefix in ("t", "r", "z", "w"):
            key = f"{prefix}{lvl}"
            assert key in row_strong
            assert np.isfinite(row_strong[key])
        assert 0.0 <= row_strong[f"r{lvl}"] <= 1.0

    # Geopotential must increase strictly with height (1000 hPa -> 500 hPa)
    z_profile = [row_strong[f"z{lvl}"] for lvl in PRESSURE_LEVELS_HPA]
    assert all(z_profile[i] < z_profile[i + 1] for i in range(len(z_profile) - 1))

    # Stronger reflectivity produces stronger upward motion (more negative omega) in DGZ
    assert row_strong["w700"] < row_weak["w700"]
    assert row_weak["w700"] == pytest.approx(0.0)

    # Execute SnowfallPhysicsDiagnostic end-to-end on the converted sounding rows
    diag = SnowfallPhysicsDiagnostic()
    da_in = sounding_rows_to_physics_dataarray([row_strong, row_weak])
    da_out = diag(da_in)

    assert tuple(da_out.coords["variable"].values) == OUTPUT_VARIABLES
    assert da_out.shape == (2, len(OUTPUT_VARIABLES))
    assert np.all(np.isfinite(da_out.values))

    out_vars = {str(v): i for i, v in enumerate(da_out.coords["variable"].values)}
    # Cold winter profile with 25.4 mm QPF should yield high P(snow) and positive QSF
    assert float(da_out.values[0, out_vars["p_snow"]]) > 0.8
    assert float(da_out.values[0, out_vars["qsf_physics_mm"]]) > 100.0
    assert float(da_out.values[0, out_vars["dgz_overlap"]]) >= float(
        da_out.values[1, out_vars["dgz_overlap"]]
    )

    # Also verify compatibility with Phase 2 ML feature pipeline
    terrain_df = pd.DataFrame(
        [
            {
                "entity_id": station.station_id,
                "dem_elevation_m": 2795.0,
                "slope_deg": 18.0,
                "aspect_deg": 310.0,
                "grad_z_x": 0.1,
                "grad_z_y": -0.05,
                "shelter_m": 40.0,
                "orographic_prior": 1.2,
            }
        ]
    )
    feats = compute_sounding_features(pd.DataFrame([row_strong]), terrain_df)
    assert len(feats) == 1
    assert np.isfinite(feats["slr_physics"].iloc[0])


def test_evaluate_ablation_candidates_decision_gate() -> None:
    """Emits earns_blend_weight=True when beating frozen Phase 2/3 CRPS and False otherwise."""
    obs_df, good_fc = _make_synthetic_obs_and_forecasts(
        cand_error_scale=6.0, source="atlas_crps", seed=7
    )
    _, weak_fc = _make_synthetic_obs_and_forecasts(
        cand_error_scale=45.0, source="corrdiff_era5_hrrr", seed=11
    )
    candidates = pd.concat([good_fc, weak_fc], ignore_index=True)

    # Frozen Phase 2/3 scorecard (15.02 / 14.60 mm fair CRPS)
    baseline_scorecard = pd.DataFrame(
        [
            {
                "source": "phase2_ml",
                "region": "ALL",
                "qsf_crps": 15.02,
                "qsf_mae": 21.0,
                "bss_6in": 0.50,
                "bss_12in": 0.42,
            },
            {
                "source": "phase3_emos",
                "region": "ALL",
                "qsf_crps": 14.60,
                "qsf_mae": 20.5,
                "bss_6in": 0.52,
                "bss_12in": 0.44,
            },
        ]
    )

    decision_df = evaluate_ablation_candidates(candidates, obs_df, baseline_scorecard)
    assert not decision_df.empty
    assert "earns_blend_weight" in decision_df.columns
    assert "delta_crps_mm" in decision_df.columns
    assert "recommendation" in decision_df.columns

    all_rows = decision_df[decision_df["region"] == "ALL"].set_index("source")
    # Strong candidate beats 14.60 * 0.99 = 14.454 mm and maintains BSS_6in
    assert bool(all_rows.loc["atlas_crps", "earns_blend_weight"]) is True
    assert float(all_rows.loc["atlas_crps", "delta_crps_mm"]) < 0.0
    assert all_rows.loc["atlas_crps", "baseline_source"] == "phase3_emos"
    assert "INCLUDE" in str(all_rows.loc["atlas_crps", "recommendation"])

    # Weak candidate has much worse CRPS -> must be rejected
    assert bool(all_rows.loc["corrdiff_era5_hrrr", "earns_blend_weight"]) is False
    assert float(all_rows.loc["corrdiff_era5_hrrr", "delta_crps_mm"]) > 0.0
    assert "EXCLUDE" in str(all_rows.loc["corrdiff_era5_hrrr", "recommendation"])


def test_runners_handle_empty_storms_and_missing_optional_deps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runners return empty canonical frames on empty input and raise actionable errors if deps missing."""
    import sys

    empty_storms = pd.DataFrame(columns=["region", "storm_date_utc", "obs_time_utc", "max_qsf_mm"])
    assert run_atlas_crps_storm_ablation(empty_storms).empty
    assert run_corrdiff_storm_ablation(empty_storms).empty

    one_storm = pd.DataFrame(
        [
            {
                "region": "wasatch",
                "storm_date_utc": pd.Timestamp("2025-02-14T00:00:00Z"),
                "obs_time_utc": pd.Timestamp("2025-02-14T12:00:00Z"),
                "water_year": 2025,
                "max_qsf_mm": 350.0,
            }
        ]
    )
    # Simulate missing optional model modules so the test never triggers live checkpoint downloads.
    monkeypatch.setitem(sys.modules, "earth2studio.models.px.atlas_crps", None)
    monkeypatch.setitem(sys.modules, "earth2studio.models.dx.corrdiff_era5_hrrr", None)

    with pytest.raises((ImportError, RuntimeError), match="Colab|atlas|physicsnemo"):
        run_atlas_crps_storm_ablation(one_storm, n_members=1)

    with pytest.raises((ImportError, RuntimeError), match="Colab|corrdiff|physicsnemo|natten"):
        run_corrdiff_storm_ablation(one_storm, n_members=1)
