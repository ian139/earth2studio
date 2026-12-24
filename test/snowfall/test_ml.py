"""Unit tests for Phase 2 ML feature builder, LightGBM bundle, and out-of-sample CV."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from snowfall.ml.evaluate import evaluate_out_of_sample
from snowfall.ml.features import (
    FEATURE_COLUMNS,
    PRESSURE_LEVELS_HPA,
    build_training_frame,
)
from snowfall.ml.models import SnowfallMLBundle
from snowfall.physics.thermodynamics import KELVIN_OFFSET


def _synthetic_two_region_dataset(n_per_station: int = 45, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    stations = [
        ("766:UT:SNTL", "wasatch", 2800.0, 22.0, 40.0, 1.3),
        ("366:UT:SNTL", "wasatch", 2680.0, 18.0, 20.0, 1.15),
        ("GHCN:USC00435416", "green_mountains", 1200.0, 14.0, -30.0, 1.25),
        ("GHCN:USC00437612", "green_mountains", 410.0, 8.0, 10.0, 0.85),
    ]
    terrain_rows = []
    sounding_rows = []
    event_rows = []

    dates = pd.date_range("2022-11-15", periods=n_per_station, freq="15D", tz="UTC")
    for sid, region, elev, slope, shelter, prior in stations:
        terrain_rows.append(
            {
                "entity_type": "station",
                "entity_id": sid,
                "region": region,
                "dem_elevation_m": elev,
                "slope_deg": slope,
                "aspect_deg": 320.0,
                "grad_z_x": 0.12 if region == "wasatch" else 0.08,
                "grad_z_y": 0.05,
                "shelter_m": shelter,
                "orographic_prior": prior,
            }
        )
        for dt in dates:
            is_ut = region == "wasatch"
            t2m_c = rng.normal(-8.5 if is_ut else -2.0, 3.5)
            r2m = float(np.clip(rng.normal(0.85, 0.10), 0.45, 0.99))
            tp_mm = float(rng.exponential(12.0))
            u10 = float(rng.normal(4.0 if is_ut else 7.0, 2.5))
            v10 = float(rng.normal(2.0, 2.0))
            u700 = float(rng.normal(12.0, 5.0))
            v700 = float(rng.normal(-4.0, 4.0))
            sp_pa = 72_000.0 if is_ut else 88_000.0

            rec: dict[str, object] = {
                "station_id": sid,
                "region": region,
                "obs_time_utc": dt,
                "tp_mm": tp_mm,
                "t2m_k": KELVIN_OFFSET + t2m_c,
                "r2m": r2m,
                "u10m": u10,
                "v10m": v10,
                "sp_pa": sp_pa,
                "u700": u700,
                "v700": v700,
            }
            for lvl, z_base, lapse in zip(
                PRESSURE_LEVELS_HPA,
                [100.0, 750.0, 1450.0, 3000.0, 4200.0, 5500.0],
                [0.0, -2.0, -5.0, -11.0, -16.0, -24.0],
            ):
                rec[f"t{lvl}"] = KELVIN_OFFSET + t2m_c + lapse * 0.6
                rec[f"r{lvl}"] = float(np.clip(r2m + rng.normal(0.0, 0.05), 0.3, 0.99))
                rec[f"z{lvl}"] = z_base * 9.80665
                rec[f"w{lvl}"] = float(-abs(rng.normal(0.4, 0.25))) if lvl in (700, 600) else -0.15
            sounding_rows.append(rec)

            # Synthetic truth with systematic regional QPF + SLR relationship that ML can learn
            true_slr = float(np.clip(12.0 - 0.7 * t2m_c - 0.25 * abs(u10) + rng.normal(0.0, 1.2), 4.0, 26.0))
            is_snow = (t2m_c < 0.8) and (tp_mm > 0.5)
            # Systematic orographic boost (prior) that raw Phase 1 misses
            obs_qpf = tp_mm * prior * (1.0 + 0.02 * max(u700, 0.0))
            obs_qsf = obs_qpf * true_slr if is_snow else 0.0
            wy = dt.year + 1 if dt.month >= 10 else dt.year
            event_rows.append(
                {
                    "station_id": sid,
                    "region": region,
                    "obs_time_utc": dt,
                    "water_year": wy,
                    "qpf_mm": obs_qpf,
                    "precip_measured_mm": obs_qpf,
                    "qsf_mm": obs_qsf,
                    "delta_swe_mm": obs_qpf,
                    "delta_depth_mm": obs_qsf,
                    "slr": true_slr if (is_snow and obs_qpf >= 2.54) else np.nan,
                    "slr_qc_passed": bool(is_snow and obs_qpf >= 2.54),
                    "temp_obs_c": t2m_c,
                    "rh_pct": r2m * 100.0,
                }
            )

    return build_training_frame(
        pd.DataFrame(sounding_rows), pd.DataFrame(event_rows), pd.DataFrame(terrain_rows)
    )


def test_ml_bundle_quantiles_monotonicity_and_persistence(tmp_path: Path) -> None:
    df = _synthetic_two_region_dataset(n_per_station=45)
    assert len(df) == 180
    for col in FEATURE_COLUMNS:
        assert col in df.columns
        assert df[col].notna().all()

    bundle = SnowfallMLBundle(random_state=42).fit(df)
    preds = bundle.predict_quantiles(df)
    assert (preds["slr_p10"] <= preds["slr_p50"] + 1e-9).all()
    assert (preds["slr_p50"] <= preds["slr_p90"] + 1e-9).all()
    assert (preds["qsf_p10_mm"] <= preds["qsf_p50_mm"] + 1e-9).all()
    assert (preds["qsf_p50_mm"] <= preds["qsf_p90_mm"] + 1e-9).all()

    # Verify monotonic constraint on tw2m_c: warmer wet-bulb -> non-increasing predicted SLR
    probe = df.iloc[[0]].copy()
    cold_probe = probe.copy()
    cold_probe["tw2m_c"] = -14.0
    warm_probe = probe.copy()
    warm_probe["tw2m_c"] = -1.0
    assert float(bundle.predict_quantiles(cold_probe)["slr_p50"].iloc[0]) >= float(
        bundle.predict_quantiles(warm_probe)["slr_p50"].iloc[0]
    ) - 1e-6

    # Persistence round-trip
    model_path = tmp_path / "ml_bundle.joblib"
    bundle.save(model_path)
    reloaded = SnowfallMLBundle.load(model_path)
    assert reloaded.metadata["train_cutoff_utc"] == df["obs_time_utc"].max().isoformat()
    assert reloaded.qpf_model is not None
    preds2 = reloaded.predict_quantiles(df.head(10))
    np.testing.assert_allclose(preds["qsf_p50_mm"].head(10), preds2["qsf_p50_mm"], rtol=1e-12)


def test_evaluate_out_of_sample_beats_phase1_across_holdouts() -> None:
    df = _synthetic_two_region_dataset(n_per_station=45)
    results = evaluate_out_of_sample(
        df,
        schemes=("leave_one_water_year_out", "leave_one_resort_out", "cross_region"),
        resort_col="station_id",
        n_members=15,
    )
    assert set(results.keys()) == {
        "leave_one_water_year_out",
        "leave_one_resort_out",
        "cross_region",
    }
    wy_all = results["leave_one_water_year_out"]
    wy_all = wy_all[wy_all["region"] == "ALL"].set_index("source")
    assert wy_all.loc["phase2_ml", "qsf_crps"] < wy_all.loc["phase1_physics", "qsf_crps"]
    assert wy_all.loc["phase2_ml", "qsf_mae"] < wy_all.loc["phase1_physics", "qsf_mae"]
