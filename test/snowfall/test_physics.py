"""Unit tests for Phase 1 thermodynamics, SLR/compaction, and SnowfallPhysicsDiagnostic."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from earth2studio.models.dx.base import DiagnosticModel
from snowfall.physics.diagnostic import (
    DEFAULT_PRESSURE_LEVELS_HPA,
    OUTPUT_VARIABLES,
    SnowfallPhysicsDiagnostic,
)
from snowfall.physics.slr import (
    dgz_overlap_index,
    fresh_snow_settling_factor,
    riming_penalty,
    slr_cobb,
    slr_kuchera,
    slr_physics_composite,
    wind_compaction_factor,
)
from snowfall.physics.thermodynamics import (
    CP_AIR,
    EPSILON,
    KELVIN_OFFSET,
    precip_phase_probability,
    rh_wrt_ice,
    saturation_vapor_pressure_water,
    wet_bulb_snow_level,
    wet_bulb_temperature,
)
from snowfall.verify.harness import VerificationHarness


def test_wet_bulb_solver_exact_psychrometric_residual_and_altitude_effect() -> None:
    t_k = np.array([276.15, 273.15, 265.15])  # +3 C, 0 C, -8 C
    p_pa = np.array([70_000.0, 85_000.0, 101_325.0])
    rh = np.array([0.50, 0.80, 1.00])

    tw = wet_bulb_temperature(t_k, p_pa, rh)

    # At RH=100%, Tw == T exactly
    assert tw[2] == pytest.approx(t_k[2], abs=1e-4)
    # At RH < 100%, Tw < T
    assert tw[0] < t_k[0]
    assert tw[1] < t_k[1]

    # Verify exact psychrometric balance f(Tw) = e_s(Tw) - e - gamma*(T - Tw) == 0
    lv = 2.501e6 - 2370.0 * (tw - KELVIN_OFFSET)
    gamma = (CP_AIR * p_pa) / (EPSILON * lv)
    residual = saturation_vapor_pressure_water(tw) - rh * saturation_vapor_pressure_water(t_k) - gamma * (t_k - tw)
    np.testing.assert_allclose(residual, 0.0, atol=1e-2)

    # Lower mountain pressure (700 hPa) produces stronger evaporative cooling than sea level
    tw_mtn = float(wet_bulb_temperature(276.15, 70_000.0, 0.40))
    tw_sl = float(wet_bulb_temperature(276.15, 101_325.0, 0.40))
    assert tw_mtn < tw_sl - 0.3

    # Below freezing, RH_ice > RH_water
    assert float(rh_wrt_ice(258.15, 0.85)) > 0.95


def test_wet_bulb_snow_level_and_vermont_warm_nose() -> None:
    p_pa = np.array([1000, 925, 850, 700, 600, 500], dtype=float) * 100.0
    z_m = np.array([100.0, 750.0, 1450.0, 3000.0, 4200.0, 5500.0])
    rh = np.full(6, 0.90)

    # Standard lapse: +4 C at 100 m cooling to -24 C at 5500 m
    t_std = KELVIN_OFFSET + np.array([4.0, 1.0, -2.5, -10.0, -16.0, -24.0])
    res_std = wet_bulb_snow_level(t_std, p_pa, rh, z_m)
    assert 700.0 < float(res_std["snow_level_m"]) < 1300.0
    assert float(res_std["max_warm_nose_tw_c"]) == pytest.approx(0.0)

    # Vermont warm nose: sub-freezing valley (-2 C) with +3 C nose at 850 hPa
    t_wn = KELVIN_OFFSET + np.array([-2.0, 0.5, 3.0, -6.0, -14.0, -22.0])
    res_wn = wet_bulb_snow_level(t_wn, p_pa, rh, z_m)
    assert float(res_wn["max_warm_nose_tw_c"]) > 2.0
    assert float(res_wn["warm_nose_depth_m"]) > 500.0

    # Warm nose aloft must shift phase probability away from pure snow
    phase_cold = precip_phase_probability(-2.0, 0.0, 0.0)
    phase_wn = precip_phase_probability(
        -2.0, float(res_wn["max_warm_nose_tw_c"]), float(res_wn["warm_nose_depth_m"])
    )
    assert float(phase_cold["p_snow"]) > 0.95
    assert float(phase_wn["p_snow"]) < 0.20
    assert float(phase_wn["p_mix"]) > 0.70


def test_slr_wasatch_powder_vs_vermont_dense_and_compaction() -> None:
    p_pa = np.array([1000, 925, 850, 700, 600, 500], dtype=float) * 100.0

    # Cold Wasatch storm: saturated DGZ at 700-600 hPa (-14 to -16 C) with strong lift (-0.8 Pa/s)
    t_ut = KELVIN_OFFSET + np.array([-4.0, -6.0, -9.0, -14.0, -16.0, -24.0])
    rh_ut = np.array([0.80, 0.85, 0.90, 0.95, 0.95, 0.70])
    w_ut = np.array([-0.1, -0.2, -0.3, -0.9, -0.8, -0.2])

    # Warm Vermont storm: -1 C near surface, weak DGZ lift, moist low levels
    t_vt = KELVIN_OFFSET + np.array([-1.0, -2.0, -3.5, -8.0, -14.0, -22.0])
    rh_vt = np.array([0.96, 0.95, 0.94, 0.90, 0.60, 0.50])
    w_vt = np.array([-0.4, -0.6, -0.7, -0.4, -0.05, 0.0])

    dgz_ut = dgz_overlap_index(t_ut, rh_ut, w_ut, p_pa)
    dgz_vt = dgz_overlap_index(t_vt, rh_vt, w_vt, p_pa)
    assert float(dgz_ut["dgz_omega_overlap"]) > float(dgz_vt["dgz_omega_overlap"]) + 0.3

    cobb_ut = float(slr_cobb(t_ut, rh_ut, w_ut, p_pa))
    cobb_vt = float(slr_cobb(t_vt, rh_vt, w_vt, p_pa))
    kuch_ut = float(slr_kuchera(t_ut, p_pa, sfc_p_pa=70_000.0))
    assert cobb_ut > 17.0
    assert cobb_vt < 13.0
    assert kuch_ut > 15.0

    # Wind compaction: sheltered bowl retains higher SLR than exposed ridge at 15 m/s
    assert float(wind_compaction_factor(15.0, shelter_m=100.0)) > float(
        wind_compaction_factor(15.0, shelter_m=-100.0)
    )
    # Riming penalty stronger in warm low-DGZ regime
    assert float(riming_penalty(-1.0, 0.1, 0.95)) < float(riming_penalty(-10.0, 0.8, 0.85))
    # Fresh-snow settling faster at -1 C than -15 C
    assert float(fresh_snow_settling_factor(24.0, -1.0)) < float(fresh_snow_settling_factor(24.0, -15.0))
    assert float(fresh_snow_settling_factor(0.0, -1.0)) == pytest.approx(1.0)

    phys_ut = float(
        slr_physics_composite(
            t_ut, rh_ut, w_ut, p_pa, tw_sfc_c=-10.0, wind_10m_mps=4.0, rh_low_level=0.85
        )
    )
    phys_vt = float(
        slr_physics_composite(
            t_vt, rh_vt, w_vt, p_pa, tw_sfc_c=-1.0, wind_10m_mps=12.0, rh_low_level=0.96
        )
    )
    assert phys_ut > phys_vt + 6.0


def test_snowfall_physics_diagnostic_protocol_and_harness_integration() -> None:
    model = SnowfallPhysicsDiagnostic()
    assert isinstance(model, DiagnosticModel)

    in_vars = list(model.input_coords().coords["variable"].values)
    # Two points: [0] Wasatch powder storm, [1] Green Mountains dense storm
    data = np.zeros((2, len(in_vars)), dtype=np.float32)
    idx = {v: i for i, v in enumerate(in_vars)}

    # Point 0: Wasatch (20 mm QPF = 0.020 m)
    data[0, idx["tp"]] = 0.020
    data[0, idx["t2m"]] = KELVIN_OFFSET - 9.0
    data[0, idx["r2m"]] = 85.0
    data[0, idx["u10m"]] = 3.0
    data[0, idx["v10m"]] = 2.0
    data[0, idx["sp"]] = 72_000.0
    for lvl, tc, r, z, w in zip(
        DEFAULT_PRESSURE_LEVELS_HPA,
        [-4.0, -6.0, -9.0, -14.0, -16.0, -24.0],
        [80, 85, 90, 95, 95, 70],
        [100, 750, 1450, 3000, 4200, 5500],
        [-0.1, -0.2, -0.3, -0.9, -0.8, -0.2],
    ):
        data[0, idx[f"t{lvl}"]] = KELVIN_OFFSET + tc
        data[0, idx[f"r{lvl}"]] = r
        data[0, idx[f"z{lvl}"]] = z * 9.80665
        data[0, idx[f"w{lvl}"]] = w

    # Point 1: Vermont (20 mm QPF = 0.020 m)
    data[1, idx["tp"]] = 0.020
    data[1, idx["t2m"]] = KELVIN_OFFSET - 1.0
    data[1, idx["r2m"]] = 95.0
    data[1, idx["u10m"]] = 9.0
    data[1, idx["v10m"]] = 6.0
    data[1, idx["sp"]] = 88_000.0
    for lvl, tc, r, z, w in zip(
        DEFAULT_PRESSURE_LEVELS_HPA,
        [-1.0, -2.0, -3.5, -8.0, -14.0, -22.0],
        [96, 95, 94, 90, 60, 50],
        [100, 750, 1450, 3000, 4200, 5500],
        [-0.4, -0.6, -0.7, -0.4, -0.05, 0.0],
    ):
        data[1, idx[f"t{lvl}"]] = KELVIN_OFFSET + tc
        data[1, idx[f"r{lvl}"]] = r
        data[1, idx[f"z{lvl}"]] = z * 9.80665
        data[1, idx[f"w{lvl}"]] = w

    x = xr.DataArray(data, dims=("point", "variable"), coords={"point": [0, 1], "variable": in_vars})
    out_sig = model.output_coords(x)
    out = model(x)
    assert out.dims == out_sig.dims
    assert list(out.coords["variable"].values) == list(OUTPUT_VARIABLES)

    # Wasatch QSF should substantially exceed Vermont QSF for identical 20 mm liquid QPF
    qsf_ut = float(out.sel(point=0, variable="qsf_physics_mm"))
    qsf_vt = float(out.sel(point=1, variable="qsf_physics_mm"))
    assert qsf_ut > qsf_vt + 120.0

    # Verify seamless scoring through Phase 0 VerificationHarness
    fc_df = pd.DataFrame(
        {
            "init_time_utc": pd.to_datetime(["2025-01-09", "2025-01-09"], utc=True),
            "valid_end_utc": pd.to_datetime(["2025-01-10", "2025-01-10"], utc=True),
            "lead_hours": [24, 24],
            "resort_slug": ["alta-ski-area", "stowe-mountain-resort"],
            "region": ["wasatch", "green_mountains"],
            "source": "phase1_physics",
            "snowfall_mm": [qsf_ut, qsf_vt],
            "qpf_mm": [20.0, 20.0],
            "slr": [
                float(out.sel(point=0, variable="slr_physics")),
                float(out.sel(point=1, variable="slr_physics")),
            ],
            "member_id": -1,
        }
    )
    obs_df = pd.DataFrame(
        {
            "resort_slug": ["alta-ski-area", "stowe-mountain-resort"],
            "region": ["wasatch", "green_mountains"],
            "obs_time_utc": pd.to_datetime(["2025-01-10", "2025-01-10"], utc=True),
            "water_year": [2025, 2025],
            "qpf_mm": [20.0, 20.0],
            "qsf_mm": [360.0, 170.0],
            "slr": [18.0, 8.5],
            "slr_qc_passed": [True, True],
        }
    )
    sc = VerificationHarness().score(fc_df, obs_df, group_by=("source",))
    assert len(sc) == 1
    assert int(sc.loc[0, "n"]) == 2
    assert sc.loc[0, "qsf_mae"] < 80.0
