"""Above-ground sounding and elevation-specific ensemble regressions."""

import numpy as np
import pandas as pd
import pytest

from snowfall.catalog import load_pilot_catalog
from snowfall.ensemble.elevation import FT_TO_M, downscale_elevation_profile
from snowfall.ml.features import PRESSURE_LEVELS_HPA, compute_sounding_features
from snowfall.physics.thermodynamics import (
    compute_midpoint_profile,
    interpolate_profile_at_elevation,
    wet_bulb_temperature,
)
from snowfall.serve.payload import build_resort_payload


def test_wasatch_underground_levels_and_directional_exposure() -> None:
    row = dict(station_id='ut', region='wasatch', valid_end_utc='2025-01-01',
               sp_pa=72000, t2m_k=268, r2m=1, u10m=2, v10m=0, u700=10, v700=0, tp_mm=10)
    for level, z, tc in zip(PRESSURE_LEVELS_HPA, [100, 750, 1450, 3000, 4200, 5500],
                            [-5, -3, -15, -6, -15, -23], strict=True):
        row.update({f't{level}': 273.15 + tc, f'z{level}': z * 9.80665,
                    f'w{level}': -0.4, f'r{level}': 1.0})
    terrain = pd.DataFrame([{'entity_id': 'ut', **{f'upslope_s{k:02d}': k / 100 for k in range(16)}}])
    out = compute_sounding_features(pd.DataFrame([row, dict(row, t850=285),
                                                  dict(row, sp_pa=59000)]), terrain)
    for key in ('snow_level_m', 'max_warm_nose_tw_c', 'warm_nose_depth_m', 'dgz_depth_hpa',
                'dgz_mean_rh_ice', 'dgz_omega_overlap', 'brunt_vaisala_n', 'froude_num',
                'inversion_strength_c', 'slr_physics'):
        assert out.loc[0, key] == pytest.approx(out.loc[1, key])
    assert out.loc[0, 'dgz_depth_hpa'] == 100
    assert out.loc[0, 'brunt_vaisala_n'] > 0
    assert out.loc[0, 'profile_valid'] and not out.loc[2, 'profile_valid']
    assert out.loc[0, 'wind_sector_exposure'] == pytest.approx(0.12)
    assert out.loc[0, 'directional_upslope_mps'] == pytest.approx(1.2)


def test_interpolate_state_before_solving_wet_bulb() -> None:
    z = np.array([100, 500, 1500])
    t = np.array([310, 270, 278])
    rh = np.array([1, 0.6, 1])
    p = np.array([100000, 95000, 85000])
    mid = compute_midpoint_profile(t - 2, t + 2, rh, rh, p, z, z)
    result = interpolate_profile_at_elevation(1000, mid['t_k'], p, mid['rh'], z, surface_p_pa=96000)
    expected = wet_bulb_temperature(274, np.sqrt(95000.0 * 85000), 0.8)
    assert result['tw_k'] == pytest.approx(expected)


def test_vermont_inversion_reverses_phase() -> None:
    resort = load_pilot_catalog().resorts_by_slug['stowe-mountain-resort']
    elevations = np.array([resort.base_ft, resort.mid_ft, resort.summit_ft]) * FT_TO_M
    args = dict(resort=resort, member_snow_mm=np.array([50]), member_qpf_mm=np.array([10]),
                member_slr=np.array([10]), tw_ref_c=-5, ref_elev_m=elevations[1],
                snow_level_m=elevations[1], wind_gust_mps=4)
    normal = downscale_elevation_profile(**args)['bands']
    inverted = downscale_elevation_profile(
        **args, t_k_prof=np.array([270, 273, 277]), z_m_prof=elevations,
        p_pa_prof=np.array([96000, 92000, 88000]), rh_water_prof=np.ones(3),
    )['bands']
    assert normal['base']['precip_type'] == inverted['summit']['precip_type'] == 'rain'
    assert normal['summit']['precip_type'] == inverted['base']['precip_type'] == 'snow'
    assert inverted['base']['p50_in'] > inverted['summit']['p50_in']


def test_zero_median_wet_tail_survives_window_accumulation() -> None:
    resort = load_pilot_catalog().resorts_by_slug['alta-ski-area']
    init = pd.Timestamp('2025-01-01', tz='UTC')
    rows = [dict(resort_slug=resort.slug, member_id=m, lead_hours=h,
                 valid_end_utc=init + pd.Timedelta(hours=h), snowfall_mm=203.2 if m < 3 else 0,
                 qpf_mm=20.32 if m < 3 else 0, slr=10, tw2m_c=-5, snow_level_m=1500,
                 wind_gust_mps=5) for h in (24, 72) for m in range(10)]
    payload = build_resort_payload(resort, pd.DataFrame(rows), init_time_utc=init,
                                   model_mix_weights={}, feed_ages_hours={})
    for label, p90 in [('24h', 8), ('72h', 16), ('7d', 16), ('15d', 16)]:
        totals = payload['elevations']['mid']['totals'][label]
        assert totals['p50_in'] == 0
        assert totals['p90_in'] == p90
        assert totals['prob_6in'] == 0.3
