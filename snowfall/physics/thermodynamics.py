"""Vectorized mountain snow thermodynamics: saturation vapor pressure, wet-bulb, and phase."""

from __future__ import annotations

import numpy as np

KELVIN_OFFSET = 273.15
CP_AIR = 1004.67  # J kg^-1 K^-1
EPSILON = 0.62198  # R_d / R_v


def saturation_vapor_pressure_water(t_k: np.ndarray | float) -> np.ndarray:
    """Saturation vapor pressure over liquid water in Pa (Alduchov & Eskridge 1996)."""
    t_c = np.asarray(t_k, dtype=np.float64) - KELVIN_OFFSET
    return 610.94 * np.exp((17.625 * t_c) / (t_c + 243.04))


def saturation_vapor_pressure_ice(t_k: np.ndarray | float) -> np.ndarray:
    """Saturation vapor pressure over ice in Pa (Alduchov & Eskridge 1996)."""
    t_c = np.asarray(t_k, dtype=np.float64) - KELVIN_OFFSET
    return 611.21 * np.exp((22.587 * t_c) / (t_c + 273.86))


def _des_dt_water(t_k: np.ndarray) -> np.ndarray:
    t_c = t_k - KELVIN_OFFSET
    es = saturation_vapor_pressure_water(t_k)
    return es * (17.625 * 243.04) / ((t_c + 243.04) ** 2)


def rh_wrt_ice(
    t_k: np.ndarray | float, rh_water: np.ndarray | float
) -> np.ndarray:
    """Relative humidity with respect to ice (fraction in [0, ~1.5]).

    Accepts `rh_water` as a fraction `[0, 1]` (or percentage `[0, 100]` if max > 1.5).
    """
    tk = np.asarray(t_k, dtype=np.float64)
    rh = np.asarray(rh_water, dtype=np.float64)
    if np.nanmax(rh) > 1.5:
        rh = rh / 100.0
    es_w = saturation_vapor_pressure_water(tk)
    es_i = saturation_vapor_pressure_ice(tk)
    return np.where(tk < KELVIN_OFFSET, rh * (es_w / es_i), rh)


def wet_bulb_stull(t_c: np.ndarray | float, rh_pct: np.ndarray | float) -> np.ndarray:
    """Stull (2011) closed-form wet-bulb approximation in degC (sea-level reference)."""
    tc = np.asarray(t_c, dtype=np.float64)
    rh = np.clip(np.asarray(rh_pct, dtype=np.float64), 1.0, 100.0)
    return (
        tc * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(tc + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * (rh**1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )


def wet_bulb_temperature(
    t_k: np.ndarray | float,
    p_pa: np.ndarray | float,
    rh_water: np.ndarray | float,
    *,
    max_iter: int = 8,
    tol: float = 1e-4,
) -> np.ndarray:
    """Exact Newton-Raphson psychrometric wet-bulb temperature in Kelvin.

    Solves `e_s(T_w) - e - gamma(p, T_w) * (T - T_w) = 0`, where:
        `e = RH * e_{s,w}(T)`,
        `gamma(p, T_w) = c_p * p / (epsilon * L_v(T_w))`,
        `L_v(T_w) = 2.501e6 - 2370 * (T_w - 273.15)`.

    Accounting for mountain pressure `p_pa` (e.g. ~700 hPa at Alta summit vs ~1013 hPa
    at sea level) makes evaporative cooling noticeably stronger at high elevation
    than Stull's sea-level formula.
    """
    tk = np.asarray(t_k, dtype=np.float64)
    p = np.asarray(p_pa, dtype=np.float64)
    rh = np.asarray(rh_water, dtype=np.float64)
    if np.any(np.isfinite(rh)) and np.nanmax(rh) > 1.5:
        rh = rh / 100.0
    rh = np.clip(rh, 1e-4, 1.0)

    tk, p, rh = np.broadcast_arrays(tk, p, rh)
    es_t = saturation_vapor_pressure_water(tk)
    e = rh * es_t

    # Dewpoint lower bound from inverse Magnus formula
    ln_ratio = np.log(np.maximum(e / 610.94, 1e-12))
    td_k = KELVIN_OFFSET + (243.04 * ln_ratio) / (17.625 - ln_ratio)

    # Initial guess via Stull clamped to [td_k, tk]
    tw = np.clip(wet_bulb_stull(tk - KELVIN_OFFSET, rh * 100.0) + KELVIN_OFFSET, td_k, tk)

    for _ in range(max_iter):
        lv = 2.501e6 - 2370.0 * (tw - KELVIN_OFFSET)
        gamma = (CP_AIR * p) / (EPSILON * lv)
        f = saturation_vapor_pressure_water(tw) - e - gamma * (tk - tw)
        df = _des_dt_water(tw) + gamma
        step = f / df
        tw_next = np.clip(tw - step, td_k, tk)
        if np.nanmax(np.abs(tw_next - tw)) < tol:
            tw = tw_next
            break
        tw = tw_next
    return tw


def wet_bulb_snow_level(
    t_k_prof: np.ndarray,
    p_pa_prof: np.ndarray,
    rh_water_prof: np.ndarray,
    z_m_prof: np.ndarray,
    *,
    tw_threshold_c: float = 0.5,
    axis: int = -1,
) -> dict[str, np.ndarray]:
    """Compute wet-bulb snow level (m MSL) and warm-nose diagnostics from vertical profiles.

    Profiles may be ordered either surface-to-top or top-to-surface along `axis`;
    they are sorted by ascending height `z_m_prof` internally.

    Returns dict with:
    - `snow_level_m`: highest elevation where `T_w` crosses `tw_threshold_c` going upward
      (0.0 if entire column is below threshold; NaN if entire column is above threshold).
    - `max_warm_nose_tw_c`: maximum `T_w` (°C) aloft above the lowest level where `T_w <= 0°C`
      (0.0 if no elevated warm nose exists).
    - `warm_nose_depth_m`: thickness (m) of any elevated layer with `T_w > 0°C` above a
      sub-freezing lower layer.
    """
    tk = np.moveaxis(np.asarray(t_k_prof, dtype=np.float64), axis, -1)
    p = np.moveaxis(np.asarray(p_pa_prof, dtype=np.float64), axis, -1)
    rh = np.moveaxis(np.asarray(rh_water_prof, dtype=np.float64), axis, -1)
    z = np.moveaxis(np.asarray(z_m_prof, dtype=np.float64), axis, -1)

    tw_c = wet_bulb_temperature(tk, p, rh) - KELVIN_OFFSET

    # Sort each column by ascending height z
    order = np.argsort(z, axis=-1)
    z_s = np.take_along_axis(z, order, axis=-1)
    tw_s = np.take_along_axis(tw_c, order, axis=-1)

    batch_shape = z_s.shape[:-1]
    n_lev = z_s.shape[-1]
    z_flat = z_s.reshape(-1, n_lev)
    tw_flat = tw_s.reshape(-1, n_lev)
    n_pts = z_flat.shape[0]

    snow_lvl = np.full(n_pts, np.nan, dtype=np.float64)
    max_wn_tw = np.zeros(n_pts, dtype=np.float64)
    wn_depth = np.zeros(n_pts, dtype=np.float64)

    for i in range(n_pts):
        zi = z_flat[i]
        twi = tw_flat[i]
        if not np.any(np.isfinite(twi)):
            continue
        # Walk from top downward to find the highest warm (> threshold) crossing
        warm = twi > tw_threshold_c
        if not np.any(warm):
            snow_lvl[i] = 0.0
        elif np.all(warm):
            snow_lvl[i] = np.nan
        else:
            # Find highest index where warm[k] is True and warm[k+1] is False
            found = False
            for k in range(n_lev - 2, -1, -1):
                if warm[k] and not warm[k + 1]:
                    denom = twi[k] - twi[k + 1]
                    frac = (twi[k] - tw_threshold_c) / denom if abs(denom) > 1e-9 else 0.5
                    snow_lvl[i] = zi[k] + np.clip(frac, 0.0, 1.0) * (zi[k + 1] - zi[k])
                    found = True
                    break
            if not found:
                # Top is warm while surface is cold (deep inversion); snow level undefined/above top
                snow_lvl[i] = float(zi[-1])

        # Warm nose aloft: above the lowest sub-freezing level, check for Tw > 0 C
        cold_idx = np.where(twi <= 0.0)[0]
        if len(cold_idx) > 0:
            k0 = int(cold_idx[0])
            aloft_tw = twi[k0 + 1 :]
            if len(aloft_tw) > 0 and np.any(aloft_tw > 0.0):
                max_wn_tw[i] = float(np.nanmax(aloft_tw))
                # Integrate layer thickness where midpoint Tw > 0
                for k in range(k0, n_lev - 1):
                    if 0.5 * (twi[k] + twi[k + 1]) > 0.0:
                        wn_depth[i] += max(0.0, float(zi[k + 1] - zi[k]))

    return {
        "snow_level_m": snow_lvl.reshape(batch_shape),
        "max_warm_nose_tw_c": max_wn_tw.reshape(batch_shape),
        "warm_nose_depth_m": wn_depth.reshape(batch_shape),
    }


def precip_phase_probability(
    tw_sfc_c: np.ndarray | float,
    max_warm_nose_tw_c: np.ndarray | float = 0.0,
    warm_nose_depth_m: np.ndarray | float = 0.0,
) -> dict[str, np.ndarray]:
    """Smooth thermodynamic probabilities for snow, mix/sleet, and rain.

    Uses surface wet-bulb temperature `T_w` (50% snow/rain transition near +0.5 °C)
    and penalizes pure snow when a warm nose aloft (`max_warm_nose_tw_c > 0.5 °C`
    with depth > 200 m) melts hydrometeors into sleet or freezing rain.
    """
    tw = np.asarray(tw_sfc_c, dtype=np.float64)
    wn_tw = np.maximum(np.asarray(max_warm_nose_tw_c, dtype=np.float64), 0.0)
    wn_dz = np.maximum(np.asarray(warm_nose_depth_m, dtype=np.float64), 0.0)

    # Surface cold-phase probability (logistic centered at +0.5 C, scale 0.6 C)
    p_cold_sfc = 1.0 / (1.0 + np.exp((tw - 0.5) / 0.6))

    # Warm-nose melting factor (0 = no melting aloft, 1 = complete melting aloft)
    melt_energy = wn_tw * (wn_dz / 500.0)
    f_melt_aloft = 1.0 - np.exp(-np.maximum(melt_energy, 0.0))

    p_snow = p_cold_sfc * (1.0 - f_melt_aloft)
    p_rain = (1.0 - p_cold_sfc) * (1.0 - 0.5 * p_cold_sfc)
    p_mix = np.clip(1.0 - p_snow - p_rain, 0.0, 1.0)
    total = np.maximum(p_snow + p_mix + p_rain, 1e-12)
    return {
        "p_snow": p_snow / total,
        "p_mix": p_mix / total,
        "p_rain": p_rain / total,
    }
