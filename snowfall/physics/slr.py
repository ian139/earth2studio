"""Vectorized mountain Snow-to-Liquid Ratio (SLR) and compaction physics baselines."""

from __future__ import annotations

import numpy as np

from snowfall.physics.thermodynamics import KELVIN_OFFSET, rh_wrt_ice


def _layer_thickness(p: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Centered pressure spacing, one-sided at the top and lowest valid level."""
    gap = np.where(valid[..., 1:] & valid[..., :-1], np.diff(p), 0.0)
    dp = np.zeros_like(p)
    dp[..., 1:] = gap
    dp[..., :-1] += gap
    dp[..., 1:-1] /= 1 + ((gap[..., :-1] > 0) & (gap[..., 1:] > 0))
    return dp


def dgz_overlap_index(
    t_k_prof: np.ndarray,
    rh_water_prof: np.ndarray,
    omega_pas_prof: np.ndarray,
    p_pa_prof: np.ndarray,
    *,
    surface_p_pa: np.ndarray | float | None = None,
    axis: int = -1,
) -> dict[str, np.ndarray]:
    """Compute Dendritic Growth Zone (-18 C to -12 C) overlap with RH_ice and upward lift.

    When `surface_p_pa` is supplied, subterranean levels (`p_pa > surface_p_pa`) are
    masked out so they cannot contribute to DGZ depth, RH_ice, or lift overlap.

    Returns dict with:
    - `dgz_depth_hpa`: pressure thickness (hPa) of levels in [-18, -12] °C with RH_ice >= 0.85
    - `dgz_mean_rh_ice`: mean RH_ice within the thermal DGZ (NaN if no DGZ levels)
    - `dgz_omega_overlap`: fraction in [0, 1] of column upward lift (`max(-omega, 0)`)
      occurring inside the ice-saturated DGZ.
    """
    tk = np.moveaxis(np.asarray(t_k_prof, dtype=np.float64), axis, -1)
    rh = np.moveaxis(np.asarray(rh_water_prof, dtype=np.float64), axis, -1)
    omega = np.moveaxis(np.asarray(omega_pas_prof, dtype=np.float64), axis, -1)
    p = np.moveaxis(np.asarray(p_pa_prof, dtype=np.float64), axis, -1)
    tk, rh, omega, p = np.broadcast_arrays(tk, rh, omega, p)

    order = np.argsort(p, axis=-1)  # ascending pressure (top to bottom)
    tk_s = np.take_along_axis(tk, order, axis=-1)
    rh_s = np.take_along_axis(rh, order, axis=-1)
    omega_s = np.take_along_axis(omega, order, axis=-1)
    p_s = np.take_along_axis(p, order, axis=-1)

    valid = np.isfinite(tk_s) & np.isfinite(rh_s) & np.isfinite(omega_s) & np.isfinite(p_s)
    if surface_p_pa is not None:
        p_sfc = np.broadcast_to(
            np.asarray(surface_p_pa, dtype=np.float64)[..., None], p_s.shape
        )
        valid = valid & np.isfinite(p_sfc) & (p_s <= p_sfc)

    tc = np.where(valid, tk_s - KELVIN_OFFSET, 0.0)
    rhi_raw = rh_wrt_ice(np.where(valid, tk_s, KELVIN_OFFSET), np.where(valid, rh_s, 0.0))
    rhi = np.where(valid, rhi_raw, 0.0)
    lift = np.where(valid, np.maximum(-omega_s, 0.0), 0.0)  # upward motion (-omega > 0)

    # Layer pressure thickness dp (Pa), zeroed at subterranean / invalid levels
    dp = _layer_thickness(p_s, valid)

    # Smooth Gaussian thermal DGZ weight peaking at -15 C (sigma = 3 C)
    in_dgz_hard = valid & (tc >= -18.0) & (tc <= -12.0)
    w_dgz = np.exp(-0.5 * ((tc + 15.0) / 3.0) ** 2)
    sat_mask = np.clip((rhi - 0.70) / 0.25, 0.0, 1.0)

    dgz_depth_hpa = np.sum(np.where(in_dgz_hard & (rhi >= 0.85), dp, 0.0), axis=-1) / 100.0

    dgz_dp_sum = np.sum(np.where(in_dgz_hard, dp, 0.0), axis=-1)
    dgz_mean_rhi = np.where(
        dgz_dp_sum > 0.0,
        np.sum(np.where(in_dgz_hard, rhi * dp, 0.0), axis=-1) / np.maximum(dgz_dp_sum, 1e-9),
        np.nan,
    )

    total_lift = np.sum(lift * dp, axis=-1)
    dgz_lift = np.sum(lift * dp * w_dgz * sat_mask, axis=-1)
    overlap = np.where(total_lift > 1e-6, dgz_lift / np.maximum(total_lift, 1e-9), 0.0)

    return {
        "dgz_depth_hpa": dgz_depth_hpa,
        "dgz_mean_rh_ice": dgz_mean_rhi,
        "dgz_omega_overlap": np.clip(overlap, 0.0, 1.0),
    }


def slr_kuchera(
    t_k_prof: np.ndarray,
    p_pa_prof: np.ndarray,
    *,
    sfc_p_pa: np.ndarray | float | None = None,
    axis: int = -1,
) -> np.ndarray:
    """Kuchera (2006) max-temperature-in-lowest-500-hPa Snow-to-Liquid Ratio."""
    tk = np.moveaxis(np.asarray(t_k_prof, dtype=np.float64), axis, -1)
    p = np.moveaxis(np.asarray(p_pa_prof, dtype=np.float64), axis, -1)

    if sfc_p_pa is None:
        p_sfc = np.nanmax(p, axis=-1, keepdims=True)
    else:
        p_sfc = np.asarray(sfc_p_pa, dtype=np.float64)[..., None]

    in_layer = (p <= p_sfc) & (p >= (p_sfc - 50_000.0))
    t_max = np.max(np.where(in_layer & np.isfinite(tk), tk, -np.inf), axis=-1)
    if not np.all(np.isfinite(t_max)):
        fallback = np.max(np.where((p <= p_sfc) & np.isfinite(tk), tk, -np.inf), axis=-1)
        t_max = np.where(np.isfinite(t_max), t_max, np.where(np.isfinite(fallback), fallback, np.nan))

    slr = np.where(
        t_max > 271.16,
        12.0 + 2.0 * (271.16 - t_max),
        12.0 + (271.16 - t_max),
    )
    return np.clip(slr, 0.0, 35.0)


def _cobb_layer_slr(t_c: np.ndarray) -> np.ndarray:
    """Piecewise Cobb & Waldstreicher (2005) base crystal-habit SLR curve vs temperature (°C)."""
    # Anchor points (°C -> base SLR): peaks strongly in dendritic zone (-15 C -> 25:1)
    xp = np.array([-35.0, -25.0, -20.0, -18.0, -15.0, -12.0, -10.0, -6.0, -2.0, 0.0, 2.0])
    fp = np.array([7.0, 9.0, 12.0, 18.0, 25.0, 18.0, 13.0, 11.0, 9.0, 6.0, 0.0])
    return np.interp(t_c, xp, fp)


def slr_cobb(
    t_k_prof: np.ndarray,
    rh_water_prof: np.ndarray,
    omega_pas_prof: np.ndarray,
    p_pa_prof: np.ndarray,
    *,
    sfc_p_pa: np.ndarray | float | None = None,
    axis: int = -1,
) -> np.ndarray:
    """Layer-by-layer Cobb & Waldstreicher (2005) vertical-velocity-weighted SLR.

    Weights each saturated layer's crystal-habit SLR by upward vertical motion
    `max(-omega, 0) * dp * sat_weight`. Falls back to Kuchera where column lift is negligible.
    """
    tk = np.moveaxis(np.asarray(t_k_prof, dtype=np.float64), axis, -1)
    rh = np.moveaxis(np.asarray(rh_water_prof, dtype=np.float64), axis, -1)
    omega = np.moveaxis(np.asarray(omega_pas_prof, dtype=np.float64), axis, -1)
    p = np.moveaxis(np.asarray(p_pa_prof, dtype=np.float64), axis, -1)

    tk, rh, omega, p = np.broadcast_arrays(tk, rh, omega, p)
    order = np.argsort(p, axis=-1)
    tk_s = np.take_along_axis(tk, order, axis=-1)
    rh_s = np.take_along_axis(rh, order, axis=-1)
    omega_s = np.take_along_axis(omega, order, axis=-1)
    p_s = np.take_along_axis(p, order, axis=-1)

    valid = np.isfinite(tk_s) & np.isfinite(rh_s) & np.isfinite(omega_s) & np.isfinite(p_s)
    if sfc_p_pa is not None:
        valid &= p_s <= np.asarray(sfc_p_pa)[..., None]
    tc = np.where(valid, tk_s - KELVIN_OFFSET, 0.0)
    rhi = rh_wrt_ice(np.where(valid, tk_s, KELVIN_OFFSET), np.where(valid, rh_s, 0.0))
    dp = _layer_thickness(p_s, valid)

    layer_slr = _cobb_layer_slr(tc)
    lift = np.maximum(-omega_s, 0.0)
    sat_w = np.clip((rhi - 0.65) / 0.30, 0.0, 1.0)
    weights = np.where(valid, lift * dp * sat_w, 0.0)

    w_sum = np.sum(weights, axis=-1)
    cobb = np.sum(layer_slr * weights, axis=-1) / np.maximum(w_sum, 1e-12)
    fallback = slr_kuchera(tk, p, sfc_p_pa=sfc_p_pa, axis=-1)
    return np.clip(np.where(w_sum > 1e-4, cobb, fallback), 0.0, 35.0)


def wind_compaction_factor(
    wind_10m_mps: np.ndarray | float,
    shelter_m: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Multiplicative SLR reduction from mechanical crystal fracturing in wind (in (0.45, 1.0]).

    Sheltered bowls (`shelter_m > 0`) experience weaker effective wind than exposed crests.
    """
    u = np.maximum(np.asarray(wind_10m_mps, dtype=np.float64), 0.0)
    shelter = np.asarray(shelter_m, dtype=np.float64)
    # Reduce effective wind up to 25% in deep sheltered bowls, boost up to 15% on exposed ridges
    shelter_mod = np.clip(1.0 - 0.002 * shelter, 0.75, 1.15)
    u_eff = u * shelter_mod
    # Below 4 m/s minimal fracturing; above 4 m/s exponential decay toward 0.45 floor
    excess = np.maximum(u_eff - 4.0, 0.0)
    return 0.45 + 0.55 * np.exp(-0.07 * excess)


def riming_penalty(
    tw_sfc_c: np.ndarray | float,
    dgz_omega_overlap: np.ndarray | float,
    rh_low_level: np.ndarray | float = 0.85,
) -> np.ndarray:
    """Multiplicative SLR reduction from supercooled liquid water riming (in [0.65, 1.0]).

    Riming is strongest in warm maritime/orographic storms (-4 to 0 °C) with moist low levels
    and weak DGZ overlap (classic Vermont / Pacific Northwest dense snow).
    """
    tw = np.asarray(tw_sfc_c, dtype=np.float64)
    dgz = np.clip(np.asarray(dgz_omega_overlap, dtype=np.float64), 0.0, 1.0)
    rh = np.asarray(rh_low_level, dtype=np.float64)
    if np.any(np.isfinite(rh)) and np.nanmax(rh) > 1.5:
        rh = rh / 100.0
    rh = np.clip(rh, 0.0, 1.0)

    # Warm-layer riming susceptibility peaks between -4 C and 0 C
    warm_factor = np.clip((tw + 6.0) / 6.0, 0.0, 1.0)
    moist_factor = np.clip((rh - 0.70) / 0.30, 0.0, 1.0)
    penalty = 0.35 * warm_factor * moist_factor * (1.0 - dgz)
    return np.clip(1.0 - penalty, 0.65, 1.0)


def fresh_snow_settling_factor(
    dt_hours: np.ndarray | float,
    temp_c: np.ndarray | float,
) -> np.ndarray:
    """Multiplicative depth retention factor after `dt_hours` of metamorphic settling.

    Based on Anderson (1976) / Jordan (1991) destructive metamorphism rate:
    faster settling near 0 °C, slower in cold continental powder (-15 °C).
    Returns value in `(0.65, 1.0]` (`1.0` at `dt_hours == 0`).
    """
    dt = np.maximum(np.asarray(dt_hours, dtype=np.float64), 0.0)
    tc = np.asarray(temp_c, dtype=np.float64)
    # Hourly settling rate (~0.015/hr at 0 C, ~0.005/hr at -15 C)
    rate_per_hr = 0.015 * np.exp(0.075 * np.minimum(tc, 0.0))
    return 0.65 + 0.35 * np.exp(-rate_per_hr * dt)


def slr_physics_composite(
    t_k_prof: np.ndarray,
    rh_water_prof: np.ndarray,
    omega_pas_prof: np.ndarray,
    p_pa_prof: np.ndarray,
    *,
    tw_sfc_c: np.ndarray | float,
    wind_10m_mps: np.ndarray | float,
    rh_low_level: np.ndarray | float = 0.85,
    shelter_m: np.ndarray | float = 0.0,
    settling_hours: float = 0.0,
    sfc_p_pa: np.ndarray | float | None = None,
    axis: int = -1,
) -> np.ndarray:
    """Phase 1 physics baseline SLR: Cobb base modified by wind, riming, and optional settling."""
    base = slr_cobb(
        t_k_prof, rh_water_prof, omega_pas_prof, p_pa_prof, sfc_p_pa=sfc_p_pa, axis=axis
    )
    dgz = dgz_overlap_index(
        t_k_prof,
        rh_water_prof,
        omega_pas_prof,
        p_pa_prof,
        surface_p_pa=sfc_p_pa,
        axis=axis,
    )["dgz_omega_overlap"]
    f_wind = wind_compaction_factor(wind_10m_mps, shelter_m=shelter_m)
    f_rime = riming_penalty(tw_sfc_c, dgz, rh_low_level=rh_low_level)
    f_settle = fresh_snow_settling_factor(settling_hours, tw_sfc_c)
    return np.clip(base * f_wind * f_rime * f_settle, 0.0, 35.0)
