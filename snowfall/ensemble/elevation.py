"""Base / mid / summit elevation profile downscaling for ski resorts."""

from __future__ import annotations

from typing import Any

import numpy as np

from snowfall.catalog import PilotResort
from snowfall.physics.thermodynamics import (
    interpolate_profile_at_elevation,
    precip_phase_probability,
)
from snowfall.verify.metrics import INCHES_TO_MM

FT_TO_M = 0.3048
EXCEEDANCE_THRESHOLDS_IN: tuple[int, ...] = (3, 6, 12, 24)


def _precip_type_label(p_snow: float, p_mix: float, p_rain: float) -> str:
    if p_snow >= 0.65:
        return "snow"
    if p_rain >= 0.65:
        return "rain"
    return "mix"


def _risk_level(value: float, low_thr: float, high_thr: float) -> str:
    if value >= high_thr:
        return "high"
    if value >= low_thr:
        return "moderate"
    return "low"


def downscale_elevation_profile(
    resort: PilotResort,
    member_snow_mm: np.ndarray,
    member_qpf_mm: np.ndarray,
    member_slr: np.ndarray,
    *,
    tw_ref_c: float,
    ref_elev_m: float,
    snow_level_m: float,
    wind_gust_mps: float,
    max_warm_nose_tw_c: float = 0.0,
    warm_nose_depth_m: float = 0.0,
    lapse_c_per_km: float = 6.5,
    orographic_elev_gain_per_km: float = 0.30,
    t_k_prof: np.ndarray | None = None,
    p_pa_prof: np.ndarray | None = None,
    rh_water_prof: np.ndarray | None = None,
    z_m_prof: np.ndarray | None = None,
    surface_p_pa: float | None = None,
) -> dict[str, Any]:
    """Downscale ensemble members to resort `base`, `mid`, and `summit` elevation bands.

    Applies environmental wet-bulb lapse rate (`lapse_c_per_km`), vertical precipitation
    enhancement (`orographic_elev_gain_per_km`), and temperature-dependent SLR shift
    so rain/snow lines splitting base from summit are represented physically.
    """
    snow_m = np.maximum(np.asarray(member_snow_mm, dtype=np.float64), 0.0)
    qpf_m = np.maximum(np.asarray(member_qpf_mm, dtype=np.float64), 0.0)
    slr_m = np.clip(np.asarray(member_slr, dtype=np.float64), 1.0, 35.0)

    # Infer effective base liquid precip if snow > 0 but qpf == 0
    eff_qpf = np.where((qpf_m <= 0.0) & (snow_m > 0.0), snow_m / np.maximum(slr_m, 1.0), qpf_m)
    def band_temperature(elevation: float) -> float:
        if t_k_prof is not None:
            if p_pa_prof is None or rh_water_prof is None or z_m_prof is None:
                raise ValueError("Temperature profile requires pressure, RH and height")
            sample = interpolate_profile_at_elevation(
                elevation, t_k_prof, p_pa_prof, rh_water_prof, z_m_prof,
                surface_p_pa=surface_p_pa, lapse_c_per_km=lapse_c_per_km,
            )
            if np.isfinite(sample["tw_c"]):
                return float(sample["tw_c"])
        if np.isfinite(snow_level_m) and snow_level_m > 0:
            return 0.5 - lapse_c_per_km * (elevation - snow_level_m) / 1000
        return tw_ref_c - lapse_c_per_km * (elevation - ref_elev_m) / 1000

    ref_tw = band_temperature(ref_elev_m)
    ref_phase = precip_phase_probability(ref_tw, max_warm_nose_tw_c, warm_nose_depth_m)
    ref_p_snow = float(ref_phase["p_snow"])

    bands_ft = {
        "base": float(resort.base_ft),
        "mid": float(resort.mid_ft),
        "summit": float(resort.summit_ft),
    }
    bands_out: dict[str, Any] = {}
    members_by_band: dict[str, np.ndarray] = {}

    for band, elev_ft in bands_ft.items():
        elev_m = elev_ft * FT_TO_M
        dz_km = (elev_m - ref_elev_m) / 1000.0
        tw_band_c = ref_tw if elev_m == ref_elev_m else band_temperature(elev_m)
        phase = precip_phase_probability(tw_band_c, max_warm_nose_tw_c, warm_nose_depth_m)
        p_snow = float(phase["p_snow"])
        p_mix = float(phase["p_mix"])
        p_rain = float(phase["p_rain"])

        # Vertical orographic precip scaling + SLR adjustment (~+1.5:1 per km colder)
        qpf_scale = float(np.clip(1.0 + orographic_elev_gain_per_km * dz_km, 0.6, 1.6))
        slr_band = np.clip(slr_m + (ref_tw - tw_band_c) * (1.5 / 6.5), 1.0, 35.0)

        # Preserve calibrated reference snow distribution when phase is already cold,
        # while cleanly suppressing snow below the wet-bulb snow level.
        if ref_p_snow > 0.15 and np.any(snow_m > 0.0):
            phase_ratio = p_snow / ref_p_snow
            slr_ratio = slr_band / np.maximum(slr_m, 1.0)
            band_snow_mm = np.maximum(snow_m * qpf_scale * phase_ratio * slr_ratio, 0.0)
        else:
            band_snow_mm = np.maximum(eff_qpf * qpf_scale * p_snow * slr_band, 0.0)

        members_by_band[band] = band_snow_mm / INCHES_TO_MM
        p10_mm, p50_mm, p90_mm = (
            float(np.percentile(band_snow_mm, 10)),
            float(np.percentile(band_snow_mm, 50)),
            float(np.percentile(band_snow_mm, 90)),
        )
        # Summit gusts amplify slightly above reference level
        gust_band_mps = float(max(0.0, wind_gust_mps * (1.0 + 0.25 * max(dz_km, 0.0))))
        gust_band_mph = gust_band_mps * 2.236936

        # Rime risk highest near -4 to 0 C with wind > 10 m/s
        rime_score = (
            1.0
            if (-5.0 <= tw_band_c <= 0.5 and gust_band_mps >= 12.0)
            else (0.5 if (-6.0 <= tw_band_c <= 1.0 and gust_band_mps >= 7.0) else 0.0)
        )

        exceedances = {
            f"prob_{thr}in": round(
                float(np.mean(band_snow_mm >= thr * INCHES_TO_MM)), 4
            )
            for thr in EXCEEDANCE_THRESHOLDS_IN
        }
        bands_out[band] = {
            "elevation_ft": round(elev_ft, 1),
            "tw_c": round(tw_band_c, 2),
            "p10_mm": round(p10_mm, 2),
            "p50_mm": round(p50_mm, 2),
            "p90_mm": round(p90_mm, 2),
            "p10_in": round(p10_mm / INCHES_TO_MM, 2),
            "p50_in": round(p50_mm / INCHES_TO_MM, 2),
            "p90_in": round(p90_mm / INCHES_TO_MM, 2),
            "expected_slr": round(float(np.median(slr_band)), 1),
            "precip_type": _precip_type_label(p_snow, p_mix, p_rain),
            "p_snow": round(p_snow, 3),
            "wind_gust_mph": round(gust_band_mph, 1),
            "wind_hold_risk": _risk_level(gust_band_mph, 30.0, 45.0),
            "rime_risk": _risk_level(rime_score, 0.4, 0.9),
            **exceedances,
        }

    return {
        "snow_level_m": round(float(snow_level_m), 1),
        "snow_level_ft": round(float(snow_level_m / FT_TO_M), 0),
        "bands": bands_out,
        "band_member_snow_in": members_by_band,
    }
