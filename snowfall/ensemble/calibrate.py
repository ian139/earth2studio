"""Terrain- and wind-conditioned EMOS / CRPS-minimizing ensemble calibration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from snowfall.verify.metrics import fair_crps, rank_histogram


@dataclass
class EMOSCalibrator:
    """Affine location-scale EMOS calibrator minimizing exact fair CRPS.

    For raw ensemble members `x_{i,m}` with mean `mu_i` and centered anomalies `d_{i,m} = x_{i,m} - mu_i`:
        `mu_cal_i = a0 + a1 * mu_i + a_elev * elev_km_i + a_upslope * upslope_i`
        `scale_i  = softplus(b0 + b1 * log1p(std_i) + b_wind * wind_norm_i)`
        `x_cal_{i,m} = max(0, mu_cal_i + scale_i * d_{i,m})`

    Optimizing directly on `fair_crps` fixes both systematic bias and ensemble
    underdispersion/overdispersion while preserving member rank structure and
    zero-censoring for snowfall.
    """

    a0: float = 0.0
    a1: float = 1.0
    a_elev: float = 0.0
    a_upslope: float = 0.0
    b0: float = 0.5413  # softplus(0.5413) ~ 1.0
    b1: float = 0.0
    b_wind: float = 0.0

    def _params(self) -> np.ndarray:
        return np.array(
            [self.a0, self.a1, self.a_elev, self.a_upslope, self.b0, self.b1, self.b_wind],
            dtype=np.float64,
        )

    @staticmethod
    def _softplus(z: np.ndarray) -> np.ndarray:
        return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)

    @classmethod
    def _apply_params(
        cls,
        params: np.ndarray,
        ens: np.ndarray,
        elev_km: np.ndarray,
        upslope: np.ndarray,
        wind_norm: np.ndarray,
    ) -> np.ndarray:
        a0, a1, a_elev, a_upslope, b0, b1, b_wind = params
        mu = np.mean(ens, axis=-1, keepdims=True)
        std = np.std(ens, axis=-1, keepdims=True)
        anom = ens - mu
        mu_cal = (
            a0
            + a1 * mu
            + a_elev * elev_km[:, None]
            + a_upslope * upslope[:, None]
        )
        scale = np.clip(
            cls._softplus(b0 + b1 * np.log1p(std) + b_wind * wind_norm[:, None]),
            0.25,
            4.0,
        )
        return np.maximum(mu_cal + scale * anom, 0.0)

    def fit(
        self,
        ensemble_2d: np.ndarray,
        truth_1d: np.ndarray,
        *,
        elevation_m: np.ndarray | None = None,
        upslope: np.ndarray | None = None,
        wind_mps: np.ndarray | None = None,
        reg_lambda: float = 1e-3,
    ) -> EMOSCalibrator:
        """Fit EMOS parameters by minimizing mean `fair_crps` with mild L2 regularization."""
        ens = np.asarray(ensemble_2d, dtype=np.float64)
        y = np.asarray(truth_1d, dtype=np.float64)
        n = ens.shape[0]
        elev_km = (
            np.asarray(elevation_m, dtype=np.float64) / 1000.0
            if elevation_m is not None
            else np.zeros(n, dtype=np.float64)
        )
        up = (
            np.asarray(upslope, dtype=np.float64)
            if upslope is not None
            else np.zeros(n, dtype=np.float64)
        )
        w_norm = (
            np.asarray(wind_mps, dtype=np.float64) / 10.0
            if wind_mps is not None
            else np.zeros(n, dtype=np.float64)
        )

        valid = np.isfinite(y) & np.all(np.isfinite(ens), axis=-1)
        ens_v = ens[valid]
        y_v = y[valid]
        ek_v, up_v, wn_v = elev_km[valid], up[valid], w_norm[valid]
        if len(y_v) < 5:
            return self

        x0 = self._params()
        prior = np.array([0.0, 1.0, 0.0, 0.0, 0.5413, 0.0, 0.0], dtype=np.float64)

        def loss(p: np.ndarray) -> float:
            cal = self._apply_params(p, ens_v, ek_v, up_v, wn_v)
            crps = float(np.mean(fair_crps(cal, y_v, member_axis=-1)))
            reg = reg_lambda * float(np.sum((p - prior) ** 2))
            return crps + reg

        res = minimize(
            loss,
            x0,
            method="Nelder-Mead",
            options={"maxiter": 600, "xatol": 1e-3, "fatol": 1e-4},
        )
        p_opt = res.x
        (
            self.a0,
            self.a1,
            self.a_elev,
            self.a_upslope,
            self.b0,
            self.b1,
            self.b_wind,
        ) = (float(v) for v in p_opt)
        return self

    def transform(
        self,
        ensemble_2d: np.ndarray,
        *,
        elevation_m: np.ndarray | None = None,
        upslope: np.ndarray | None = None,
        wind_mps: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply learned EMOS calibration to raw ensemble members `(N, M)`."""
        ens = np.asarray(ensemble_2d, dtype=np.float64)
        n = ens.shape[0]
        elev_km = (
            np.asarray(elevation_m, dtype=np.float64) / 1000.0
            if elevation_m is not None
            else np.zeros(n, dtype=np.float64)
        )
        up = (
            np.asarray(upslope, dtype=np.float64)
            if upslope is not None
            else np.zeros(n, dtype=np.float64)
        )
        w_norm = (
            np.asarray(wind_mps, dtype=np.float64) / 10.0
            if wind_mps is not None
            else np.zeros(n, dtype=np.float64)
        )
        return self._apply_params(self._params(), ens, elev_km, up, w_norm)

    def fit_and_verify(
        self,
        ensemble_2d: np.ndarray,
        truth_1d: np.ndarray,
        *,
        elevation_m: np.ndarray | None = None,
        upslope: np.ndarray | None = None,
        wind_mps: np.ndarray | None = None,
        rng_seed: int = 0,
    ) -> dict[str, Any]:
        """Fit EMOS and return calibrated ensemble + before/after CRPS and PIT metrics."""
        raw_crps = float(np.nanmean(fair_crps(ensemble_2d, truth_1d, member_axis=-1)))
        raw_rh = rank_histogram(
            ensemble_2d, truth_1d, member_axis=-1, rng=np.random.default_rng(rng_seed)
        )
        self.fit(
            ensemble_2d,
            truth_1d,
            elevation_m=elevation_m,
            upslope=upslope,
            wind_mps=wind_mps,
        )
        cal = self.transform(
            ensemble_2d,
            elevation_m=elevation_m,
            upslope=upslope,
            wind_mps=wind_mps,
        )
        cal_crps = float(np.nanmean(fair_crps(cal, truth_1d, member_axis=-1)))
        cal_rh = rank_histogram(
            cal, truth_1d, member_axis=-1, rng=np.random.default_rng(rng_seed)
        )
        return {
            "calibrated_ensemble": cal,
            "raw_crps": raw_crps,
            "calibrated_crps": cal_crps,
            "raw_underdispersion": float(raw_rh["underdispersion_ratio"]),
            "calibrated_underdispersion": float(cal_rh["underdispersion_ratio"]),
        }

    def save(self, path: Path | str) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out)

    @classmethod
    def load(cls, path: Path | str) -> EMOSCalibrator:
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"Expected EMOSCalibrator at {path}, got {type(obj)}")
        return obj


def apply_live_calibration(
    stitched_df: pd.DataFrame,
    *,
    terrain_row: Mapping[str, Any] | None = None,
    ml_bundle: Any | None = None,
    emos: EMOSCalibrator | None = None,
) -> tuple[pd.DataFrame, dict[str, bool]]:
    """Apply saved Phase 2 ML SLR/phase calibration and Phase 3 EMOS spread calibration."""
    applied = {"phase2_ml": False, "phase3_emos": False}
    if stitched_df.empty:
        return stitched_df.copy(), applied

    out = stitched_df.copy()
    elev_m = float((terrain_row or {}).get("dem_elevation_m", 1500.0))
    slope_deg = float((terrain_row or {}).get("slope_deg", 10.0))
    shelter_m = float((terrain_row or {}).get("shelter_m", 0.0))
    oro_prior = float((terrain_row or {}).get("orographic_prior", 1.0))

    if ml_bundle is not None:
        step_grp = out.groupby("lead_hours", sort=True, as_index=False).agg(
            valid_end_utc=("valid_end_utc", "first"),
            qpf_mm=("qpf_mm", "mean"),
            tw2m_c=("tw2m_c", "mean"),
            snow_level_m=("snow_level_m", "mean"),
            slr=("slr", "mean"),
            wind_gust_mps=("wind_gust_mps", "mean"),
        )
        doy = pd.to_datetime(step_grp["valid_end_utc"], utc=True).dt.dayofyear.to_numpy(dtype=np.float64)
        angle = 2.0 * np.pi * doy / 365.25
        tw = step_grp["tw2m_c"].to_numpy(dtype=np.float64)
        sl_m = step_grp["snow_level_m"].to_numpy(dtype=np.float64)
        slr_raw = np.clip(step_grp["slr"].to_numpy(dtype=np.float64), 1.0, 35.0)
        wind_10m = np.maximum(step_grp["wind_gust_mps"].to_numpy(dtype=np.float64) * 0.65, 0.0)
        tp_24 = np.maximum(step_grp["qpf_mm"].to_numpy(dtype=np.float64) * 4.0, 0.0)

        feat = pd.DataFrame(
            {
                "tp_mm": tp_24,
                "tw2m_c": tw,
                "snow_level_m": sl_m,
                "elev_minus_snow_level_m": elev_m - sl_m,
                "max_warm_nose_tw_c": np.zeros_like(tw),
                "warm_nose_depth_m": np.zeros_like(tw),
                "p_snow_phys": 1.0 / (1.0 + np.exp((tw - 0.5) / 0.6)),
                "dgz_omega_overlap": np.clip(np.exp(-0.5 * ((tw + 10.0) / 5.0) ** 2), 0.0, 1.0),
                "dgz_depth_hpa": np.full_like(tw, 80.0),
                "dgz_mean_rh_ice": np.full_like(tw, 0.90),
                "slr_kuchera": slr_raw,
                "slr_cobb": slr_raw,
                "slr_physics": slr_raw,
                "wind_10m_mps": wind_10m,
                "wind_700_mps": wind_10m * 1.4,
                "upslope_700_mps": np.zeros_like(tw),
                "brunt_vaisala_n": np.full_like(tw, 0.01),
                "froude_num": np.clip(wind_10m * 1.4 / 10.0, 0.0, 10.0),
                "sin_doy": np.sin(angle),
                "cos_doy": np.cos(angle),
                "dem_elevation_m": np.full_like(tw, elev_m),
                "slope_deg": np.full_like(tw, slope_deg),
                "shelter_m": np.full_like(tw, shelter_m),
                "orographic_prior": np.full_like(tw, oro_prior),
            }
        )
        preds = ml_bundle.predict_quantiles(feat)
        slr_ml_map = dict(zip(step_grp["lead_hours"].astype(int), preds["slr_p50"].to_numpy()))
        comp_map = dict(zip(step_grp["lead_hours"].astype(int), preds["compaction_factor"].to_numpy()))

        lh_arr = out["lead_hours"].astype(int).to_numpy()
        slr_target = np.array([slr_ml_map[lh] for lh in lh_arr], dtype=np.float64)
        comp_arr = np.array([comp_map[lh] for lh in lh_arr], dtype=np.float64)
        slr_orig = np.clip(out["slr"].to_numpy(dtype=np.float64), 1.0, 35.0)
        slr_cal = np.clip(0.5 * slr_orig + 0.5 * slr_target, 1.0, 35.0)
        ratio = np.clip((slr_cal / slr_orig) * np.clip(comp_arr, 0.7, 1.4), 0.5, 1.8)
        out["slr"] = slr_cal
        out["snowfall_mm"] = np.maximum(out["snowfall_mm"].to_numpy(dtype=np.float64) * ratio, 0.0)
        applied["phase2_ml"] = True

    if emos is not None:
        step_emos = EMOSCalibrator(
            a0=emos.a0 * 0.25,
            a1=emos.a1,
            a_elev=emos.a_elev * 0.25,
            a_upslope=emos.a_upslope * 0.25,
            b0=emos.b0,
            b1=emos.b1,
            b_wind=emos.b_wind,
        )
        for idx in out.groupby("lead_hours", sort=False).groups.values():
            sub_snow = out.loc[idx, "snowfall_mm"].to_numpy(dtype=np.float64)
            if np.max(sub_snow) <= 0.05:
                continue
            wind_val = float(np.nanmedian(out.loc[idx, "wind_gust_mps"].to_numpy(dtype=np.float64)))
            cal_row = step_emos.transform(
                sub_snow[None, :],
                elevation_m=np.array([elev_m]),
                upslope=np.array([0.0]),
                wind_mps=np.array([wind_val * 0.65]),
            )[0]
            out.loc[idx, "snowfall_mm"] = cal_row
        applied["phase3_emos"] = True

    return out, applied
