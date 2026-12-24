"""Terrain- and wind-conditioned EMOS / CRPS-minimizing ensemble calibration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from snowfall.ml.models import FEATURE_VERSION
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
    feature_version: str = FEATURE_VERSION
    accum_hours: float = 6.0
    lead_range_h: tuple[float, float] = (0.0, 384.0)
    train_cutoff_utc: str | None = None
    source_kind: str = "stitched"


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
        # The simplex may drift on unidentifiable dimensions. Do not require
        # covariates at inference that did not participate in the fit.
        for index, values in ((2, ek_v), (3, up_v), (6, wn_v)):
            if not np.any(values):
                p_opt[index] = 0.0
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


def _window(df: pd.DataFrame) -> float:
    if "accum_hours" in df:
        hours = df["accum_hours"]
    elif "valid_start_utc" in df:
        hours = (pd.to_datetime(df["valid_end_utc"], utc=True)
                 - pd.to_datetime(df["valid_start_utc"], utc=True)).dt.total_seconds() / 3600
    else:
        # The legacy live stitcher emits six-hour buckets without a window column.
        return 6.0
    if hours.nunique(dropna=False) != 1 or not np.isfinite(hours.iloc[0]) or hours.iloc[0] <= 0:
        raise ValueError("Invalid or mixed accum_hours")
    return float(hours.iloc[0])


def _groups(df: pd.DataFrame) -> list[str]:
    return [c for c in ("resort_slug", "init_time_utc", "valid_end_utc", "lead_hours") if c in df]


def fit_stitched_oos(
    stitched: pd.DataFrame, *, train_cutoff_utc: str, lead_bin_hours: int = 24
) -> tuple[dict[tuple[float, float], EMOSCalibrator], pd.DataFrame]:
    """Fit on completed windows and return only future cycles as OOS predictions.

    Input is long-form stitched members with matching-window observed ``qsf_mm``.
    Bins are right-closed, e.g. (0, 24], (24, 48].
    """
    if "accum_hours" not in stitched and "valid_start_utc" not in stitched:
        raise ValueError("Training requires explicit accumulation windows")
    window = _window(stitched)
    cutoff = pd.to_datetime(train_cutoff_utc, utc=True)
    if lead_bin_hours <= 0 or not (stitched["lead_hours"] > 0).all():
        raise ValueError("Expected positive bin width and leads")
    keys = _groups(stitched)
    models = {}
    frames = []
    bins = np.ceil(stitched["lead_hours"] / lead_bin_hours) * lead_bin_hours
    for upper, rows in stitched.groupby(bins):
        train = rows.loc[pd.to_datetime(rows["valid_end_utc"], utc=True) <= cutoff]
        test = rows.loc[pd.to_datetime(rows["init_time_utc"], utc=True) > cutoff]
        if train.empty:
            continue
        members = train.pivot(index=keys, columns="member_id", values="snowfall_mm")
        truth = train.groupby(keys)["qsf_mm"].first().reindex(members.index)
        valid = np.isfinite(truth) & np.isfinite(members).all(axis=1)
        if valid.sum() < 5 or members.shape[1] < 2:
            continue
        bounds = (float(upper - lead_bin_hours), float(upper))
        model = EMOSCalibrator(accum_hours=window, lead_range_h=bounds,
                               train_cutoff_utc=cutoff.isoformat())
        models[bounds] = model.fit(members.loc[valid].to_numpy(), truth.loc[valid].to_numpy())
        if not test.empty:
            calibrated, flags = apply_live_calibration(test, emos=model)
            if not flags["phase3_emos"]:
                raise ValueError(flags["reason"])
            frames.append(calibrated)
    return models, pd.concat(frames) if frames else stitched.iloc[:0].copy()


def _validate(model: Any, df: pd.DataFrame, window: float) -> None:
    # Inspect serialized fields, not class defaults inherited by pre-versioned pickles.
    state = vars(model)
    if state.get("accum_hours") != window:
        raise ValueError(f"accum_hours mismatch: artifact={state.get('accum_hours')}, input={window}")
    if state.get("feature_version") != FEATURE_VERSION:
        raise ValueError("Missing or incompatible feature_version")
    limits = state.get("lead_range_h")
    if not limits or len(limits) != 2 or not df["lead_hours"].between(*limits).all():
        raise ValueError("Missing or incompatible lead_range_h")


def apply_live_calibration(
    stitched_df: pd.DataFrame,
    *,
    terrain_row: Mapping[str, Any] | None = None,
    ml_bundle: Any | None = None,
    emos: EMOSCalibrator | Mapping[tuple[float, float], EMOSCalibrator] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply compatible artifacts atomically; never synthesize profile diagnostics."""
    applied = {"phase2_ml": False, "phase3_emos": False}
    out = stitched_df.copy()
    if out.empty or (ml_bundle is None and emos is None):
        return out, applied
    terrain = terrain_row if terrain_row is not None else {}
    try:
        window = _window(out)
        if ml_bundle is not None:
            _validate(ml_bundle, out, window)
            feat = out.assign(tp_mm=out["qpf_mm"])
            for name in ("dem_elevation_m", "slope_deg", "shelter_m", "orographic_prior"):
                if name not in feat and name in terrain:
                    feat[name] = terrain[name]
            if "valid_end_utc" in feat:
                angle = pd.to_datetime(feat["valid_end_utc"], utc=True).dt.dayofyear * (2*np.pi/365.25)
                feat["sin_doy"], feat["cos_doy"] = np.sin(angle), np.cos(angle)
            required = set(ml_bundle.feature_columns)
            if ml_bundle.qpf_model is not None:
                required.update(ml_bundle.qpf_model.features)
                required.discard("orographic_prior")
            missing = required.difference(feat.columns)
            if missing or not np.isfinite(feat[list(required)]).all().all():
                raise ValueError(f"Missing or nonfinite ML features: {sorted(missing)}")
            preds = ml_bundle.predict_quantiles(feat)
            out["slr"] = preds["slr_p50"].to_numpy()
            out["snowfall_mm"] = preds["qsf_p50_mm"].to_numpy()
            if "qpf_p50_mm" in preds:
                out["qpf_mm"] = preds["qpf_p50_mm"].to_numpy()
            applied["phase2_ml"] = True

        if emos is not None:
            snow = out["snowfall_mm"].to_numpy(dtype=float, copy=True)
            for positions in out.groupby(_groups(out), sort=False, dropna=False).indices.values():
                group = out.iloc[positions]
                lead = group["lead_hours"].iloc[0]
                if isinstance(emos, Mapping):
                    matches = [m for (lo, hi), m in emos.items() if lo < lead <= hi]
                    if len(matches) != 1:
                        raise ValueError(f"No unique EMOS lead_range_h for {lead}h")
                    model = matches[0]
                else:
                    model = emos
                _validate(model, group, window)
                covariates = {}
                for coefficient, column, arg in (
                    (model.a_elev, "dem_elevation_m", "elevation_m"),
                    (model.a_upslope, "upslope_700_mps", "upslope"),
                    (model.b_wind, "wind_10m_mps", "wind_mps"),
                ):
                    if coefficient:
                        value = group[column].mean() if column in group else terrain.get(column)
                        if value is None or not np.isfinite(value):
                            raise ValueError(f"Missing EMOS feature: {column}")
                        covariates[arg] = np.array([value])
                if np.max(snow[positions]) > 0:
                    snow[positions] = model.transform(snow[positions][None, :], **covariates)[0]
            out["snowfall_mm"] = snow
            applied["phase3_emos"] = True
    except ValueError as exc:
        return stitched_df.copy(), {"phase2_ml": False, "phase3_emos": False,
                                    "calibrated": False, "reason": str(exc)}
    return out, applied
