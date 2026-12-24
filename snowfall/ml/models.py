"""LightGBM quantile SLR, snow-phase, and 24h compaction models with monotonic physics constraints."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)

from snowfall.ml.features import FEATURE_COLUMNS
from snowfall.ml.qpf import QpfBiasModel

FEATURE_VERSION = "v2"

try:
    from lightgbm import LGBMClassifier, LGBMRegressor

    _HAS_LIGHTGBM = True
except (ImportError, OSError):
    LGBMClassifier = None  # type: ignore[assignment,misc]
    LGBMRegressor = None  # type: ignore[assignment,misc]
    _HAS_LIGHTGBM = False

_SLR_MONOTONE_MAP: dict[str, int] = {
    "tw2m_c": -1,            # warmer surface wet-bulb -> lower or equal SLR
    "wind_10m_mps": -1,      # stronger wind fracturing -> lower or equal SLR
    "dgz_omega_overlap": 1,  # stronger DGZ lift overlap -> higher or equal SLR
}

_PHASE_MONOTONE_MAP: dict[str, int] = {
    "tw2m_c": -1,                    # warmer surface wet-bulb -> lower or equal P(snow)
    "elev_minus_snow_level_m": 1,    # higher above wet-bulb snow level -> higher or equal P(snow)
}


def _monotone_vector(
    feature_cols: tuple[str, ...], mapping: dict[str, int]
) -> list[int]:
    return [mapping.get(col, 0) for col in feature_cols]


def forecast_times(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Recover missing forecast coordinates only when the others determine them."""
    valid = pd.to_datetime(df.get("valid_end_utc", df.get("obs_time_utc")), utc=True)
    init = pd.to_datetime(df.get("init_time_utc", pd.Series(pd.NaT, index=df.index)), utc=True)
    lead = (valid - init).dt.total_seconds() / 3600
    if "lead_hours" in df:
        lead = pd.to_numeric(df["lead_hours"]).fillna(lead)
        init = init.fillna(valid - pd.to_timedelta(lead, unit="h"))
    return init, valid, lead


@dataclass
class SnowfallMLBundle:
    """Trained Phase 2 ML bundle (SLR quantiles, phase classifier, 24h compaction/bias)."""

    feature_columns: tuple[str, ...] = FEATURE_COLUMNS
    quantiles: tuple[float, ...] = (0.10, 0.50, 0.90)
    random_state: int = 42
    backend: str = "auto"  # "auto" | "lightgbm" | "hist_gbdt"
    feature_version: str = FEATURE_VERSION
    source_kind: str = "reanalysis_daily"
    accum_hours: float = 24.0
    lead_range_h: tuple[float, float] = (0.0, 24.0)
    train_cutoff_utc: str | None = None
    slr_models: dict[float, Any] = field(default_factory=dict)
    phase_model: Any = None
    compaction_models: dict[float, Any] = field(default_factory=dict)
    _fallback_phase_prob: float = 0.5
    _fallback_slr: float = 10.0
    qpf_model: QpfBiasModel | None = None

    @property
    def metadata(self) -> dict[str, Any]:
        """Explicit artifact metadata used for compatibility checks at serving time."""
        return {
            "feature_version": self.feature_version,
            "source_kind": self.source_kind,
            "accum_hours": self.accum_hours,
            "lead_range_h": self.lead_range_h,
            "train_cutoff_utc": self.train_cutoff_utc,
            "feature_columns": list(self.feature_columns),
        }

    def _use_lightgbm(self) -> bool:
        if self.backend == "lightgbm":
            if not _HAS_LIGHTGBM:
                raise RuntimeError("lightgbm requested but lib_lightgbm failed to load")
            return True
        if self.backend == "hist_gbdt":
            return False
        return _HAS_LIGHTGBM

    def _make_quantile_regressor(
        self, q: float, n_rows: int, constraints: list[int], n_estimators: int
    ) -> Any:
        min_leaf = max(5, min(20, n_rows // 10))
        has_monotone = any(c != 0 for c in constraints)

        # LightGBM rejects monotonic constraints for its quantile objective.
        if not has_monotone and self._use_lightgbm():
            return LGBMRegressor(
                objective="quantile",
                alpha=q,
                n_estimators=n_estimators,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=min_leaf,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=self.random_state,
                verbosity=-1,
            )

        return HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=n_estimators,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=min_leaf,
            monotonic_cst=constraints if has_monotone else None,
            random_state=self.random_state,
        )

    def _make_classifier(self, n_rows: int, constraints: list[int]) -> Any:
        min_leaf = max(5, min(20, n_rows // 10))
        if self._use_lightgbm():
            return LGBMClassifier(
                n_estimators=120,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=min_leaf,
                subsample=0.85,
                colsample_bytree=0.85,
                monotone_constraints=constraints,
                random_state=self.random_state,
                verbosity=-1,
            )
        return HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=min_leaf,
            monotonic_cst=constraints,
            random_state=self.random_state,
        )

    def _X(self, df: pd.DataFrame) -> np.ndarray:
        arr = df[list(self.feature_columns)].to_numpy(dtype=np.float64)
        return np.where(np.isfinite(arr), arr, 0.0)

    def fit(
        self,
        train_df: pd.DataFrame,
        *,
        source_kind: str | None = None,
        accum_hours: float | None = None,
        lead_range_h: tuple[float, float] | None = None,
        train_cutoff_utc: str | None = None,
    ) -> SnowfallMLBundle:
        """Fit SLR quantile models, phase classifier, and QSF/compaction quantile heads."""
        if train_df.empty:
            raise ValueError("Cannot fit SnowfallMLBundle on empty DataFrame")

        if source_kind is not None:
            self.source_kind = source_kind
        if "accum_hours" in train_df:
            windows = train_df["accum_hours"].unique()
            if len(windows) != 1 or (accum_hours is not None and windows[0] != accum_hours):
                raise ValueError("Expected a single matching accumulation window")
            accum_hours = windows[0]
        if accum_hours is not None:
            self.accum_hours = float(accum_hours)
        if lead_range_h is not None:
            self.lead_range_h = (float(lead_range_h[0]), float(lead_range_h[1]))
        elif "lead_hours" in train_df.columns:
            lh_vals = pd.to_numeric(train_df["lead_hours"], errors="coerce").dropna()
            if not lh_vals.empty:
                self.lead_range_h = (float(lh_vals.min()), float(lh_vals.max()))
        if train_cutoff_utc is not None:
            self.train_cutoff_utc = str(train_cutoff_utc)
        elif "obs_time_utc" in train_df.columns:
            obs_ts = pd.to_datetime(train_df["obs_time_utc"], utc=True, errors="coerce").dropna()
            if not obs_ts.empty:
                self.train_cutoff_utc = obs_ts.max().isoformat()

        self.qpf_model = None
        if "precip_measured_mm" in train_df:
            measured = train_df["precip_measured_mm"]
            if (np.isfinite(measured) & (measured >= 0) & np.isfinite(train_df["tp_mm"])).any():
                self.qpf_model = QpfBiasModel(random_state=self.random_state).fit(train_df)
                train_df = self.qpf_model.apply_priors(train_df)
                liquid = self.qpf_model.predict_quantiles(train_df)
                train_df["tp_mm"] = liquid["qpf_p50_mm"]

        slr_constraints = _monotone_vector(self.feature_columns, _SLR_MONOTONE_MAP)
        phase_constraints = _monotone_vector(self.feature_columns, _PHASE_MONOTONE_MAP)

        # 1. SLR quantile models on QC-passed storm events
        slr_mask = (
            train_df["slr_qc_passed"].fillna(False).to_numpy(dtype=bool)
            & np.isfinite(train_df["slr"].to_numpy(dtype=np.float64))
        )
        slr_df = train_df.loc[slr_mask]
        if len(slr_df) >= 15:
            x_slr = self._X(slr_df)
            y_slr = np.clip(slr_df["slr"].to_numpy(dtype=np.float64), 1.0, 35.0)
            self._fallback_slr = float(np.median(y_slr))
            self.slr_models = {}
            for q in self.quantiles:
                reg = self._make_quantile_regressor(q, len(slr_df), slr_constraints, 120)
                reg.fit(x_slr, y_slr)
                self.slr_models[q] = reg
        else:
            self.slr_models = {}

        # 2. Snow phase classifier (snow observed vs not observed)
        valid_qsf = np.isfinite(train_df["qsf_mm"].to_numpy(dtype=np.float64))
        phase_df = train_df.loc[valid_qsf]
        y_phase = (phase_df["qsf_mm"].to_numpy(dtype=np.float64) >= 5.0).astype(np.int32)
        if len(phase_df) >= 15 and len(np.unique(y_phase)) == 2:
            clf = self._make_classifier(len(phase_df), phase_constraints)
            clf.fit(self._X(phase_df), y_phase)
            self.phase_model = clf
            self._fallback_phase_prob = float(np.mean(y_phase))
        else:
            self.phase_model = None
            self._fallback_phase_prob = float(np.mean(y_phase)) if len(y_phase) else 0.5

        # 3. Direct QSF quantile models (captures both 24h settling/compaction and coarse-NWP QPF bias)
        qsf_df = train_df.loc[valid_qsf]
        if len(qsf_df) >= 15:
            x_qsf = self._X(qsf_df)
            y_qsf = np.maximum(qsf_df["qsf_mm"].to_numpy(dtype=np.float64), 0.0)
            qsf_constraints = _monotone_vector(
                self.feature_columns,
                {"tp_mm": 1, "tw2m_c": -1},
            )
            self.compaction_models = {}
            for q in self.quantiles:
                reg = self._make_quantile_regressor(q, len(qsf_df), qsf_constraints, 140)
                reg.fit(x_qsf, y_qsf)
                self.compaction_models[q] = reg
        else:
            self.compaction_models = {}

        return self

    def predict_quantiles(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Predict P(snow), SLR P10/P50/P90, effective compaction, and QSF P10/P50/P90 (mm)."""
        liquid = None
        if self.qpf_model is not None:
            liquid = self.qpf_model.predict_quantiles(features_df)
            features_df = self.qpf_model.apply_priors(features_df)
            features_df["tp_mm"] = liquid["qpf_p50_mm"]
        x = self._X(features_df)
        n = len(features_df)

        if self.phase_model is not None:
            p_snow = self.phase_model.predict_proba(x)[:, 1]
        else:
            p_snow = np.full(n, self._fallback_phase_prob, dtype=np.float64)
        p_snow = np.clip(p_snow, 0.0, 1.0)

        slr_raw: dict[float, np.ndarray] = {}
        for q in self.quantiles:
            if q in self.slr_models:
                slr_raw[q] = np.clip(self.slr_models[q].predict(x), 1.0, 35.0)
            else:
                slr_raw[q] = np.full(n, self._fallback_slr, dtype=np.float64)
        # Enforce non-crossing SLR quantiles
        slr_p10 = np.minimum(slr_raw[0.10], slr_raw[0.50])
        slr_p50 = slr_raw[0.50]
        slr_p90 = np.maximum(slr_raw[0.90], slr_p50)

        tp_mm = np.maximum(features_df["tp_mm"].to_numpy(dtype=np.float64), 0.0)
        uncomp_p50 = tp_mm * p_snow * slr_p50

        if self.compaction_models:
            q10 = np.maximum(self.compaction_models[0.10].predict(x), 0.0)
            q50 = np.maximum(self.compaction_models[0.50].predict(x), 0.0)
            q90 = np.maximum(self.compaction_models[0.90].predict(x), 0.0)
            qsf_p10 = np.minimum(q10, q50)
            qsf_p50 = q50
            qsf_p90 = np.maximum(q90, qsf_p50)
        else:
            qsf_p10 = tp_mm * p_snow * slr_p10
            qsf_p50 = uncomp_p50
            qsf_p90 = tp_mm * p_snow * slr_p90

        # Gate tiny/dry rain events smoothly by predicted snow probability
        safe_denom = np.maximum(uncomp_p50, 1.0)
        compaction = np.where(uncomp_p50 > 1.0, np.clip(qsf_p50 / safe_denom, 0.25, 2.5), 1.0)

        predictions = pd.DataFrame(
            {
                "p_snow_ml": p_snow,
                "slr_p10": slr_p10,
                "slr_p50": slr_p50,
                "slr_p90": slr_p90,
                "compaction_factor": compaction,
                "qsf_p10_mm": qsf_p10,
                "qsf_p50_mm": qsf_p50,
                "qsf_p90_mm": qsf_p90,
            },
            index=features_df.index,
        )
        return predictions if liquid is None else pd.concat([predictions, liquid], axis=1)

    def predict_ensemble(
        self,
        features_df: pd.DataFrame,
        *,
        n_members: int = 21,
        source: str = "phase2_ml",
        resort_col: str = "station_id",
    ) -> pd.DataFrame:
        """Expand predicted (P10, P50, P90) quantiles into canonical `VerificationHarness` rows."""
        preds = self.predict_quantiles(features_df)
        taus = np.linspace(0.05, 0.95, n_members)

        q10 = preds["qsf_p10_mm"].to_numpy(dtype=np.float64)
        q50 = preds["qsf_p50_mm"].to_numpy(dtype=np.float64)
        q90 = preds["qsf_p90_mm"].to_numpy(dtype=np.float64)
        s10 = preds["slr_p10"].to_numpy(dtype=np.float64)
        s50 = preds["slr_p50"].to_numpy(dtype=np.float64)
        s90 = preds["slr_p90"].to_numpy(dtype=np.float64)
        tp = np.maximum(features_df["tp_mm"].to_numpy(dtype=np.float64), 0.0)
        init_time, valid_end, lead = forecast_times(features_df)

        parts: list[pd.DataFrame] = []
        for m, tau in enumerate(taus):
            if tau <= 0.50:
                w = (tau - 0.10) / 0.40  # -0.125 at 0.05 -> 1.0 at 0.50
                qsf_m = np.maximum(q10 + w * (q50 - q10), 0.0)
                slr_m = np.clip(s10 + w * (s50 - s10), 1.0, 35.0)
            else:
                w = (tau - 0.50) / 0.40  # 0.0 at 0.50 -> 1.125 at 0.95
                qsf_m = np.maximum(q50 + w * (q90 - q50), 0.0)
                slr_m = np.clip(s50 + w * (s90 - s50), 1.0, 35.0)

            if self.qpf_model is not None:
                lo, hi = (10, 50) if tau <= 0.5 else (50, 90)
                lower = preds[f"qpf_p{lo}_mm"].to_numpy()
                upper = preds[f"qpf_p{hi}_mm"].to_numpy()
                tp = np.maximum(lower + w * (upper - lower), 0.0)
            parts.append(
                pd.DataFrame(
                    {
                        "init_time_utc": init_time.to_numpy(),
                        "valid_end_utc": valid_end.to_numpy(),
                        "lead_hours": lead.to_numpy(),
                        "resort_slug": features_df[resort_col].astype(str).to_numpy(),
                        "region": features_df["region"].astype(str).to_numpy(),
                        "source": source,
                        "snowfall_mm": qsf_m,
                        "qpf_mm": tp,
                        "slr": slr_m,
                        "member_id": m,
                    }
                )
            )
        return pd.concat(parts, ignore_index=True)

    def save(self, path: Path | str) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out)

    @classmethod
    def load(cls, path: Path | str) -> SnowfallMLBundle:
        bundle = joblib.load(Path(path))
        if not isinstance(bundle, cls):
            raise TypeError(f"Expected SnowfallMLBundle at {path}, got {type(bundle)}")
        return bundle
