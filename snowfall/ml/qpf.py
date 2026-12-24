"""Storm liquid precipitation correction using measured gauge totals only."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)

from snowfall.ml.features import FEATURE_COLUMNS


@dataclass
class QpfBiasModel:
    """A dry atom plus conditional log-residual quantiles on wet events."""

    threshold_mm: float = 0.25
    random_state: int = 42
    station_col: str = "station_id"
    priors: dict[str, float] = field(default_factory=dict, init=False)
    features: tuple[str, ...] = field(default=(), init=False)
    classifier: HistGradientBoostingClassifier | None = field(default=None, init=False)
    residuals: list[HistGradientBoostingRegressor] = field(default_factory=list, init=False)
    wet_rate: float | None = field(default=None, init=False)

    def fit_priors(self, train_df: pd.DataFrame) -> QpfBiasModel:
        """Normalize training station wet-day means against their regional median."""
        self.priors = {}
        if self.station_col not in train_df or "precip_measured_mm" not in train_df:
            return self
        liquid = train_df["precip_measured_mm"]
        wet = train_df.loc[np.isfinite(liquid) & (liquid > self.threshold_mm)]
        if "obs_time_utc" in wet:
            wet = wet.drop_duplicates([self.station_col, "obs_time_utc"])
        if not wet.empty:
            means = wet.groupby(self.station_col)["precip_measured_mm"].mean()
            if "region" in wet:
                regions = wet.groupby(self.station_col)["region"].first()
                median = means.groupby(regions).transform("median")
            else:
                median = means.median()
            self.priors = (means / median).clip(0.5, 2.5).to_dict()
        return self

    def apply_priors(self, df: pd.DataFrame) -> pd.DataFrame:
        prior = df[self.station_col].map(self.priors).fillna(1.0) if self.station_col in df else 1.0
        return df.assign(orographic_prior=prior)

    def fit(self, train_df: pd.DataFrame) -> QpfBiasModel:
        if "precip_measured_mm" not in train_df:
            raise ValueError("QPF training requires precip_measured_mm")
        obs = train_df["precip_measured_mm"]
        valid = np.isfinite(obs) & (obs >= 0) & np.isfinite(train_df["tp_mm"])
        if not valid.any():
            raise ValueError("No valid measured liquid precipitation pairs")
        train = train_df.loc[valid]
        train = self.fit_priors(train).apply_priors(train)
        self.features = tuple(c for c in (*FEATURE_COLUMNS, "lead_hours") if c in train)
        x = train[list(self.features)]
        y = train["precip_measured_mm"].to_numpy(float)
        wet = y > self.threshold_mm
        self.wet_rate = float(wet.mean())
        self.classifier = None
        self.residuals = []
        if 0 < self.wet_rate < 1:
            self.classifier = HistGradientBoostingClassifier(
                max_iter=60, min_samples_leaf=5, random_state=self.random_state
            ).fit(x, wet)
        if wet.any():
            raw = train["tp_mm"].to_numpy(float)[wet].clip(min=0)
            target = np.log1p(y[wet]) - np.log1p(raw)
            x_wet = x.loc[wet]
            for tau in (0.1, 0.5, 0.9):
                self.residuals.append(HistGradientBoostingRegressor(
                    loss="quantile", quantile=tau, max_iter=60, min_samples_leaf=5,
                    random_state=self.random_state,
                ).fit(x_wet, target))
        return self

    def predict_quantiles(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.wet_rate is None:
            raise ValueError("Fit QpfBiasModel before prediction")
        x = self.apply_priors(df)[list(self.features)]
        p = (self.classifier.predict_proba(x)[:, 1] if self.classifier is not None
             else np.full(len(df), self.wet_rate))
        out = pd.DataFrame({"p_wet": p}, index=df.index)
        raw = np.nan_to_num(x["tp_mm"].to_numpy(float)).clip(0, 3000)
        if self.residuals:
            residual = np.sort(np.column_stack([r.predict(x) for r in self.residuals]), axis=1)
            positive = np.expm1(np.clip(np.log1p(raw[:, None]) + residual,
                                        np.log1p(self.threshold_mm), np.log1p(3000.0)))
        else:
            positive = np.zeros((len(df), 3))
        for percentile in (10, 50, 90):
            # Invert the mixture CDF, not a probability-scaled liquid amount.
            u = 1 - (1 - percentile / 100) / np.maximum(p, 1e-12)
            w = np.clip((u - 0.1) / 0.4, 0, 2)
            amount = (positive[:, 0] + np.minimum(w, 1) * (positive[:, 1] - positive[:, 0])
                      + np.maximum(w - 1, 0) * (positive[:, 2] - positive[:, 1]))
            out[f"qpf_p{percentile}_mm"] = np.where(u > 0, amount, 0.0)
        return out
