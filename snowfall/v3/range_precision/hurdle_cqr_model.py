"""Portable 5-quantile hurdle + scaled CQR model (Track 3 winner, NOT yet live).

Produces P10, P25, P50, P75, and P90 snowfall totals conditioned on NBM, HRRR,
GFS, GEFS spread, inter-model disagreement, and freezing-level features, with
inner-OOF locally scaled conformalized quantile regression (CQR) and strict
monotonicity across both forecast windows (1d <= 3d <= 7d <= 11d) and quantile
levels (0 <= P10 <= P25 <= P50 <= P75 <= P90).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from snowfall.backtest.experiments import _hurdle_inv_cdf
from snowfall.v3.features_v3 import (
    FEATS_GEFS,
    FEATS_GFS,
    FEATS_HRRR,
    FEATS_NBM_TERRAIN,
)
from snowfall.v3.range_precision.exp_multimodel import (
    FEATS_MM_SPREAD_EXTRA,
    FEATS_NBM_EXTRA,
    Q_COLS_5,
    Q_LEVELS_5,
    _Q_GRID_HURDLE,
    _apply_scaled_cqr,
    _fit_scaled_cqr_params,
    enforce_monotonicity_5q,
)

DEFAULT_FEATURE_COLS: tuple[str, ...] = tuple(
    FEATS_NBM_TERRAIN
    + FEATS_NBM_EXTRA
    + FEATS_HRRR
    + FEATS_GFS
    + FEATS_GEFS
    + FEATS_MM_SPREAD_EXTRA
    + ["climate_group_id", "region_id"]
)


def _fit_hurdle_base(
    train_df: pd.DataFrame,
    feat_cols: list[str],
    *,
    window_days: int,
    w_res: float = 0.60,
    max_iter_clf: int = 200,
    max_iter_reg: int = 180,
    min_samples_leaf_clf: int = 40,
    min_samples_leaf_reg: int = 30,
) -> dict[str, Any]:
    cols = [c for c in feat_cols if c in train_df.columns]
    if not cols:
        raise ValueError("No matching feature columns found in train_df")
    X = train_df[cols].to_numpy(dtype=np.float64)
    y = train_df["obs_total_in"].to_numpy(dtype=np.float64)
    anc = np.maximum(0.0, np.nan_to_num(train_df["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
    wet_thr = 0.1 if int(window_days) == 1 else 0.25

    clf_leaf = min(min_samples_leaf_clf, max(2, len(train_df) // 10))
    y_wet = (y >= wet_thr).astype(int)
    if len(np.unique(y_wet)) < 2:
        const_p = float(y_wet[0]) if len(y_wet) else 0.0
        clf: Any = const_p
    else:
        clf = HistGradientBoostingClassifier(
            max_iter=max_iter_clf,
            max_depth=4,
            min_samples_leaf=clf_leaf,
            learning_rate=0.05,
            l2_regularization=8.0,
            random_state=42,
        )
        clf.fit(X, y_wet)

    wet = y >= wet_thr
    if int(np.sum(wet)) < 5:
        wet = np.ones(len(y), dtype=bool)
    Xw, yw, rw = X[wet], y[wet], y[wet] - anc[wet]
    reg_leaf = min(min_samples_leaf_reg, max(2, len(yw) // 8))

    raw_q: dict[float, HistGradientBoostingRegressor] = {}
    res_q: dict[float, HistGradientBoostingRegressor] = {}
    for q in _Q_GRID_HURDLE:
        mr = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=max_iter_reg,
            max_depth=4,
            min_samples_leaf=reg_leaf,
            learning_rate=0.05,
            l2_regularization=8.0,
            random_state=42,
        )
        mr.fit(Xw, yw)
        raw_q[q] = mr

        ms = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=max_iter_reg,
            max_depth=4,
            min_samples_leaf=reg_leaf,
            learning_rate=0.05,
            l2_regularization=8.0,
            random_state=42,
        )
        ms.fit(Xw, rw)
        res_q[q] = ms

    return {
        "window_days": int(window_days),
        "feat_cols": cols,
        "wet_thr": wet_thr,
        "w_res": float(w_res),
        "clf": clf,
        "raw_q": raw_q,
        "res_q": res_q,
    }


def _predict_hurdle_base_raw(bundle: dict[str, Any], eval_df: pd.DataFrame) -> np.ndarray:
    cols = bundle["feat_cols"]
    X = eval_df[cols].to_numpy(dtype=np.float64)
    anc = np.maximum(0.0, np.nan_to_num(eval_df["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
    wet_thr = float(bundle["wet_thr"])
    w_res = float(bundle["w_res"])

    clf = bundle["clf"]
    if isinstance(clf, float):
        pw = np.full(len(eval_df), clf, dtype=np.float64)
    else:
        pw = clf.predict_proba(X)[:, 1]

    raw_q = {q: np.maximum(wet_thr, m.predict(X)) for q, m in bundle["raw_q"].items()}
    res_q = {q: np.maximum(wet_thr, anc + m.predict(X)) for q, m in bundle["res_q"].items()}

    out_q = np.empty((len(eval_df), 5), dtype=np.float64)
    for j, tau in enumerate(Q_LEVELS_5):
        rq = np.where(pw < (1.0 - tau), 0.0, _hurdle_inv_cdf(pw, raw_q, tau))
        sq = np.where(pw < (1.0 - tau), 0.0, _hurdle_inv_cdf(pw, res_q, tau))
        out_q[:, j] = np.where(pw < (1.0 - tau), 0.0, w_res * sq + (1.0 - w_res) * rq)

    for j in range(1, 5):
        out_q[:, j] = np.maximum(out_q[:, j - 1], out_q[:, j])
    return out_q


def fit_hurdle_cqr_5q(
    train_df: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
    window_days: int = 1,
    *,
    w_res: float = 0.60,
    max_iter_clf: int = 200,
    max_iter_reg: int = 180,
) -> dict[str, Any]:
    """Fit Track 3's 5-quantile hurdle HistGBT + inner-OOF scaled CQR bundle.

    Uses ``water_year`` groups for inner-OOF CQR calibration when >= 2 water years
    are present in ``train_df``; otherwise falls back to 3-fold contiguous splits.
    """
    if train_df.empty:
        raise ValueError("train_df must be non-empty")
    cols = [c for c in (feature_cols if feature_cols is not None else DEFAULT_FEATURE_COLS) if c in train_df.columns]
    if not cols:
        raise ValueError("No matching feature columns found in train_df")

    df = train_df.reset_index(drop=True)
    n = len(df)
    q_inner = np.zeros((n, 5), dtype=np.float64)

    if "water_year" in df.columns and df["water_year"].nunique() >= 2:
        groups = df["water_year"].to_numpy()
        uniq = sorted(np.unique(groups))
    else:
        n_folds = min(3, max(2, n // 10))
        groups = np.arange(n) % n_folds
        uniq = sorted(np.unique(groups))

    for gval in uniq:
        iva_mask = groups == gval
        itr = df.loc[~iva_mask]
        iva = df.loc[iva_mask]
        b_in = _fit_hurdle_base(
            itr,
            cols,
            window_days=window_days,
            w_res=w_res,
            max_iter_clf=max_iter_clf,
            max_iter_reg=max_iter_reg,
        )
        q_inner[iva_mask] = _predict_hurdle_base_raw(b_in, iva)

    y_cal = df["obs_total_in"].to_numpy(dtype=np.float64)
    nbm_cal = np.maximum(0.0, np.nan_to_num(df["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
    cqr = _fit_scaled_cqr_params(y_cal, q_inner, nbm_cal, int(window_days))

    full_model = _fit_hurdle_base(
        df,
        cols,
        window_days=window_days,
        w_res=w_res,
        max_iter_clf=max_iter_clf,
        max_iter_reg=max_iter_reg,
    )
    return {
        "kind": "hurdle_cqr_5q",
        "window_days": int(window_days),
        "feat_cols": list(cols),
        "q_levels": list(Q_LEVELS_5),
        "base": full_model,
        "cqr": cqr,
    }


def predict_hurdle_cqr_5q(
    bundles_by_window: Mapping[int, Mapping[str, Any]],
    window_dfs: Mapping[int, pd.DataFrame],
) -> pd.DataFrame:
    """Predict calibrated P10/P25/P50/P75/P90 across windows with strict monotonicity."""
    parts: list[pd.DataFrame] = []
    for w in sorted(bundles_by_window.keys()):
        if w not in window_dfs or window_dfs[w].empty:
            continue
        bundle = bundles_by_window[w]
        df_w = window_dfs[w].reset_index(drop=True)
        q_raw = _predict_hurdle_base_raw(bundle["base"], df_w)
        nbm = np.maximum(0.0, np.nan_to_num(df_w["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
        q_cal = _apply_scaled_cqr(q_raw, nbm, bundle["cqr"])

        keep_cols = [c for c in ("station_id", "init_time_utc", "region", "climate_group", "water_year") if c in df_w.columns]
        out_w = df_w[keep_cols].copy()
        out_w["window_days"] = int(w)
        for j, cname in enumerate(Q_COLS_5):
            out_w[cname] = q_cal[:, j]
        parts.append(out_w)

    if not parts:
        return pd.DataFrame()

    combined = pd.concat(parts, ignore_index=True)
    return enforce_monotonicity_5q(combined)
