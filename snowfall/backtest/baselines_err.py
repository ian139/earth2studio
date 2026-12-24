"""Empirical NBM + past-error-range baseline (zero leakage)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

_BASE_MAG_EDGES: tuple[float, ...] = (0.0, 0.15, 1.0, 3.0, 6.0, float("inf"))


def _mag_bins(values: np.ndarray, window_days: int = 1) -> np.ndarray:
    """Assign magnitude bins scaled naturally by sqrt(window_days) for cumulative totals."""
    scale = math.sqrt(max(1, int(window_days)))
    edges = np.array([e * scale if math.isfinite(e) else float("inf") for e in _BASE_MAG_EDGES])
    v = np.maximum(0.0, np.nan_to_num(values, nan=0.0))
    return np.clip(np.digitize(v, edges[1:-1], right=False), 0, len(edges) - 2)


def fit_nbm_err_range_table(
    train_df: pd.DataFrame,
    *,
    target_col: str = "obs_snow_in",
    nbm_col: str = "nbm_snow_in",
    group_col: str | None = "lead_bucket",
    window_days: int = 1,
    min_bin_n: int = 25,
) -> dict[str, Any]:
    """Learn empirical (q10, q50, q90) of (obs - nbm) binned by (group_col, nbm_mag_bin)."""
    y = train_df[target_col].to_numpy(dtype=np.float64)
    n = np.maximum(0.0, np.nan_to_num(train_df[nbm_col].to_numpy(dtype=np.float64), nan=0.0))
    err = y - n
    mb = _mag_bins(n, window_days=window_days)

    global_bins: dict[int, dict[str, float]] = {}
    for b in range(len(_BASE_MAG_EDGES) - 1):
        sel = mb == b
        if np.sum(sel) < 10:
            q10, q50, q90 = np.quantile(err, [0.10, 0.50, 0.90])
            zfrac = float(np.mean(y[sel] <= 0.0)) if np.any(sel) else float(np.mean(y <= 0.0))
        else:
            q10, q50, q90 = np.quantile(err[sel], [0.10, 0.50, 0.90])
            zfrac = float(np.mean(y[sel] <= 0.0))
        global_bins[int(b)] = {
            "q10": float(q10),
            "q50": float(q50),
            "q90": float(q90),
            "zfrac": zfrac,
            "n": int(np.sum(sel)),
        }

    group_bins: dict[str, dict[int, dict[str, float]]] = {}
    if group_col is not None and group_col in train_df.columns:
        gv = train_df[group_col].astype(str).to_numpy()
        for g in np.unique(gv):
            g_map: dict[int, dict[str, float]] = {}
            for b in range(len(_BASE_MAG_EDGES) - 1):
                sel = (gv == g) & (mb == b)
                if np.sum(sel) >= min_bin_n:
                    q10, q50, q90 = np.quantile(err[sel], [0.10, 0.50, 0.90])
                    g_map[int(b)] = {
                        "q10": float(q10),
                        "q50": float(q50),
                        "q90": float(q90),
                        "zfrac": float(np.mean(y[sel] <= 0.0)),
                        "n": int(np.sum(sel)),
                    }
            group_bins[str(g)] = g_map

    return {
        "window_days": int(window_days),
        "group_col": group_col,
        "global_bins": global_bins,
        "group_bins": group_bins,
    }


def apply_nbm_err_range_table(
    table: dict[str, Any],
    eval_df: pd.DataFrame,
    *,
    nbm_col: str = "nbm_snow_in",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(snow_in, p10_in, p50_in, p90_in)` for NBM + empirical error range."""
    window_days = int(table["window_days"])
    group_col = table["group_col"]
    global_bins = table["global_bins"]
    group_bins = table["group_bins"]

    n = np.maximum(0.0, np.nan_to_num(eval_df[nbm_col].to_numpy(dtype=np.float64), nan=0.0))
    mb = _mag_bins(n, window_days=window_days)
    gv = eval_df[group_col].astype(str).to_numpy() if (group_col and group_col in eval_df.columns) else None

    p10 = np.empty(len(eval_df), dtype=np.float64)
    p50 = np.empty(len(eval_df), dtype=np.float64)
    p90 = np.empty(len(eval_df), dtype=np.float64)

    for i in range(len(eval_df)):
        b = int(mb[i])
        stats = None
        if gv is not None:
            g_map = group_bins.get(str(gv[i])) or group_bins.get(gv[i])
            if g_map and (b in g_map or str(b) in g_map):
                stats = g_map.get(b) or g_map.get(str(b))
        if stats is None:
            stats = global_bins.get(b) or global_bins.get(str(b))
        assert stats is not None
        lo = 0.0 if stats["zfrac"] >= 0.10 else max(0.0, n[i] + stats["q10"])
        md = max(lo, n[i] + stats["q50"])
        hi = max(md, n[i] + stats["q90"])
        p10[i], p50[i], p90[i] = lo, md, hi

    return n, p10, p50, p90


def build_nbm_err_range_oof(
    df: pd.DataFrame,
    *,
    target_col: str = "obs_snow_in",
    nbm_col: str = "nbm_snow_in",
    group_col: str | None = "lead_bucket",
    window_days: int = 1,
    wy_col: str = "water_year",
) -> pd.DataFrame:
    """Compute OOF `nbm_err_range` predictions (WY24<->WY25 within dev, full-dev on test)."""
    out_pt = np.zeros(len(df), dtype=np.float64)
    out_10 = np.zeros(len(df), dtype=np.float64)
    out_50 = np.zeros(len(df), dtype=np.float64)
    out_90 = np.zeros(len(df), dtype=np.float64)

    is_dev = (df["split"] == "dev").to_numpy()
    wys = df[wy_col].to_numpy(dtype=int)
    for val_wy in sorted(np.unique(wys[is_dev])):
        tr = is_dev & (wys != val_wy)
        va = is_dev & (wys == val_wy)
        tbl = fit_nbm_err_range_table(
            df.loc[tr], target_col=target_col, nbm_col=nbm_col,
            group_col=group_col, window_days=window_days,
        )
        pt, p10, p50, p90 = apply_nbm_err_range_table(tbl, df.loc[va], nbm_col=nbm_col)
        out_pt[va], out_10[va], out_50[va], out_90[va] = pt, p10, p50, p90

    if np.any(~is_dev):
        tbl_all = fit_nbm_err_range_table(
            df.loc[is_dev], target_col=target_col, nbm_col=nbm_col,
            group_col=group_col, window_days=window_days,
        )
        va = ~is_dev
        pt, p10, p50, p90 = apply_nbm_err_range_table(tbl_all, df.loc[va], nbm_col=nbm_col)
        out_pt[va], out_10[va], out_50[va], out_90[va] = pt, p10, p50, p90

    return pd.DataFrame(
        {
            "snow_in": out_pt,
            "snow_p10_in": out_10,
            "snow_p50_in": out_50,
            "snow_p90_in": out_90,
        },
        index=df.index,
    )
