"""Track 2: NBM-only storm-conditioned sharpness experiment (zero extra wait beyond 13:10 UTC).

Evaluates strictly on dev (WY2024-WY2026, non-sealed stations per splits_v3.json)
using leave-one-water-year-out OOF CV. NEVER touches WY2023 or sealed stations.

Models compared on identical dev OOF pairs for 1d, 3d, 7d, 11d windows:
  1. eb_rel_k60_base  : Live ranges.py / s3_eb_rel_k60 baseline (region, window, NBM total only)
  2. eb_regime_k60    : Regime-stratified EB table (cold_locked vs moderate vs warm_borderline)
  3. nbm_emos_hetero  : Parametric heteroscedastic split-normal EMOS driven by NBM storm features
  4. gbdt_q_raw       : Storm-conditioned Quantile GBDT (hurdle + residual-anchored)
  5. gbdt_cqr         : Conformalized Quantile Regression (inner-OOF scaled CQR on gbdt_q_raw)
  6. gbdt_hetero_dist : Heteroscedastic 2-stage GBDT (location + inner-OOF asymmetric scale)

Enforces strict monotonicity:
  - 0 <= P10 <= P25 <= P50 <= P75 <= P90
  - 1d <= 3d <= 7d <= 11d for every quantile and point forecast
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from snowfall.backtest.score import _compute_crps_array
from snowfall.v3.honest_range import CLIMATE_GROUPS, _BASE_MAG_EDGES, _mag_bins
from snowfall.v3.nbm_version_check import build_aligned_daily_nbm
from snowfall.v3.paths import V3_DATA_DIR
from snowfall.v3.splits_v3 import SPLITS_V3_JSON, assign_split_column
from snowfall.verify.metrics import fair_crps

WINDOWS_DAYS: tuple[int, ...] = (1, 3, 7, 11)
Q_LEVELS: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)
Q_COLS: tuple[str, ...] = (
    "snow_p10_in",
    "snow_p25_in",
    "snow_p50_in",
    "snow_p75_in",
    "snow_p90_in",
)

OUT_DIR = Path(__file__).resolve().parent
RESULTS_CSV = OUT_DIR / "results_nbm_cond.csv"

_GRP_NAMES = sorted(set(CLIMATE_GROUPS.values()))
_GRP_ID = {g: float(i) for i, g in enumerate(_GRP_NAMES)}
_REG_NAMES = sorted(CLIMATE_GROUPS.keys())
_REG_ID = {r: float(i) for i, r in enumerate(_REG_NAMES)}

NBM_COND_FEATURES: list[str] = [
    # Core NBM snowfall & QPF magnitude / structure
    "nbm_total_in",
    "nbm_qpf_total_in",
    "nbm_max_day_in",
    "nbm_n_wet_days",
    "nbm_wet_frac",
    "nbm_snow_conc",
    "nbm_d12_snow_in",
    "nbm_late_share",
    "nbm_implied_slr",
    # NBM SLR & temperature / thermal margin
    "nbm_slr_mean",
    "nbm_slr_snow_wmean",
    "nbm_slr_min",
    "t2m_adj_mean",
    "t2m_adj_min",
    "t2m_adj_max",
    "t2m_adj_snow_wmean",
    "t2m_adj_wet_max",
    # Snow level vs station elevation & rain/freezing risk
    "nbm_snow_level_mean",
    "elev_minus_sl_mean",
    "elev_minus_sl_min",
    "elev_minus_sl_snow_wmean",
    "frac_days_above_sl",
    "freezing_frac",
    "wet_freezing_frac",
    "borderline_qpf_frac",
    "rain_risk_qpf_in",
    # Wind & compaction
    "nbm_gust_mean",
    "nbm_gust_max",
    "nbm_gust_snow_wmean",
    # NBM internal spread at days 1-2 (available at 13:10 UTC)
    "nbm_d12_spread_in",
    "nbm_d12_rel_spread",
    "nbm_d12_skew_in",
    "nbm_d12_p50_diff_in",
    # Physics NBM snowfall & terrain / seasonality / region
    "phys_nbm_total_in",
    "wind_comp_total_in",
    "elevation_ft",
    "dz_nbm_ft",
    "sin_doy",
    "cos_doy",
    "region_id",
    "climate_group_id",
]


# ---------------------------------------------------------------------------
# 1. Data Loading & Strictly NBM-Only Feature Engineering (13:10 UTC)
# ---------------------------------------------------------------------------


def build_dev_nbm_windows() -> dict[int, pd.DataFrame]:
    """Load dev-only (WY2024-WY2026, non-sealed) NBM daily data and aggregate W-day windows."""
    splits = json.loads(SPLITS_V3_JSON.read_text(encoding="utf-8"))
    sealed_st = set(splits["sealed_station_ids"])
    sealed_wy = int(splits["sealed_winter_wy"])

    daily = build_aligned_daily_nbm()
    daily["split"] = assign_split_column(daily, splits)
    daily = daily[daily["split"] == "dev"].copy().reset_index(drop=True)

    # Hard leakage guardrails
    assert sealed_wy not in set(daily["water_year"].unique()), "Sealed WY2023 leaked into dev!"
    assert set(daily["station_id"].astype(str)).isdisjoint(sealed_st), "Sealed station leaked into dev!"
    assert set(daily["water_year"].astype(int).unique()) == {2024, 2025, 2026}, (
        f"Unexpected dev WYs: {sorted(daily['water_year'].unique())}"
    )

    # Daily strictly-NBM-only physics & thermal features
    dz = np.nan_to_num(daily["dz_nbm_ft"].to_numpy(dtype=np.float64), nan=0.0)
    t2m_adj = daily["nbm_t2m_c"].to_numpy(dtype=np.float64) - 0.0020 * dz
    elev_minus_sl = (
        daily["elevation_ft"].to_numpy(dtype=np.float64)
        - daily["nbm_snow_level_ft"].to_numpy(dtype=np.float64)
    )
    qpf = np.maximum(0.0, np.nan_to_num(daily["nbm_qpf_in"].to_numpy(dtype=np.float64), nan=0.0))
    snow = np.maximum(0.0, np.nan_to_num(daily["nbm_snow_in"].to_numpy(dtype=np.float64), nan=0.0))
    gust = np.nan_to_num(daily["nbm_gust_mph"].to_numpy(dtype=np.float64), nan=12.0)

    # Phase / snow probability & physics snowfall (identical to features_v3.py NBM-only branch)
    p_snow = 1.0 / (1.0 + np.exp(np.clip((np.nan_to_num(t2m_adj, nan=-2.0) - 1.0) / 1.0, -20.0, 20.0)))
    slr_phys = np.clip(7.0 - 0.85 * np.nan_to_num(t2m_adj, nan=-2.0), 5.0, 24.0)
    oro = np.clip(1.0 + dz / 10000.0, 0.85, 1.25)
    phys = np.maximum(0.0, qpf * oro * p_snow * slr_phys)
    wind_fac = 1.0 - 0.22 * np.clip((gust - 18.0) / 30.0, 0.0, 1.0)
    warm_fac = np.clip((np.nan_to_num(t2m_adj, nan=-3.0) + 8.0) / 8.0, 0.25, 1.0)
    depth_fac = np.clip((phys - 4.0) / 14.0, 0.0, 1.0)

    daily["t2m_adj_c"] = t2m_adj
    daily["elev_minus_sl_ft"] = elev_minus_sl
    daily["p_snow_day"] = p_snow
    daily["phys_nbm_snow_in"] = phys
    daily["wind_comp_snow_in"] = phys * wind_fac * (1.0 - 0.16 * warm_fac * depth_fac)

    # Helper columns for weighted window aggregations
    daily["_wet_nbm"] = (snow >= 0.25).astype(np.float64)
    daily["_above_sl"] = (elev_minus_sl >= 0.0).astype(np.float64)
    daily["_freezing"] = (t2m_adj <= 0.0).astype(np.float64)
    daily["_t_w_snow"] = t2m_adj * snow
    daily["_sl_w_snow"] = elev_minus_sl * snow
    daily["_slr_w_snow"] = daily["nbm_slr"].to_numpy(dtype=np.float64) * snow
    daily["_gust_w_snow"] = gust * snow
    daily["_t2m_wet"] = np.where(snow >= 0.25, t2m_adj, np.nan)
    daily["_psnow_w_qpf"] = p_snow * qpf
    borderline_day = ((t2m_adj >= -2.0) & (t2m_adj <= 2.5)) | (np.abs(elev_minus_sl) <= 1000.0)
    rain_risk_day = (t2m_adj > -1.0) | (elev_minus_sl < 500.0)
    daily["_borderline_qpf"] = np.where(borderline_day, qpf, 0.0)
    daily["_rain_risk_qpf"] = np.where(rain_risk_day, qpf, 0.0)

    # Days 1-2 NBM internal spread (available at 13:10 UTC)
    is_d12 = daily["lead_hours"] <= 48
    p10_d = np.nan_to_num(daily["nbm_p10_in"].to_numpy(dtype=np.float64), nan=0.0)
    p50_d = np.nan_to_num(daily["nbm_p50_in"].to_numpy(dtype=np.float64), nan=0.0)
    p90_d = np.nan_to_num(daily["nbm_p90_in"].to_numpy(dtype=np.float64), nan=0.0)
    daily["_d12_snow"] = np.where(is_d12, snow, 0.0)
    daily["_d12_spread"] = np.where(is_d12, np.maximum(0.0, p90_d - p10_d), 0.0)
    daily["_d12_skew"] = np.where(is_d12, (p90_d - p50_d) - (p50_d - p10_d), 0.0)
    daily["_d12_p50_diff"] = np.where(is_d12, snow - p50_d, 0.0)

    doy = pd.to_datetime(daily["valid_end_utc"], utc=True).dt.dayofyear.to_numpy(dtype=np.float64)
    daily["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    daily["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)

    wdfs: dict[int, pd.DataFrame] = {}
    for w in WINDOWS_DAYS:
        sub = daily[daily["lead_hours"] <= 24 * w]
        grp = sub.groupby(["station_id", "init_time_utc"], sort=False)
        g = grp.agg(
            _n=("lead_hours", "count"),
            region=("region", "first"),
            water_year=("water_year", "first"),
            valid_end_utc=("valid_end_utc", "max"),
            nbm_total_in=("nbm_snow_in", "sum"),
            obs_total_in=("obs_snow_in", "sum"),
            nbm_qpf_total_in=("nbm_qpf_in", "sum"),
            nbm_max_day_in=("nbm_snow_in", "max"),
            nbm_n_wet_days=("_wet_nbm", "sum"),
            nbm_slr_mean=("nbm_slr", "mean"),
            nbm_slr_min=("nbm_slr", "min"),
            nbm_snow_level_mean=("nbm_snow_level_ft", "mean"),
            elev_minus_sl_mean=("elev_minus_sl_ft", "mean"),
            elev_minus_sl_min=("elev_minus_sl_ft", "min"),
            frac_days_above_sl=("_above_sl", "mean"),
            freezing_frac=("_freezing", "mean"),
            t2m_adj_mean=("t2m_adj_c", "mean"),
            t2m_adj_min=("t2m_adj_c", "min"),
            t2m_adj_max=("t2m_adj_c", "max"),
            t2m_adj_wet_max=("_t2m_wet", "max"),
            nbm_gust_mean=("nbm_gust_mph", "mean"),
            nbm_gust_max=("nbm_gust_mph", "max"),
            phys_nbm_total_in=("phys_nbm_snow_in", "sum"),
            wind_comp_total_in=("wind_comp_snow_in", "sum"),
            elevation_ft=("elevation_ft", "first"),
            dz_nbm_ft=("dz_nbm_ft", "first"),
            sin_doy=("sin_doy", "first"),
            cos_doy=("cos_doy", "first"),
            _t_w_snow=("_t_w_snow", "sum"),
            _sl_w_snow=("_sl_w_snow", "sum"),
            _slr_w_snow=("_slr_w_snow", "sum"),
            _gust_w_snow=("_gust_w_snow", "sum"),
            _psnow_w_qpf=("_psnow_w_qpf", "sum"),
            _borderline_qpf=("_borderline_qpf", "sum"),
            rain_risk_qpf_in=("_rain_risk_qpf", "sum"),
            nbm_d12_snow_in=("_d12_snow", "sum"),
            nbm_d12_spread_in=("_d12_spread", "sum"),
            nbm_d12_skew_in=("_d12_skew", "sum"),
            nbm_d12_p50_diff_in=("_d12_p50_diff", "sum"),
        ).reset_index()

        g = g[g["_n"] == w].drop(columns=["_n"]).copy()
        nbm_tot = np.maximum(0.0, g["nbm_total_in"].to_numpy(dtype=np.float64))
        qpf_tot = np.maximum(0.0, g["nbm_qpf_total_in"].to_numpy(dtype=np.float64))

        g["nbm_wet_frac"] = g["nbm_n_wet_days"] / float(w)
        g["nbm_snow_conc"] = g["nbm_max_day_in"] / np.maximum(0.25, nbm_tot)
        g["nbm_late_share"] = np.where(
            nbm_tot > 0.05,
            np.clip((nbm_tot - g["nbm_d12_snow_in"]) / np.maximum(0.05, nbm_tot), 0.0, 1.0),
            0.0,
        )
        g["nbm_implied_slr"] = np.clip(nbm_tot / np.maximum(0.05, qpf_tot), 0.0, 35.0)
        g["t2m_adj_snow_wmean"] = np.where(
            nbm_tot > 0.05, g["_t_w_snow"] / np.maximum(0.05, nbm_tot), g["t2m_adj_mean"]
        )
        g["elev_minus_sl_snow_wmean"] = np.where(
            nbm_tot > 0.05, g["_sl_w_snow"] / np.maximum(0.05, nbm_tot), g["elev_minus_sl_mean"]
        )
        g["nbm_slr_snow_wmean"] = np.where(
            nbm_tot > 0.05, g["_slr_w_snow"] / np.maximum(0.05, nbm_tot), g["nbm_slr_mean"]
        )
        g["nbm_gust_snow_wmean"] = np.where(
            nbm_tot > 0.05, g["_gust_w_snow"] / np.maximum(0.05, nbm_tot), g["nbm_gust_mean"]
        )
        g["t2m_adj_wet_max"] = g["t2m_adj_wet_max"].fillna(g["t2m_adj_max"])
        g["wet_freezing_frac"] = np.where(
            qpf_tot > 0.02, g["_psnow_w_qpf"] / np.maximum(0.02, qpf_tot), g["freezing_frac"]
        )
        g["borderline_qpf_frac"] = np.where(
            qpf_tot > 0.02, g["_borderline_qpf"] / np.maximum(0.02, qpf_tot), 0.0
        )
        g["nbm_d12_rel_spread"] = g["nbm_d12_spread_in"] / np.maximum(
            0.5, g["nbm_d12_snow_in"].to_numpy(dtype=np.float64)
        )

        g = g.drop(
            columns=["_t_w_snow", "_sl_w_snow", "_slr_w_snow", "_gust_w_snow", "_psnow_w_qpf", "_borderline_qpf"]
        )
        g["window_days"] = int(w)
        g["climate_group"] = g["region"].map(CLIMATE_GROUPS).fillna("eastern_low")
        g["region_id"] = g["region"].map(_REG_ID).fillna(0.0)
        g["climate_group_id"] = g["climate_group"].map(_GRP_ID).fillna(0.0)

        # Strictly issue-time storm thermal regime tag (used by eb_regime_k60 & subgroup evaluation)
        t_sw = g["t2m_adj_snow_wmean"].to_numpy(dtype=np.float64)
        sl_sw = g["elev_minus_sl_snow_wmean"].to_numpy(dtype=np.float64)
        regime = np.full(len(g), "moderate", dtype=object)
        regime[(t_sw <= -3.0) & (sl_sw >= 1000.0)] = "cold_locked"
        regime[(t_sw > -1.0) | (sl_sw < 500.0)] = "warm_borderline"
        g["storm_regime"] = regime

        g = g.sort_values(["station_id", "init_time_utc"]).reset_index(drop=True)
        wdfs[w] = g

    return wdfs


# ---------------------------------------------------------------------------
# 2. Monotonicity Enforcement (5 Quantiles + 4 Windows)
# ---------------------------------------------------------------------------


def enforce_5q_window_monotonicity(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce 0 <= P10 <= P25 <= P50 <= P75 <= P90 and 1d <= 3d <= 7d <= 11d."""
    out = df.copy()
    out["_orig_pos"] = np.arange(len(out), dtype=np.int64)
    out = out.sort_values(["station_id", "init_time_utc", "window_days"], kind="mergesort").reset_index(drop=True)

    keys_st = out["station_id"].to_numpy()
    keys_it = out["init_time_utc"].to_numpy()
    n = len(out)
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = (keys_st[1:] != keys_st[:-1]) | (keys_it[1:] != keys_it[:-1])
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], n)

    arrs = [out[c].to_numpy(dtype=np.float64, copy=True) for c in Q_COLS]
    for s, e in zip(starts, ends):
        prev = np.zeros(e - s, dtype=np.float64)
        for k in range(len(arrs)):
            v = np.maximum(prev, np.nan_to_num(arrs[k][s:e], nan=0.0))
            v = np.maximum.accumulate(v)
            arrs[k][s:e] = v
            prev = v
    for c, a in zip(Q_COLS, arrs):
        out[c] = a

    if "snow_in" in out.columns:
        am = out["snow_in"].to_numpy(dtype=np.float64, copy=True)
        for s, e in zip(starts, ends):
            am[s:e] = np.maximum.accumulate(np.maximum(0.0, np.nan_to_num(am[s:e], nan=0.0)))
        out["snow_in"] = am

    return out.sort_values("_orig_pos", kind="mergesort").drop(columns=["_orig_pos"]).reset_index(drop=True)


def assert_5q_monotonicity(df: pd.DataFrame, tol: float = 1e-9) -> None:
    s = df.sort_values(["station_id", "init_time_utc", "window_days"], kind="mergesort").reset_index(drop=True)
    # Check quantile ordering across all rows
    vals = [s[c].to_numpy(dtype=np.float64) for c in Q_COLS]
    assert np.all(vals[0] >= -tol), f"Negative P10 violations: {int(np.sum(vals[0] < -tol))}"
    for k in range(len(vals) - 1):
        viols = int(np.sum(vals[k + 1] < vals[k] - tol))
        assert viols == 0, f"Quantile crossing between {Q_COLS[k]} and {Q_COLS[k+1]}: {viols}"

    # Check window monotonicity per (station_id, init_time_utc)
    same_key = (s["station_id"].to_numpy()[1:] == s["station_id"].to_numpy()[:-1]) & (
        s["init_time_utc"].to_numpy()[1:] == s["init_time_utc"].to_numpy()[:-1]
    )
    for c, a in zip(Q_COLS, vals):
        viols = int(np.sum(same_key & (np.diff(a) < -tol)))
        assert viols == 0, f"Window monotonicity violations in {c}: {viols}"
    if "snow_in" in s.columns:
        am = s["snow_in"].to_numpy(dtype=np.float64)
        viols = int(np.sum(same_key & (np.diff(am) < -tol)))
        assert viols == 0, f"Window monotonicity violations in snow_in: {viols}"


# ---------------------------------------------------------------------------
# 3. Models (All Strictly NBM-Only)
# ---------------------------------------------------------------------------


def _rel_5q_stats(err: np.ndarray, nbm: np.ndarray, y: np.ndarray, w: int) -> dict[str, float]:
    denom = np.maximum(0.5 * math.sqrt(max(1, w)), nbm)
    rel = err / denom
    qs = np.quantile(rel, Q_LEVELS)
    return {
        "rq10": float(qs[0]),
        "rq25": float(qs[1]),
        "rq50": float(qs[2]),
        "rq75": float(qs[3]),
        "rq90": float(qs[4]),
        "zfrac": float(np.mean(y <= 0.0)),
        "mean_err": float(np.mean(err)),
        "n": int(len(err)),
    }


def fit_eb_rel_5q(train_df: pd.DataFrame, window_days: int, shrink_k: float = 60.0) -> dict[str, Any]:
    """Exact s3_eb_rel_k60 baseline extended cleanly to 5 quantiles (P10, P25, P50, P75, P90)."""
    y = train_df["obs_total_in"].to_numpy(dtype=np.float64)
    n = np.maximum(0.0, train_df["nbm_total_in"].to_numpy(dtype=np.float64))
    err = y - n
    mb = _mag_bins(n, window_days)
    reg = train_df["region"].astype(str).to_numpy()
    grp = train_df["climate_group"].astype(str).to_numpy()

    n_bins = len(_BASE_MAG_EDGES) - 1
    overall = _rel_5q_stats(err, n, y, window_days)
    global_rel: dict[int, dict[str, float]] = {}
    for b in range(n_bins):
        sel = mb == b
        global_rel[b] = _rel_5q_stats(err[sel], n[sel], y[sel], window_days) if np.sum(sel) >= 15 else dict(overall)

    keys_blend = ("rq10", "rq25", "rq50", "rq75", "rq90", "zfrac", "mean_err")
    group_rel: dict[str, dict[int, dict[str, float]]] = {}
    for g in sorted(np.unique(grp)):
        gr: dict[int, dict[str, float]] = {}
        for b in range(n_bins):
            sel = (grp == g) & (mb == b)
            cnt = int(np.sum(sel))
            prior = global_rel[b]
            if cnt >= 10:
                sr = _rel_5q_stats(err[sel], n[sel], y[sel], window_days)
                wg = cnt / (cnt + 30.0)
                gr[b] = {k: wg * sr[k] + (1.0 - wg) * prior[k] for k in keys_blend}
                gr[b]["n"] = cnt
            else:
                gr[b] = dict(prior)
                gr[b]["n"] = cnt
        group_rel[g] = gr

    reg_rel: dict[str, dict[int, dict[str, float]]] = {}
    for r in sorted(np.unique(reg)):
        gname = CLIMATE_GROUPS[r]
        rr: dict[int, dict[str, float]] = {}
        for b in range(n_bins):
            sel = (reg == r) & (mb == b)
            cnt = int(np.sum(sel))
            prior = group_rel.get(gname, global_rel)[b]
            if cnt >= 5:
                sr = _rel_5q_stats(err[sel], n[sel], y[sel], window_days)
                wr = cnt / (cnt + shrink_k)
                rr[b] = {k: wr * sr[k] + (1.0 - wr) * prior[k] for k in keys_blend}
                rr[b]["n"] = cnt
            else:
                rr[b] = dict(prior)
                rr[b]["n"] = cnt
        reg_rel[r] = rr

    return {
        "window_days": int(window_days),
        "global_rel": global_rel,
        "group_rel": group_rel,
        "reg_rel": reg_rel,
    }


def apply_eb_rel_5q(tbl: dict[str, Any], eval_df: pd.DataFrame) -> pd.DataFrame:
    w = int(tbl["window_days"])
    n = np.maximum(0.0, eval_df["nbm_total_in"].to_numpy(dtype=np.float64))
    mb = _mag_bins(n, w)
    regs = eval_df["region"].astype(str).to_numpy()
    grps = eval_df["climate_group"].astype(str).to_numpy()
    denom = np.maximum(0.5 * math.sqrt(max(1, w)), n)

    out_q = {q: np.empty(len(eval_df), dtype=np.float64) for q in Q_LEVELS}
    pt = np.empty(len(eval_df), dtype=np.float64)

    for i in range(len(eval_df)):
        b = int(mb[i])
        sr = tbl["reg_rel"].get(regs[i], tbl["group_rel"].get(grps[i], tbl["global_rel"]))[b]
        zf = sr["zfrac"]
        p10 = 0.0 if zf >= 0.10 else max(0.0, n[i] + sr["rq10"] * denom[i])
        p25 = 0.0 if zf >= 0.25 else max(p10, n[i] + sr["rq25"] * denom[i])
        p50 = max(p25, n[i] + sr["rq50"] * denom[i])
        p75 = max(p50, n[i] + sr["rq75"] * denom[i])
        p90 = max(p75, n[i] + sr["rq90"] * denom[i])
        out_q[0.10][i], out_q[0.25][i], out_q[0.50][i], out_q[0.75][i], out_q[0.90][i] = p10, p25, p50, p75, p90
        pt[i] = max(0.0, n[i] + sr["mean_err"])

    return pd.DataFrame(
        {
            "station_id": eval_df["station_id"].to_numpy(),
            "init_time_utc": eval_df["init_time_utc"].to_numpy(),
            "region": regs,
            "window_days": w,
            "snow_in": pt,
            "snow_p10_in": out_q[0.10],
            "snow_p25_in": out_q[0.25],
            "snow_p50_in": out_q[0.50],
            "snow_p75_in": out_q[0.75],
            "snow_p90_in": out_q[0.90],
        }
    )


def fit_eb_regime_5q(train_df: pd.DataFrame, window_days: int, shrink_k: float = 60.0) -> dict[str, Any]:
    """Regime-stratified EB table: (region, storm_regime, mag_bin) shrunk toward (group, regime, bin) -> base."""
    base = fit_eb_rel_5q(train_df, window_days, shrink_k=shrink_k)
    y = train_df["obs_total_in"].to_numpy(dtype=np.float64)
    n = np.maximum(0.0, train_df["nbm_total_in"].to_numpy(dtype=np.float64))
    err = y - n
    mb = _mag_bins(n, window_days)
    reg = train_df["region"].astype(str).to_numpy()
    grp = train_df["climate_group"].astype(str).to_numpy()
    rgm = train_df["storm_regime"].astype(str).to_numpy()

    n_bins = len(_BASE_MAG_EDGES) - 1
    regimes = ("cold_locked", "moderate", "warm_borderline")
    keys_blend = ("rq10", "rq25", "rq50", "rq75", "rq90", "zfrac", "mean_err")

    # Global per-regime
    glob_rgm: dict[tuple[str, int], dict[str, float]] = {}
    for rm in regimes:
        for b in range(n_bins):
            sel = (rgm == rm) & (mb == b)
            cnt = int(np.sum(sel))
            prior = base["global_rel"][b]
            if cnt >= 15:
                sr = _rel_5q_stats(err[sel], n[sel], y[sel], window_days)
                wg = cnt / (cnt + 25.0)
                glob_rgm[(rm, b)] = {k: wg * sr[k] + (1.0 - wg) * prior[k] for k in keys_blend}
            else:
                glob_rgm[(rm, b)] = dict(prior)

    # Climate-group per-regime
    grp_rgm: dict[tuple[str, str, int], dict[str, float]] = {}
    for g in sorted(np.unique(grp)):
        for rm in regimes:
            for b in range(n_bins):
                sel = (grp == g) & (rgm == rm) & (mb == b)
                cnt = int(np.sum(sel))
                # Prior blends global-regime and group-unconditioned
                p_gr = glob_rgm[(rm, b)]
                p_gu = base["group_rel"][g][b]
                prior = {k: 0.65 * p_gr[k] + 0.35 * p_gu[k] for k in keys_blend}
                if cnt >= 10:
                    sr = _rel_5q_stats(err[sel], n[sel], y[sel], window_days)
                    wg = cnt / (cnt + 30.0)
                    grp_rgm[(g, rm, b)] = {k: wg * sr[k] + (1.0 - wg) * prior[k] for k in keys_blend}
                else:
                    grp_rgm[(g, rm, b)] = dict(prior)

    # Region per-regime
    reg_rgm: dict[tuple[str, str, int], dict[str, float]] = {}
    for r in sorted(np.unique(reg)):
        gname = CLIMATE_GROUPS[r]
        for rm in regimes:
            for b in range(n_bins):
                sel = (reg == r) & (rgm == rm) & (mb == b)
                cnt = int(np.sum(sel))
                prior = grp_rgm.get((gname, rm, b), glob_rgm[(rm, b)])
                if cnt >= 8:
                    sr = _rel_5q_stats(err[sel], n[sel], y[sel], window_days)
                    wr = cnt / (cnt + shrink_k)
                    reg_rgm[(r, rm, b)] = {k: wr * sr[k] + (1.0 - wr) * prior[k] for k in keys_blend}
                else:
                    reg_rgm[(r, rm, b)] = dict(prior)

    return {
        "window_days": int(window_days),
        "glob_rgm": glob_rgm,
        "grp_rgm": grp_rgm,
        "reg_rgm": reg_rgm,
    }


def apply_eb_regime_5q(tbl: dict[str, Any], eval_df: pd.DataFrame) -> pd.DataFrame:
    w = int(tbl["window_days"])
    n = np.maximum(0.0, eval_df["nbm_total_in"].to_numpy(dtype=np.float64))
    mb = _mag_bins(n, w)
    regs = eval_df["region"].astype(str).to_numpy()
    grps = eval_df["climate_group"].astype(str).to_numpy()
    rgms = eval_df["storm_regime"].astype(str).to_numpy()
    denom = np.maximum(0.5 * math.sqrt(max(1, w)), n)

    out_q = {q: np.empty(len(eval_df), dtype=np.float64) for q in Q_LEVELS}
    pt = np.empty(len(eval_df), dtype=np.float64)

    for i in range(len(eval_df)):
        b = int(mb[i])
        r, g, rm = regs[i], grps[i], rgms[i]
        sr = tbl["reg_rgm"].get((r, rm, b), tbl["grp_rgm"].get((g, rm, b), tbl["glob_rgm"][(rm, b)]))
        zf = sr["zfrac"]
        p10 = 0.0 if zf >= 0.10 else max(0.0, n[i] + sr["rq10"] * denom[i])
        p25 = 0.0 if zf >= 0.25 else max(p10, n[i] + sr["rq25"] * denom[i])
        p50 = max(p25, n[i] + sr["rq50"] * denom[i])
        p75 = max(p50, n[i] + sr["rq75"] * denom[i])
        p90 = max(p75, n[i] + sr["rq90"] * denom[i])
        out_q[0.10][i], out_q[0.25][i], out_q[0.50][i], out_q[0.75][i], out_q[0.90][i] = p10, p25, p50, p75, p90
        pt[i] = max(0.0, n[i] + sr["mean_err"])

    return pd.DataFrame(
        {
            "station_id": eval_df["station_id"].to_numpy(),
            "init_time_utc": eval_df["init_time_utc"].to_numpy(),
            "region": regs,
            "window_days": w,
            "snow_in": pt,
            "snow_p10_in": out_q[0.10],
            "snow_p25_in": out_q[0.25],
            "snow_p50_in": out_q[0.50],
            "snow_p75_in": out_q[0.75],
            "snow_p90_in": out_q[0.90],
        }
    )


def _pinball_loss(y: np.ndarray, yhat: np.ndarray, tau: float) -> np.ndarray:
    e = y - yhat
    return np.where(e >= 0.0, tau * e, (tau - 1.0) * e)


def fit_nbm_emos_hetero(train_df: pd.DataFrame, window_days: int) -> dict[str, Any]:
    """Censored Split-Normal Heteroscedastic EMOS conditioned ONLY on NBM storm features."""
    def _design(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        nbm = np.maximum(0.0, np.nan_to_num(df["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
        qpf = np.maximum(0.0, np.nan_to_num(df["nbm_qpf_total_in"].to_numpy(dtype=np.float64), nan=0.0))
        phys = np.maximum(0.0, np.nan_to_num(df["phys_nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
        t_sw = np.clip(np.nan_to_num(df["t2m_adj_snow_wmean"].to_numpy(dtype=np.float64), nan=-2.0) / 10.0, -2.5, 1.5)
        sl_m = np.clip(np.nan_to_num(df["elev_minus_sl_snow_wmean"].to_numpy(dtype=np.float64), nan=0.0) / 3000.0, -2.0, 2.5)
        dz = np.clip(np.nan_to_num(df["dz_nbm_ft"].to_numpy(dtype=np.float64), nan=0.0) / 2000.0, -2.0, 2.5)
        b_qpf = np.clip(np.nan_to_num(df["borderline_qpf_frac"].to_numpy(dtype=np.float64), nan=0.0), 0.0, 1.0)
        d12_sp = np.clip(np.nan_to_num(df["nbm_d12_spread_in"].to_numpy(dtype=np.float64), nan=0.0) / 5.0, 0.0, 5.0)
        gust = np.clip((np.nan_to_num(df["nbm_gust_max"].to_numpy(dtype=np.float64), nan=15.0) - 15.0) / 25.0, -1.0, 3.0)
        wet_fr = np.clip(np.nan_to_num(df["wet_freezing_frac"].to_numpy(dtype=np.float64), nan=0.5), 0.0, 1.0)

        X_mu = np.column_stack([np.ones(len(df)), nbm, phys - nbm, qpf, nbm * t_sw, nbm * dz, nbm * b_qpf])
        X_sig = np.column_stack([
            np.ones(len(df)),
            np.log1p(nbm),
            t_sw,
            sl_m,
            b_qpf,
            d12_sp,
            gust,
            wet_fr,
        ])
        return X_mu, X_sig

    n_mu, n_sig = 7, 8
    z90, z75 = 1.28155, 0.67449

    def _fit_one(sub: pd.DataFrame) -> np.ndarray:
        Xm, Xs = _design(sub)
        y = sub["obs_total_in"].to_numpy(dtype=np.float64)
        p0 = np.zeros(n_mu + 2 * n_sig, dtype=np.float64)
        p0[1] = 0.90  # nbm slope
        p0[n_mu] = math.log(0.4 * math.sqrt(window_days))
        p0[n_mu + 1] = 0.7
        p0[n_mu + n_sig] = math.log(0.5 * math.sqrt(window_days))
        p0[n_mu + n_sig + 1] = 0.7

        def _obj(p: np.ndarray) -> float:
            b_mu = p[:n_mu]
            b_lo = p[n_mu : n_mu + n_sig]
            b_hi = p[n_mu + n_sig :]
            mu = Xm @ b_mu
            sig_lo = np.exp(np.clip(Xs @ b_lo, -3.5, 3.5))
            sig_hi = np.exp(np.clip(Xs @ b_hi, -3.5, 3.5))
            p10 = np.maximum(0.0, mu - z90 * sig_lo)
            p25 = np.maximum(p10, mu - z75 * sig_lo)
            p50 = np.maximum(p25, mu)
            p75 = np.maximum(p50, mu + z75 * sig_hi)
            p90 = np.maximum(p75, mu + z90 * sig_hi)
            loss = (
                _pinball_loss(y, p10, 0.10)
                + _pinball_loss(y, p25, 0.25)
                + _pinball_loss(y, p50, 0.50)
                + _pinball_loss(y, p75, 0.75)
                + _pinball_loss(y, p90, 0.90)
            )
            reg = 1e-3 * (np.sum(b_mu[2:] ** 2) + np.sum(b_lo[1:] ** 2) + np.sum(b_hi[1:] ** 2))
            return float(np.mean(loss) + reg)

        res = minimize(_obj, p0, method="BFGS", options={"maxiter": 120})
        return res.x

    params_by_grp: dict[str, np.ndarray] = {}
    params_global = _fit_one(train_df)
    for g, sub in train_df.groupby("climate_group", sort=True):
        params_by_grp[str(g)] = _fit_one(sub) if len(sub) >= 300 else params_global

    return {
        "window_days": int(window_days),
        "params_global": params_global,
        "params_by_grp": params_by_grp,
        "design_fn": _design,
        "n_mu": n_mu,
        "n_sig": n_sig,
    }


def apply_nbm_emos_hetero(bundle: dict[str, Any], eval_df: pd.DataFrame) -> pd.DataFrame:
    w = int(bundle["window_days"])
    n_mu, n_sig = bundle["n_mu"], bundle["n_sig"]
    z90, z75 = 1.28155, 0.67449
    Xm, Xs = bundle["design_fn"](eval_df)
    grps = eval_df["climate_group"].astype(str).to_numpy()

    p10 = np.empty(len(eval_df), dtype=np.float64)
    p25 = np.empty(len(eval_df), dtype=np.float64)
    p50 = np.empty(len(eval_df), dtype=np.float64)
    p75 = np.empty(len(eval_df), dtype=np.float64)
    p90 = np.empty(len(eval_df), dtype=np.float64)

    for g in np.unique(grps):
        m = grps == g
        p = bundle["params_by_grp"].get(str(g), bundle["params_global"])
        mu = Xm[m] @ p[:n_mu]
        sig_lo = np.exp(np.clip(Xs[m] @ p[n_mu : n_mu + n_sig], -3.5, 3.5))
        sig_hi = np.exp(np.clip(Xs[m] @ p[n_mu + n_sig :], -3.5, 3.5))
        q10 = np.maximum(0.0, mu - z90 * sig_lo)
        q25 = np.maximum(q10, mu - z75 * sig_lo)
        q50 = np.maximum(q25, mu)
        q75 = np.maximum(q50, mu + z75 * sig_hi)
        q90 = np.maximum(q75, mu + z90 * sig_hi)
        p10[m], p25[m], p50[m], p75[m], p90[m] = q10, q25, q50, q75, q90

    pt = 0.25 * p25 + 0.50 * p50 + 0.25 * p75
    return pd.DataFrame(
        {
            "station_id": eval_df["station_id"].to_numpy(),
            "init_time_utc": eval_df["init_time_utc"].to_numpy(),
            "region": eval_df["region"].to_numpy(),
            "window_days": w,
            "snow_in": pt,
            "snow_p10_in": p10,
            "snow_p25_in": p25,
            "snow_p50_in": p50,
            "snow_p75_in": p75,
            "snow_p90_in": p90,
        }
    )


def _fit_gbdt_quantiles_core(
    train_df: pd.DataFrame,
    feat_cols: list[str],
    window_days: int,
) -> dict[str, Any]:
    """Direct + residual-anchored Quantile GBDT on all rows (handles zero-inflation naturally)."""
    X = train_df[feat_cols].to_numpy(dtype=np.float64)
    y = train_df["obs_total_in"].to_numpy(dtype=np.float64)
    anc = np.maximum(0.0, np.nan_to_num(train_df["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
    res = y - anc
    wet_thr = 0.1 if window_days == 1 else 0.25

    clf = HistGradientBoostingClassifier(
        max_iter=180, max_depth=4, min_samples_leaf=40, learning_rate=0.05,
        l2_regularization=8.0, random_state=42,
    )
    clf.fit(X, (y >= wet_thr).astype(int))

    # Fit quantile models directly on residual (y - nbm) so extrapolation to big storms tracks NBM cleanly
    res_models: dict[float, HistGradientBoostingRegressor] = {}
    for q in Q_LEVELS:
        m = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=200,
            max_depth=4,
            min_samples_leaf=40,
            learning_rate=0.05,
            l2_regularization=10.0,
            random_state=42,
        )
        m.fit(X, res)
        res_models[q] = m

    return {
        "window_days": int(window_days),
        "feat_cols": feat_cols,
        "clf": clf,
        "res_models": res_models,
    }


def _predict_gbdt_quantiles_core(bundle: dict[str, Any], eval_df: pd.DataFrame) -> dict[str, np.ndarray]:
    X = eval_df[bundle["feat_cols"]].to_numpy(dtype=np.float64)
    anc = np.maximum(0.0, np.nan_to_num(eval_df["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
    pw = bundle["clf"].predict_proba(X)[:, 1]

    raw = {q: np.maximum(0.0, anc + m.predict(X)) for q, m in bundle["res_models"].items()}
    # Zero-inflation consistency: if P(wet) < 1 - q, lower quantile is 0
    p10 = np.where(pw < 0.90, 0.0, raw[0.10])
    p25 = np.where(pw < 0.75, 0.0, np.maximum(p10, raw[0.25]))
    p50 = np.where(pw < 0.50, 0.0, np.maximum(p25, raw[0.50]))
    p75 = np.maximum(p50, raw[0.75])
    p90 = np.maximum(p75, raw[0.90])
    return {
        "pw": pw,
        "p10": p10,
        "p25": p25,
        "p50": p50,
        "p75": p75,
        "p90": p90,
    }


def _pack_pred_df(eval_df: pd.DataFrame, window_days: int, qd: dict[str, np.ndarray]) -> pd.DataFrame:
    p10 = np.maximum(0.0, qd["p10"])
    p25 = np.maximum(p10, qd["p25"])
    p50 = np.maximum(p25, qd["p50"])
    p75 = np.maximum(p50, qd["p75"])
    p90 = np.maximum(p75, qd["p90"])
    pt = 0.25 * p25 + 0.50 * p50 + 0.25 * p75
    return pd.DataFrame(
        {
            "station_id": eval_df["station_id"].to_numpy(),
            "init_time_utc": eval_df["init_time_utc"].to_numpy(),
            "region": eval_df["region"].to_numpy(),
            "window_days": int(window_days),
            "snow_in": pt,
            "snow_p10_in": p10,
            "snow_p25_in": p25,
            "snow_p50_in": p50,
            "snow_p75_in": p75,
            "snow_p90_in": p90,
        }
    )


def fit_predict_gbdt_and_cqr_fold(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feat_cols: list[str],
    window_days: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit gbdt_q_raw, gbdt_cqr (inner-OOF scaled CQR), and gbdt_hetero_dist for one outer fold."""
    # Step A: Inner leave-one-training-winter-out OOF predictions on train_df (zero leakage)
    tr_wys = sorted(train_df["water_year"].unique())
    inner_preds = {k: np.empty(len(train_df), dtype=np.float64) for k in ("pw", "p10", "p25", "p50", "p75", "p90")}
    tr_wy_arr = train_df["water_year"].to_numpy()
    for iwy in tr_wys:
        m_tr = tr_wy_arr != iwy
        m_va = tr_wy_arr == iwy
        ib = _fit_gbdt_quantiles_core(train_df.loc[m_tr], feat_cols, window_days)
        ip = _predict_gbdt_quantiles_core(ib, train_df.loc[m_va])
        for k in inner_preds:
            inner_preds[k][m_va] = ip[k]

    # Step B: Fit full-fold core quantile GBDT on all train_df and predict on val_df
    full_b = _fit_gbdt_quantiles_core(train_df, feat_cols, window_days)
    val_raw = _predict_gbdt_quantiles_core(full_b, val_df)
    df_raw = _pack_pred_df(val_df, window_days, val_raw)

    # Step C: Scaled Conformalized Quantile Regression (CQR) calibrated on inner OOF
    # Calibrate separately for dry/light (nbm < 0.25*sqrt(w)) vs active/storm (nbm >= 0.25*sqrt(w))
    # using multiplicative/scaled conformity scores so dry days stay sharp and storms stay honest.
    y_tr = train_df["obs_total_in"].to_numpy(dtype=np.float64)
    nbm_tr = np.maximum(0.0, train_df["nbm_total_in"].to_numpy(dtype=np.float64))
    nbm_va = np.maximum(0.0, val_df["nbm_total_in"].to_numpy(dtype=np.float64))
    act_thr = 0.25 * math.sqrt(window_days)
    floor_s = 0.35 * math.sqrt(window_days)

    def _cqr_scale(lo: np.ndarray, hi: np.ndarray, nbm: np.ndarray) -> np.ndarray:
        return np.maximum(floor_s, np.maximum(hi - lo, 0.25 * nbm))

    s80_tr = _cqr_scale(inner_preds["p10"], inner_preds["p90"], nbm_tr)
    s50_tr = _cqr_scale(inner_preds["p25"], inner_preds["p75"], nbm_tr)
    s80_va = _cqr_scale(val_raw["p10"], val_raw["p90"], nbm_va)
    s50_va = _cqr_scale(val_raw["p25"], val_raw["p75"], nbm_va)

    # Asymmetric CQR (conformalize lower and upper tails separately at alpha/2 for better sharpness)
    e_lo80 = (inner_preds["p10"] - y_tr) / s80_tr
    e_hi80 = (y_tr - inner_preds["p90"]) / s80_tr
    e_lo50 = (inner_preds["p25"] - y_tr) / s50_tr
    e_hi50 = (y_tr - inner_preds["p75"]) / s50_tr

    cqr = {k: val_raw[k].copy() for k in ("p10", "p25", "p50", "p75", "p90")}
    for is_active in (False, True):
        mtr = (nbm_tr >= act_thr) if is_active else (nbm_tr < act_thr)
        mva = (nbm_va >= act_thr) if is_active else (nbm_va < act_thr)
        if np.sum(mtr) < 30 or not np.any(mva):
            continue
        n_cal = int(np.sum(mtr))
        # Finite-sample conformal quantile levels (Romano et al. 2019)
        q_lvl_90 = min(1.0, math.ceil((1.0 - 0.10) * (n_cal + 1)) / n_cal)
        q_lvl_75 = min(1.0, math.ceil((1.0 - 0.25) * (n_cal + 1)) / n_cal)

        c_lo80 = float(np.quantile(e_lo80[mtr], q_lvl_90))
        c_hi80 = float(np.quantile(e_hi80[mtr], q_lvl_90))
        c_lo50 = float(np.quantile(e_lo50[mtr], q_lvl_75))
        c_hi50 = float(np.quantile(e_hi50[mtr], q_lvl_75))

        cqr["p10"][mva] = np.maximum(0.0, val_raw["p10"][mva] - c_lo80 * s80_va[mva])
        cqr["p90"][mva] = np.maximum(cqr["p50"][mva], val_raw["p90"][mva] + c_hi80 * s80_va[mva])
        cqr["p25"][mva] = np.maximum(cqr["p10"][mva], val_raw["p25"][mva] - c_lo50 * s50_va[mva])
        cqr["p75"][mva] = np.maximum(cqr["p50"][mva], val_raw["p75"][mva] + c_hi50 * s50_va[mva])
        # Preserve P25 <= P50 <= P75 <= P90
        cqr["p25"][mva] = np.minimum(cqr["p50"][mva], cqr["p25"][mva])
        cqr["p10"][mva] = np.minimum(cqr["p25"][mva], cqr["p10"][mva])
        cqr["p90"][mva] = np.maximum(cqr["p75"][mva], cqr["p90"][mva])

    df_cqr = _pack_pred_df(val_df, window_days, cqr)

    # Step D: Heteroscedastic 2-stage GBDT Distributional model
    # Predicts conditional asymmetric scale from inner-OOF absolute residuals |y - p50_oof|
    X_tr = train_df[feat_cols].to_numpy(dtype=np.float64)
    X_va = val_df[feat_cols].to_numpy(dtype=np.float64)
    err_tr = y_tr - inner_preds["p50"]
    abs_err = np.abs(err_tr)
    # Fit log-scale regressor on log(abs_err + floor) so scale is strictly positive and smooth
    log_floor = 0.20 * math.sqrt(window_days)
    m_scale = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=160,
        max_depth=4,
        min_samples_leaf=50,
        learning_rate=0.05,
        l2_regularization=12.0,
        random_state=42,
    )
    m_scale.fit(X_tr, np.log(abs_err + log_floor))

    # Inner-OOF scale predictions for calibrating standardized quantiles z_q (no overfit!)
    sig_tr_oof = np.empty(len(train_df), dtype=np.float64)
    for iwy in tr_wys:
        m_tr = tr_wy_arr != iwy
        m_va = tr_wy_arr == iwy
        ms_i = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=160, max_depth=4, min_samples_leaf=50,
            learning_rate=0.05, l2_regularization=12.0, random_state=42,
        )
        ms_i.fit(X_tr[m_tr], np.log(abs_err[m_tr] + log_floor))
        sig_tr_oof[m_va] = np.maximum(log_floor, np.exp(ms_i.predict(X_tr[m_va])))

    sig_va = np.maximum(log_floor, np.exp(m_scale.predict(X_va)))
    z_tr = err_tr / sig_tr_oof

    het = {
        "p10": np.empty(len(val_df), dtype=np.float64),
        "p25": np.empty(len(val_df), dtype=np.float64),
        "p50": val_raw["p50"].copy(),
        "p75": np.empty(len(val_df), dtype=np.float64),
        "p90": np.empty(len(val_df), dtype=np.float64),
    }
    rgm_tr = train_df["storm_regime"].astype(str).to_numpy()
    rgm_va = val_df["storm_regime"].astype(str).to_numpy()
    # Calibrate standardized quantiles per (active_flag, storm_regime) to capture asymmetric rain/cold skew
    for is_active in (False, True):
        m_act_tr = (nbm_tr >= act_thr) if is_active else (nbm_tr < act_thr)
        m_act_va = (nbm_va >= act_thr) if is_active else (nbm_va < act_thr)
        if not np.any(m_act_va):
            continue
        z_glob = np.quantile(z_tr[m_act_tr], Q_LEVELS) if np.sum(m_act_tr) >= 30 else np.quantile(z_tr, Q_LEVELS)
        for rm in ("cold_locked", "moderate", "warm_borderline"):
            mtr = m_act_tr & (rgm_tr == rm)
            mva = m_act_va & (rgm_va == rm)
            if not np.any(mva):
                continue
            zq = np.quantile(z_tr[mtr], Q_LEVELS) if np.sum(mtr) >= 60 else z_glob
            mu_v = val_raw["p50"][mva]
            sv = sig_va[mva]
            pw_v = val_raw["pw"][mva]
            q10 = np.where(pw_v < 0.90, 0.0, np.maximum(0.0, mu_v + zq[0] * sv))
            q25 = np.where(pw_v < 0.75, 0.0, np.maximum(q10, mu_v + zq[1] * sv))
            q50 = np.maximum(q25, mu_v)
            q75 = np.maximum(q50, mu_v + zq[3] * sv)
            q90 = np.maximum(q75, mu_v + zq[4] * sv)
            het["p10"][mva], het["p25"][mva], het["p50"][mva], het["p75"][mva], het["p90"][mva] = (
                q10, q25, q50, q75, q90
            )

    df_het = _pack_pred_df(val_df, window_days, het)
    return df_raw, df_cqr, df_het


# ---------------------------------------------------------------------------
# 4. Scoring: Width, Coverage, Winkler/Interval Score, 5-Quantile & 3-Quantile CRPS
# ---------------------------------------------------------------------------


def _winkler_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> np.ndarray:
    """Strictly proper Interval / Winkler score for (1 - alpha) central interval [lo, hi]."""
    return (hi - lo) + (2.0 / alpha) * np.maximum(0.0, lo - y) + (2.0 / alpha) * np.maximum(0.0, y - hi)


def _crps_5q(y: np.ndarray, p10: np.ndarray, p25: np.ndarray, p50: np.ndarray, p75: np.ndarray, p90: np.ndarray) -> np.ndarray:
    """19-member fair CRPS from piecewise-linear interpolation of (P10, P25, P50, P75, P90)."""
    # Interpolate quantile function at 19 evenly spaced probabilities 0.05..0.95
    probs = np.linspace(0.05, 0.95, 19)
    q_mat = np.column_stack([p10, p25, p50, p75, p90])
    # Extrapolate 0.05 and 0.95 linearly from outer intervals (clamped >= 0)
    q05 = np.maximum(0.0, p10 - (p25 - p10) * (0.05 / 0.15))
    q95 = np.maximum(p90, p90 + (p90 - p75) * (0.05 / 0.15))
    xp = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95], dtype=np.float64)
    yp = np.column_stack([q05, q_mat, q95])  # (N, 7)

    # Vectorized linear interpolation onto 19 probability levels
    members = np.empty((len(y), len(probs)), dtype=np.float64)
    for j, pr in enumerate(probs):
        idx = int(np.searchsorted(xp, pr, side="right")) - 1
        idx = max(0, min(idx, len(xp) - 2))
        t = (pr - xp[idx]) / (xp[idx + 1] - xp[idx])
        members[:, j] = yp[:, idx] * (1.0 - t) + yp[:, idx + 1] * t
    return fair_crps(members, y, member_axis=-1)


def score_slice(
    eval_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    base_df: pd.DataFrame,
    *,
    model_name: str,
    window_label: str,
    slice_name: str,
    mask: np.ndarray,
) -> dict[str, Any] | None:
    """Compute full width, coverage, Winkler, and CRPS metrics on a boolean subset mask."""
    n = int(np.sum(mask))
    if n == 0:
        return None
    y = eval_df["obs_total_in"].to_numpy(dtype=np.float64)[mask]
    p10 = pred_df["snow_p10_in"].to_numpy(dtype=np.float64)[mask]
    p25 = pred_df["snow_p25_in"].to_numpy(dtype=np.float64)[mask]
    p50 = pred_df["snow_p50_in"].to_numpy(dtype=np.float64)[mask]
    p75 = pred_df["snow_p75_in"].to_numpy(dtype=np.float64)[mask]
    p90 = pred_df["snow_p90_in"].to_numpy(dtype=np.float64)[mask]

    b10 = base_df["snow_p10_in"].to_numpy(dtype=np.float64)[mask]
    b25 = base_df["snow_p25_in"].to_numpy(dtype=np.float64)[mask]
    b50 = base_df["snow_p50_in"].to_numpy(dtype=np.float64)[mask]
    b75 = base_df["snow_p75_in"].to_numpy(dtype=np.float64)[mask]
    b90 = base_df["snow_p90_in"].to_numpy(dtype=np.float64)[mask]

    w80 = p90 - p10
    w50 = p75 - p25
    bw80 = b90 - b10
    bw50 = b75 - b25

    cov80 = (y >= p10) & (y <= p90)
    cov50 = (y >= p25) & (y <= p75)
    is80 = _winkler_score(y, p10, p90, alpha=0.20)
    is50 = _winkler_score(y, p25, p75, alpha=0.50)
    bis80 = _winkler_score(y, b10, b90, alpha=0.20)
    bis50 = _winkler_score(y, b25, b75, alpha=0.50)

    c5 = _crps_5q(y, p10, p25, p50, p75, p90)
    bc5 = _crps_5q(y, b10, b25, b50, b75, b90)
    c3 = _compute_crps_array(
        pd.DataFrame({"obs_snow_in": y, "snow_in": p50, "snow_p10_in": p10, "snow_p50_in": p50, "snow_p90_in": p90})
    )

    mw80 = float(np.mean(w80))
    mw50 = float(np.mean(w50))
    mbw80 = float(np.mean(bw80))
    mbw50 = float(np.mean(bw50))
    mc5 = float(np.mean(c5))
    mbc5 = float(np.mean(bc5))
    mis80 = float(np.mean(is80))
    mbis80 = float(np.mean(bis80))
    mis50 = float(np.mean(is50))
    mbis50 = float(np.mean(bis50))

    return {
        "model": model_name,
        "window_days": window_label,
        "slice": slice_name,
        "n_pairs": n,
        "w80_mean_in": round(mw80, 4),
        "w80_red_vs_base_pct": round((1.0 - mw80 / mbw80) * 100.0, 2) if mbw80 > 0 else 0.0,
        "cov80": round(float(np.mean(cov80)), 4),
        "winkler80_in": round(mis80, 4),
        "winkler80_skill_pct": round((1.0 - mis80 / mbis80) * 100.0, 2) if mbis80 > 0 else 0.0,
        "w50_mean_in": round(mw50, 4),
        "w50_red_vs_base_pct": round((1.0 - mw50 / mbw50) * 100.0, 2) if mbw50 > 0 else 0.0,
        "cov50": round(float(np.mean(cov50)), 4),
        "winkler50_in": round(mis50, 4),
        "winkler50_skill_pct": round((1.0 - mis50 / mbis50) * 100.0, 2) if mbis50 > 0 else 0.0,
        "crps5q_in": round(mc5, 4),
        "crps5q_skill_pct": round((1.0 - mc5 / mbc5) * 100.0, 2) if mbc5 > 0 else 0.0,
        "crps3q_in": round(float(np.mean(c3)), 4),
        "p50_mae_in": round(float(np.mean(np.abs(p50 - y))), 4),
        "p50_bias_in": round(float(np.mean(p50 - y)), 4),
    }


# ---------------------------------------------------------------------------
# 5. Main Leave-One-Winter-Out OOF Experiment
# ---------------------------------------------------------------------------


def run_experiment() -> pd.DataFrame:
    print("[exp_nbm_cond] Loading dev-only (WY2024-WY2026) NBM windows...", flush=True)
    wdfs = build_dev_nbm_windows()
    for w in WINDOWS_DAYS:
        df = wdfs[w]
        print(
            f"  W={w:2d}d | n={len(df):5d} | obs>=1\": {(df['obs_total_in']>=1).sum():5d} "
            f"| obs>=6\": {(df['obs_total_in']>=6).sum():4d} | obs>=20\": {(df['obs_total_in']>=20).sum():4d} "
            f"| nbm>=6\" cold={((df['nbm_total_in']>=6)&(df['storm_regime']=='cold_locked')).sum():4d}, "
            f"warm={((df['nbm_total_in']>=6)&(df['storm_regime']=='warm_borderline')).sum():4d}",
            flush=True,
        )

    feat_cols = [c for c in NBM_COND_FEATURES if c in wdfs[1].columns]
    print(f"[exp_nbm_cond] Using {len(feat_cols)} strictly NBM-only features.", flush=True)

    model_names = (
        "eb_rel_k60_base",
        "eb_regime_k60",
        "nbm_emos_hetero",
        "gbdt_q_raw",
        "gbdt_cqr",
        "gbdt_hetero_dist",
    )
    oof_parts: dict[str, list[pd.DataFrame]] = {m: [] for m in model_names}
    key = ["station_id", "init_time_utc"]

    for w in WINDOWS_DAYS:
        df = wdfs[w]
        wys = sorted(df["water_year"].unique())
        print(f"\n[exp_nbm_cond] Fitting leave-one-winter-out OOF for W={w}d (WYs={wys})...", flush=True)
        fold_buf: dict[str, list[pd.DataFrame]] = {m: [] for m in model_names}

        for val_wy in wys:
            tr = df[df["water_year"] != val_wy].reset_index(drop=True)
            va = df[df["water_year"] == val_wy].reset_index(drop=True)

            # 1. Baseline: live ranges.py / s3_eb_rel_k60
            t_base = fit_eb_rel_5q(tr, window_days=w, shrink_k=60.0)
            fold_buf["eb_rel_k60_base"].append(apply_eb_rel_5q(t_base, va))

            # 2. Regime-stratified EB table
            t_reg = fit_eb_regime_5q(tr, window_days=w, shrink_k=60.0)
            fold_buf["eb_regime_k60"].append(apply_eb_regime_5q(t_reg, va))

            # 3. Heteroscedastic split-normal EMOS
            b_emos = fit_nbm_emos_hetero(tr, window_days=w)
            fold_buf["nbm_emos_hetero"].append(apply_nbm_emos_hetero(b_emos, va))

            # 4-6. Quantile GBDT + CQR + Heteroscedastic 2-stage GBDT
            p_raw, p_cqr, p_het = fit_predict_gbdt_and_cqr_fold(tr, va, feat_cols, window_days=w)
            fold_buf["gbdt_q_raw"].append(p_raw)
            fold_buf["gbdt_cqr"].append(p_cqr)
            fold_buf["gbdt_hetero_dist"].append(p_het)

        for m in model_names:
            merged = df[key].merge(pd.concat(fold_buf[m], ignore_index=True), on=key, how="left")
            assert len(merged) == len(df) and merged["snow_p50_in"].notna().all(), f"Missing OOF preds for {m} W={w}"
            oof_parts[m].append(merged)

    # Enforce strict 5-quantile + 4-window monotonicity for every model and assert 0 violations
    oof_mono: dict[str, pd.DataFrame] = {}
    for m in model_names:
        full = enforce_5q_window_monotonicity(pd.concat(oof_parts[m], ignore_index=True))
        assert_5q_monotonicity(full)
        oof_mono[m] = full
    print("\n[exp_nbm_cond] Strict monotonicity verified (0 violations across all 6 models x 5 quantiles x 4 windows).", flush=True)

    # Score every model on identical dev OOF slices
    rows: list[dict[str, Any]] = []
    base_all = oof_mono["eb_rel_k60_base"]

    for w in WINDOWS_DAYS:
        df = wdfs[w]
        y = df["obs_total_in"].to_numpy(dtype=np.float64)
        nbm = df["nbm_total_in"].to_numpy(dtype=np.float64)
        rgm = df["storm_regime"].astype(str).to_numpy()
        bw = base_all[base_all["window_days"] == w].reset_index(drop=True)

        slices: list[tuple[str, np.ndarray]] = [
            ("all_days", np.ones(len(df), dtype=bool)),
            ("snow_days_obs1in", y >= 1.0),
            ("snow_days_nbm1in", nbm >= 1.0),
            ("storms_obs6in", y >= 6.0),
            ("storms_obs20in", y >= 20.0),
            ("storms_nbm6in", nbm >= 6.0),
            ("storms_nbm20in", nbm >= 20.0),
            ("cold_locked_nbm1in", (nbm >= 1.0) & (rgm == "cold_locked")),
            ("warm_borderline_nbm1in", (nbm >= 1.0) & (rgm == "warm_borderline")),
            ("cold_locked_nbm6in", (nbm >= 6.0) & (rgm == "cold_locked")),
            ("warm_borderline_nbm6in", (nbm >= 6.0) & (rgm == "warm_borderline")),
        ]

        for m in model_names:
            pw = oof_mono[m][oof_mono[m]["window_days"] == w].reset_index(drop=True)
            for sname, smask in slices:
                rec = score_slice(
                    df, pw, bw,
                    model_name=m, window_label=f"{w}d", slice_name=sname, mask=smask,
                )
                if rec is not None:
                    rows.append(rec)

    res_df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(RESULTS_CSV, index=False)
    print(f"[exp_nbm_cond] Wrote {len(res_df)} rows to {RESULTS_CSV}", flush=True)

    # Print clean summary tables
    for sname in ("snow_days_obs1in", "storms_obs6in", "storms_obs20in", "cold_locked_nbm6in", "warm_borderline_nbm6in"):
        print(f"\n=== SLICE: {sname} (dev OOF, WY2024-WY2026) ===", flush=True)
        sub = res_df[res_df["slice"] == sname][
            [
                "window_days", "model", "n_pairs",
                "w80_mean_in", "w80_red_vs_base_pct", "cov80", "winkler80_in", "winkler80_skill_pct",
                "w50_mean_in", "w50_red_vs_base_pct", "cov50", "winkler50_in", "winkler50_skill_pct",
                "crps5q_in", "crps5q_skill_pct",
            ]
        ]
        print(sub.to_string(index=False), flush=True)

    return res_df


if __name__ == "__main__":
    run_experiment()
