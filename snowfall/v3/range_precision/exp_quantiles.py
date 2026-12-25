"""Track 1: Quantile level & elevation-mix diagnosis for NBM-only ranges.

Evaluates strictly on dev (WY2024-WY2026, non-sealed stations per splits_v3.json)
using leave-one-winter-out OOF CV. Never touches WY2023 or sealed stations.

Measures:
  1. Exact OOF reproduction of live snowfall/conus/ranges.py (80% P10-P90) and
     its knot-interpolated counterparts at 70%, 60%, and 50%.
  2. Refit of the exact EB relative-error range table (s3_eb_rel_k60) on dev OOF
     at 80% (P10-P90), 70% (P15-P85), 60% (P20-P80), and 50% (P25-P75), plus a
     jointly monotonic 5-quantile dual-band (P10/P25/P50/P75/P90).
  3. Elevation-mix diagnosis for western 11d lower tails (mountain vs low-elevation
     stations) and an elevation-stratified EB relative-error table OOF test.
  4. Full metrics on identical dev OOF pairs: widths (all, snow days, 6"+, 20"+),
     median relative width, empirical coverage (all, snow days, 6"+, 20"+),
     Winkler/interval score, and CRPS (3-quantile and 5-quantile dual-band).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from snowfall.backtest.score import _compute_crps_array
from snowfall.backtest.windows import (
    count_window_monotonicity_violations,
    enforce_window_monotonicity,
)
from snowfall.conus.ranges import MEDIAN_REGIONS
from snowfall.v3.honest_range import (
    CLIMATE_GROUPS,
    _BASE_MAG_EDGES,
    _mag_bins,
    build_nbm_window_table,
)
from snowfall.v3.metrics_v3 import WINDOWS_DAYS
from snowfall.v3.nbm_version_check import build_aligned_daily_nbm
from snowfall.v3.splits_v3 import SPLITS_V3_JSON, assign_split_column
from snowfall.verify.metrics import fair_crps

OUT_DIR = Path(__file__).resolve().parent
RESULTS_CSV = OUT_DIR / "results_quantiles.csv"

# Exact knots from snowfall/conus/range_table.json (with dry 0.0 prepended in ranges.py)
RANGES_SIZE_KNOTS = np.array([0.0, 0.075, 0.45, 1.7, 4.0, 8.0], dtype=np.float64)

# Standard normal z-scores for central intervals (50%, 60%, 70%, 80%)
_Z_FOR_QHI: dict[float, float] = {
    0.75: 0.67448975,
    0.80: 0.84162123,
    0.85: 1.03643339,
    0.90: 1.28155157,
}
_Z_19 = np.array(
    [
        -1.6449, -1.2816, -1.0364, -0.8416, -0.6745, -0.5244, -0.3853, -0.2533, -0.1257,
        0.0,
        0.1257, 0.2533, 0.3853, 0.5244, 0.6745, 0.8416, 1.0364, 1.2816, 1.6449,
    ],
    dtype=np.float64,
)
_WESTERN_REGIONS: tuple[str, ...] = (
    "bc_coast",
    "pacific_northwest",
    "sierra_california",
    "wasatch",
    "northern_rockies",
    "canadian_rockies",
    "colorado_rockies",
)


def _load_dev_windows() -> tuple[dict[int, pd.DataFrame], pd.DataFrame]:
    """Load strictly dev (WY2024-WY2026, non-sealed stations) 1, 3, 7, 11d tables."""
    splits = json.loads(SPLITS_V3_JSON.read_text(encoding="utf-8"))
    sealed_stations = set(splits["sealed_station_ids"])
    sealed_wy = int(splits["sealed_winter_wy"])

    daily = build_aligned_daily_nbm()
    daily["split"] = assign_split_column(daily, splits)
    daily_dev = daily[daily["split"] == "dev"].copy()
    assert not (daily_dev["water_year"] == sealed_wy).any(), "Leakage: sealed WY in daily_dev!"
    assert not daily_dev["station_id"].isin(sealed_stations).any(), "Leakage: sealed station in daily_dev!"

    wdfs_dev: dict[int, pd.DataFrame] = {}
    for w in WINDOWS_DAYS:
        wd = build_nbm_window_table(daily, w)
        wd["split"] = assign_split_column(wd, splits)
        dev_w = wd[wd["split"] == "dev"].reset_index(drop=True)
        assert not (dev_w["water_year"] == sealed_wy).any(), f"Leakage: sealed WY in dev W={w}!"
        assert not dev_w["station_id"].isin(sealed_stations).any(), f"Leakage: sealed station in dev W={w}!"
        assert sorted(dev_w["water_year"].unique().tolist()) == [2024, 2025, 2026], f"Unexpected WYs: {dev_w['water_year'].unique()}"

        # Attach snow-level margin & temperature diagnostics from daily_dev (issue-time features only)
        sub = daily_dev[daily_dev["lead_hours"] <= 24 * int(w)].copy()
        sub["sl_margin_ft"] = sub["elevation_ft"] - sub["nbm_snow_level_ft"]
        sub["below_sl"] = np.where(sub["sl_margin_ft"].notna(), (sub["sl_margin_ft"] < 0.0).astype(float), np.nan)
        diag = sub.groupby(["station_id", "init_time_utc"], sort=False).agg(
            mean_sl_margin_ft=("sl_margin_ft", "mean"),
            frac_below_sl=("below_sl", "mean"),
            mean_t2m_c=("nbm_t2m_c", "mean"),
        ).reset_index()
        dev_w = dev_w.merge(diag, on=["station_id", "init_time_utc"], how="left")

        # Expected snow shown by live ranges.py: site_p50_in in MEDIAN_REGIONS, nbm_total_in elsewhere
        in_med = dev_w["region"].isin(MEDIAN_REGIONS).to_numpy()
        dev_w["live_expected_in"] = np.where(
            in_med,
            np.maximum(0.0, dev_w["site_p50_in"].to_numpy(dtype=np.float64)),
            np.maximum(0.0, dev_w["nbm_total_in"].to_numpy(dtype=np.float64)),
        )
        wdfs_dev[w] = dev_w

    return wdfs_dev, daily_dev


def _rel_stats_for_levels(
    err: np.ndarray,
    nbm: np.ndarray,
    y: np.ndarray,
    w: int,
    q_lo: float,
    q_hi: float,
) -> dict[str, float]:
    denom = np.maximum(0.5 * math.sqrt(max(1, w)), nbm)
    rel = err / denom
    rlo, r50, rhi = np.quantile(rel, [q_lo, 0.50, q_hi])
    return {
        "rlo": float(rlo),
        "r50": float(r50),
        "rhi": float(rhi),
        "zfrac": float(np.mean(y <= 0.0)),
        "mean_err": float(np.mean(err)),
        "n": int(len(err)),
    }


def fit_eb_rel_table(
    train_df: pd.DataFrame,
    *,
    window_days: int,
    q_lo: float,
    q_hi: float,
    shrink_k: float = 60.0,
    elev_stratified: bool = False,
) -> dict[str, Any]:
    """Fit EB relative-error lookup table for arbitrary (q_lo, q_hi) on train_df.

    Matches honest_range.py::fit_honest_range_table (mode='eb_rel_only', shrink_k=60.0)
    identically when q_lo=0.10, q_hi=0.90, elev_stratified=False.
    """
    y = train_df["obs_total_in"].to_numpy(dtype=np.float64)
    n = np.maximum(0.0, train_df["nbm_total_in"].to_numpy(dtype=np.float64))
    err = y - n
    mb = _mag_bins(n, window_days)
    reg = train_df["region"].astype(str).to_numpy()
    grp = train_df["climate_group"].astype(str).to_numpy()

    n_bins = len(_BASE_MAG_EDGES) - 1
    overall = _rel_stats_for_levels(err, n, y, window_days, q_lo, q_hi)
    global_rel: dict[int, dict[str, float]] = {}
    for b in range(n_bins):
        sel = mb == b
        global_rel[b] = _rel_stats_for_levels(err[sel], n[sel], y[sel], window_days, q_lo, q_hi) if np.sum(sel) >= 15 else dict(overall)

    group_rel: dict[str, dict[int, dict[str, float]]] = {}
    for g in sorted(np.unique(grp)):
        gr: dict[int, dict[str, float]] = {}
        for b in range(n_bins):
            sel = (grp == g) & (mb == b)
            cnt = int(np.sum(sel))
            prior = global_rel[b]
            if cnt >= 10:
                sr = _rel_stats_for_levels(err[sel], n[sel], y[sel], window_days, q_lo, q_hi)
                wg = cnt / (cnt + 30.0)
                gr[b] = {k: wg * sr[k] + (1.0 - wg) * prior[k] for k in ("rlo", "r50", "rhi", "zfrac", "mean_err")}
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
                sr = _rel_stats_for_levels(err[sel], n[sel], y[sel], window_days, q_lo, q_hi)
                wr = cnt / (cnt + float(shrink_k))
                rr[b] = {k: wr * sr[k] + (1.0 - wr) * prior[k] for k in ("rlo", "r50", "rhi", "zfrac", "mean_err")}
                rr[b]["n"] = cnt
            else:
                rr[b] = dict(prior)
                rr[b]["n"] = cnt
        reg_rel[r] = rr

    elev_medians: dict[str, float] = {}
    elev_rel: dict[tuple[str, str], dict[int, dict[str, float]]] = {}
    if elev_stratified:
        st_elev = train_df.groupby(["region", "station_id"], sort=False)["elevation_ft"].first().reset_index()
        elev_arr = train_df["elevation_ft"].to_numpy(dtype=np.float64)
        for r in sorted(np.unique(reg)):
            med = float(st_elev.loc[st_elev["region"] == r, "elevation_ft"].median())
            elev_medians[r] = med
            for tier in ("mountain_high", "low_elev"):
                tier_mask = (elev_arr >= med) if tier == "mountain_high" else (elev_arr < med)
                tr_dict: dict[int, dict[str, float]] = {}
                for b in range(n_bins):
                    sel = (reg == r) & tier_mask & (mb == b)
                    cnt = int(np.sum(sel))
                    prior = reg_rel[r][b]
                    if cnt >= 5:
                        sr = _rel_stats_for_levels(err[sel], n[sel], y[sel], window_days, q_lo, q_hi)
                        wt = cnt / (cnt + float(shrink_k))
                        tr_dict[b] = {k: wt * sr[k] + (1.0 - wt) * prior[k] for k in ("rlo", "r50", "rhi", "zfrac", "mean_err")}
                        tr_dict[b]["n"] = cnt
                    else:
                        tr_dict[b] = dict(prior)
                        tr_dict[b]["n"] = cnt
                elev_rel[(r, tier)] = tr_dict

    return {
        "window_days": int(window_days),
        "q_lo": float(q_lo),
        "q_hi": float(q_hi),
        "shrink_k": float(shrink_k),
        "elev_stratified": bool(elev_stratified),
        "global_rel": global_rel,
        "group_rel": group_rel,
        "reg_rel": reg_rel,
        "elev_medians": elev_medians,
        "elev_rel": elev_rel,
    }


def apply_eb_rel_table(
    table: dict[str, Any],
    eval_df: pd.DataFrame,
    *,
    ranges_interp: bool = False,
) -> pd.DataFrame:
    """Apply fitted EB relative-error table (step-bin or ranges.py knot-interpolated)."""
    w = int(table["window_days"])
    q_lo = float(table["q_lo"])
    elev_strat = bool(table["elev_stratified"])

    n = np.maximum(0.0, eval_df["nbm_total_in"].to_numpy(dtype=np.float64))
    regs = eval_df["region"].astype(str).to_numpy()
    grps = eval_df["climate_group"].astype(str).to_numpy()
    elevs = eval_df["elevation_ft"].to_numpy(dtype=np.float64)
    live_exp = eval_df["live_expected_in"].to_numpy(dtype=np.float64)
    denom = np.maximum(0.5 * math.sqrt(max(1, w)), n)

    lo = np.empty(len(eval_df), dtype=np.float64)
    md = np.empty(len(eval_df), dtype=np.float64)
    hi = np.empty(len(eval_df), dtype=np.float64)
    pt = np.empty(len(eval_df), dtype=np.float64)

    if ranges_interp:
        # Exact snowfall/conus/ranges.py knot interpolation per region
        # Build per-region curve of shape (6, 2): knot 0 is [0.0, 0.0], knots 1..5 are bins 0..4
        size = n / math.sqrt(float(w))
        k = np.clip(np.searchsorted(RANGES_SIZE_KNOTS, size, side="right") - 1, 0, len(RANGES_SIZE_KNOTS) - 2)
        g = np.clip((size - RANGES_SIZE_KNOTS[k]) / (RANGES_SIZE_KNOTS[k + 1] - RANGES_SIZE_KNOTS[k]), 0.0, 1.0)

        reg_curves: dict[str, np.ndarray] = {}
        for r, bins in table["reg_rel"].items():
            arr = np.zeros((6, 2), dtype=np.float64)
            for b in range(5):
                sr = bins[b]
                arr[b + 1, 0] = -1.0 if sr["zfrac"] >= q_lo else sr["rlo"]
                arr[b + 1, 1] = sr["rhi"]
            reg_curves[r] = arr

        for i in range(len(eval_df)):
            curve = reg_curves[regs[i]]
            rel_lo = curve[k[i], 0] * (1.0 - g[i]) + curve[k[i] + 1, 0] * g[i]
            rel_hi = curve[k[i], 1] * (1.0 - g[i]) + curve[k[i] + 1, 1] * g[i]
            exp_i = live_exp[i]
            lo[i] = float(np.clip(n[i] + rel_lo * denom[i], 0.0, exp_i))
            hi[i] = float(max(n[i] + rel_hi * denom[i], exp_i))
            md[i] = exp_i
            pt[i] = exp_i
    else:
        mb = _mag_bins(n, w)
        for i in range(len(eval_df)):
            b = int(mb[i])
            r = regs[i]
            gname = grps[i]
            if elev_strat and r in table["elev_medians"]:
                tier = "mountain_high" if elevs[i] >= table["elev_medians"][r] else "low_elev"
                sr = table["elev_rel"][(r, tier)][b]
            else:
                sr = table["reg_rel"].get(r, table["group_rel"].get(gname, table["global_rel"]))[b]

            v_lo = 0.0 if sr["zfrac"] >= q_lo else max(0.0, n[i] + sr["rlo"] * denom[i])
            v_md = max(v_lo, n[i] + sr["r50"] * denom[i])
            v_hi = max(v_md, n[i] + sr["rhi"] * denom[i])
            lo[i], md[i], hi[i] = v_lo, v_md, v_hi
            pt[i] = max(0.0, n[i] + sr["mean_err"])

    return pd.DataFrame(
        {
            "station_id": eval_df["station_id"].to_numpy(),
            "init_time_utc": eval_df["init_time_utc"].to_numpy(),
            "region": regs,
            "window_days": w,
            "snow_in": pt,
            "snow_lo_in": lo,
            "snow_p50_in": md,
            "snow_hi_in": hi,
        }
    )


def _predict_oof_variant(
    wdfs_dev: dict[int, pd.DataFrame],
    *,
    q_lo: float,
    q_hi: float,
    shrink_k: float = 60.0,
    ranges_interp: bool = False,
    elev_stratified: bool = False,
) -> pd.DataFrame:
    """Leave-one-winter-out OOF CV across WY2024-WY2026 with strict window monotonicity."""
    parts = []
    for w in WINDOWS_DAYS:
        df = wdfs_dev[w]
        wys = sorted(df["water_year"].unique())
        preds_w = []
        for val_wy in wys:
            tr = df[df["water_year"] != val_wy]
            va = df[df["water_year"] == val_wy]
            tbl = fit_eb_rel_table(
                tr,
                window_days=w,
                q_lo=q_lo,
                q_hi=q_hi,
                shrink_k=shrink_k,
                elev_stratified=elev_stratified,
            )
            preds_w.append(apply_eb_rel_table(tbl, va, ranges_interp=ranges_interp))
        key = ["station_id", "init_time_utc"]
        merged = df[key].merge(pd.concat(preds_w, ignore_index=True), on=key, how="left")
        parts.append(merged)

    triplets = [("snow_lo_in", "snow_p50_in", "snow_hi_in", "snow_in")]
    full = enforce_window_monotonicity(pd.concat(parts, ignore_index=True), triplets=triplets)
    viols = count_window_monotonicity_violations(full, triplets=triplets)
    assert viols == 0, f"Monotonicity violation count={viols}!"
    return full


def _enforce_5q_monotonicity(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Enforce 0 <= P10 <= P25 <= P50 <= P75 <= P90 AND 1d <= 3d <= 7d <= 11d."""
    cols = ["snow_p10_in", "snow_p25_in", "snow_p50_in", "snow_p75_in", "snow_p90_in"]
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

    arrs = [out[c].to_numpy(dtype=np.float64, copy=True) for c in cols]
    for s, e in zip(starts, ends):
        prev = np.zeros(e - s, dtype=np.float64)
        for j in range(len(arrs)):
            v = np.maximum.accumulate(np.maximum(prev, np.nan_to_num(arrs[j][s:e], nan=0.0)))
            arrs[j][s:e] = v
            prev = v
    for j, c in enumerate(cols):
        out[c] = arrs[j]

    # Verify zero violations
    tol = 1e-9
    viols = 0
    for s, e in zip(starts, ends):
        mat = np.stack([arrs[j][s:e] for j in range(len(arrs))], axis=1)  # (W, 5)
        viols += int(np.sum(mat[:, 0] < -tol))
        viols += int(np.sum(np.diff(mat, axis=1) < -tol))
        if e - s > 1:
            viols += int(np.sum(np.diff(mat, axis=0) < -tol))

    out = out.sort_values("_orig_pos", kind="mergesort").drop(columns=["_orig_pos"]).reset_index(drop=True)
    return out, viols


def _crps_from_3q(lo: np.ndarray, p50: np.ndarray, hi: np.ndarray, y: np.ndarray, q_hi: float) -> np.ndarray:
    """Split-normal 19-member fair_crps matching metrics_v3.py for any central quantile pair."""
    z_q = _Z_FOR_QHI[round(float(q_hi), 2)]
    sig_lo = np.maximum(0.0, (p50 - lo) / z_q)
    sig_hi = np.maximum(0.0, (hi - p50) / z_q)
    z = _Z_19[None, :]
    members = np.where(z < 0.0, p50[:, None] + sig_lo[:, None] * z, p50[:, None] + sig_hi[:, None] * z)
    members = np.maximum(0.0, members)
    return fair_crps(members, y, member_axis=-1)


def _crps_from_5q(
    p10: np.ndarray,
    p25: np.ndarray,
    p50: np.ndarray,
    p75: np.ndarray,
    p90: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """19-member fair_crps via piecewise-linear interpolation in z-space through (P10, P25, P50, P75, P90)."""
    z_knots = np.array([-1.28155157, -0.67448975, 0.0, 0.67448975, 1.28155157], dtype=np.float64)
    q_mat = np.stack([p10, p25, p50, p75, p90], axis=1)  # (N, 5)
    n_rows = len(y)
    members = np.empty((n_rows, len(_Z_19)), dtype=np.float64)
    for j, z in enumerate(_Z_19):
        if z <= z_knots[0]:
            # Extrapolate left tail using P10..P25 slope
            slope = (q_mat[:, 1] - q_mat[:, 0]) / (z_knots[1] - z_knots[0])
            members[:, j] = q_mat[:, 0] + slope * (z - z_knots[0])
        elif z >= z_knots[-1]:
            # Extrapolate right tail using P75..P90 slope
            slope = (q_mat[:, 4] - q_mat[:, 3]) / (z_knots[4] - z_knots[3])
            members[:, j] = q_mat[:, 4] + slope * (z - z_knots[4])
        else:
            idx = int(np.searchsorted(z_knots, z, side="right")) - 1
            idx = min(max(idx, 0), 3)
            frac = (z - z_knots[idx]) / (z_knots[idx + 1] - z_knots[idx])
            members[:, j] = q_mat[:, idx] * (1.0 - frac) + q_mat[:, idx + 1] * frac
    members = np.maximum(0.0, members)
    return fair_crps(members, y, member_axis=-1)


def _winkler_score(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Proper interval / Winkler score for a (1 - alpha) prediction interval [lo, hi]."""
    return (hi - lo) + (2.0 / alpha) * np.maximum(0.0, lo - y) + (2.0 / alpha) * np.maximum(0.0, y - hi)


def _score_slice(
    eval_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    *,
    section: str,
    variant: str,
    nominal_cov: float,
    region: str,
    elev_tier: str,
    window_days: int,
    mono_violations: int,
    crps_5q_arr: np.ndarray | None = None,
) -> dict[str, Any]:
    y = eval_df["obs_total_in"].to_numpy(dtype=np.float64)
    nbm = eval_df["nbm_total_in"].to_numpy(dtype=np.float64)
    lo = pred_df["snow_lo_in"].to_numpy(dtype=np.float64)
    p50 = pred_df["snow_p50_in"].to_numpy(dtype=np.float64)
    hi = pred_df["snow_hi_in"].to_numpy(dtype=np.float64)

    width = hi - lo
    alpha = round(1.0 - float(nominal_cov), 4)
    q_hi = round(1.0 - alpha / 2.0, 4)

    sd_mask = y >= 1.0
    b6_mask = y >= 6.0
    b20_mask = y >= 20.0
    f20_mask = nbm >= 20.0
    exp_mask = p50 >= 1.0

    in_band = (y >= lo) & (y <= hi)
    wink = _winkler_score(lo, hi, y, alpha)
    crps3 = _crps_from_3q(lo, p50, hi, y, q_hi)

    # Sanity-verify that 80% 3-quantile CRPS matches metrics_v3.py::_compute_crps_array
    if abs(nominal_cov - 0.80) < 1e-6 and section == "overall" and region == "ALL":
        ref_crps = _compute_crps_array(
            pd.DataFrame({"obs_snow_in": y, "snow_p10_in": lo, "snow_p50_in": p50, "snow_p90_in": hi})
        )
        assert float(np.max(np.abs(crps3 - ref_crps))) < 1e-4, "CRPS mismatch vs metrics_v3!"

    def _m(arr: np.ndarray, mask: np.ndarray) -> float | None:
        return round(float(np.mean(arr[mask])), 4) if np.any(mask) else None

    return {
        "section": section,
        "variant": variant,
        "nominal_cov": round(float(nominal_cov), 2),
        "region": region,
        "elev_tier": elev_tier,
        "window_days": int(window_days),
        "n_pairs": int(len(y)),
        "n_snow_days": int(np.sum(sd_mask)),
        "n_6in_plus": int(np.sum(b6_mask)),
        "n_20in_plus": int(np.sum(b20_mask)),
        "n_fcst_20in_plus": int(np.sum(f20_mask)),
        "mono_violations": int(mono_violations),
        "mean_width_all_in": round(float(np.mean(width)), 4),
        "mean_width_snow_day_in": _m(width, sd_mask),
        "mean_width_obs_6in_in": _m(width, b6_mask),
        "mean_width_obs_20in_in": _m(width, b20_mask),
        "mean_width_fcst_20in_in": _m(width, f20_mask),
        "median_rel_width_expected": round(float(np.median(width[exp_mask] / p50[exp_mask])), 4) if np.any(exp_mask) else None,
        "cov_all": round(float(np.mean(in_band)), 4),
        "cov_snow_day": _m(in_band.astype(np.float64), sd_mask),
        "cov_obs_6in": _m(in_band.astype(np.float64), b6_mask),
        "cov_obs_20in": _m(in_band.astype(np.float64), b20_mask),
        "winkler_all_in": round(float(np.mean(wink)), 4),
        "winkler_snow_day_in": _m(wink, sd_mask),
        "winkler_obs_6in_in": _m(wink, b6_mask),
        "crps_in": round(float(np.mean(crps3)), 4),
        "crps_5q_in": round(float(np.mean(crps_5q_arr)), 4) if crps_5q_arr is not None else None,
        "p50_mae_in": round(float(np.mean(np.abs(p50 - y))), 4),
        "p50_bias_snow_day_in": _m(p50 - y, sd_mask),
    }


def _elevation_diagnosis_rows(wdfs_dev: dict[int, pd.DataFrame]) -> list[dict[str, Any]]:
    """Diagnose western (and all-region) 11d & 7d lower tails by elevation tier."""
    rows: list[dict[str, Any]] = []
    for w, big_thresh in ((11, 10.0), (7, 6.0)):
        df = wdfs_dev[w].copy()
        denom = np.maximum(0.5 * math.sqrt(float(w)), df["nbm_total_in"].to_numpy(dtype=np.float64))
        df["rel_err"] = (df["obs_total_in"].to_numpy(dtype=np.float64) - df["nbm_total_in"].to_numpy(dtype=np.float64)) / denom

        # Station median elevation per region (dev stations only)
        st_med = df.groupby(["region", "station_id"], sort=False)["elevation_ft"].first().groupby("region").median()
        df["elev_tier"] = np.where(df["elevation_ft"] >= df["region"].map(st_med), "mountain_high", "low_elev")

        for reg in [*_WESTERN_REGIONS, "WEST_ALL", "ALL"]:
            if reg == "WEST_ALL":
                rsub = df[df["region"].isin(_WESTERN_REGIONS)]
            elif reg == "ALL":
                rsub = df
            else:
                rsub = df[df["region"] == reg]
            big = rsub[rsub["nbm_total_in"] >= big_thresh]
            for tier in ("all", "mountain_high", "low_elev"):
                tsub = big if tier == "all" else big[big["elev_tier"] == tier]
                if len(tsub) == 0:
                    continue
                q10, q25, q50, q75, q90 = np.quantile(tsub["rel_err"], [0.10, 0.25, 0.50, 0.75, 0.90])
                bust_lt30 = float(np.mean(tsub["obs_total_in"] < 0.30 * tsub["nbm_total_in"]))
                rows.append(
                    {
                        "section": "elev_diag",
                        "variant": f"raw_nbm_big_{int(big_thresh)}in",
                        "nominal_cov": 0.80,
                        "region": reg,
                        "elev_tier": tier,
                        "window_days": int(w),
                        "n_pairs": int(len(tsub)),
                        "n_snow_days": int(np.sum(tsub["obs_total_in"] >= 1.0)),
                        "n_6in_plus": int(np.sum(tsub["obs_total_in"] >= 6.0)),
                        "n_20in_plus": int(np.sum(tsub["obs_total_in"] >= 20.0)),
                        "n_fcst_20in_plus": int(np.sum(tsub["nbm_total_in"] >= 20.0)),
                        "mono_violations": 0,
                        "mean_elev_ft": round(float(tsub["elevation_ft"].mean()), 1),
                        "mean_dz_nbm_ft": round(float(tsub["dz_nbm_ft"].mean()), 1),
                        "mean_sl_margin_ft": round(float(tsub["mean_sl_margin_ft"].mean()), 1) if tsub["mean_sl_margin_ft"].notna().any() else None,
                        "rq10_big": round(float(q10), 4),
                        "rq25_big": round(float(q25), 4),
                        "rq50_big": round(float(q50), 4),
                        "rq75_big": round(float(q75), 4),
                        "rq90_big": round(float(q90), 4),
                        "bust_rate_lt30pct": round(bust_lt30, 4),
                    }
                )
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wdfs_dev, _ = _load_dev_windows()
    for w in WINDOWS_DAYS:
        print(
            f"[track1] dev W={w:2d}d: n={len(wdfs_dev[w]):5d} | "
            f"sd={(wdfs_dev[w]['obs_total_in'] >= 1.0).sum():5d} | "
            f"6in+={(wdfs_dev[w]['obs_total_in'] >= 6.0).sum():4d} | "
            f"20in+={(wdfs_dev[w]['obs_total_in'] >= 20.0).sum():4d}",
            flush=True,
        )

    # Precompute elevation tier on dev per region for tier-sliced scoring
    elev_tiers_by_w: dict[int, np.ndarray] = {}
    for w in WINDOWS_DAYS:
        df = wdfs_dev[w]
        st_med = df.groupby(["region", "station_id"], sort=False)["elevation_ft"].first().groupby("region").median()
        elev_tiers_by_w[w] = np.where(df["elevation_ft"] >= df["region"].map(st_med), "mountain_high", "low_elev")

    variant_specs = [
        # 1. Live ranges.py OOF reproduction (80%) + knot-interpolated counterparts (70, 60, 50%)
        ("live_ranges_oof_80", 0.80, 0.10, 0.90, True, False),
        ("ranges_interp_oof_70", 0.70, 0.15, 0.85, True, False),
        ("ranges_interp_oof_60", 0.60, 0.20, 0.80, True, False),
        ("ranges_interp_oof_50", 0.50, 0.25, 0.75, True, False),
        # 2. Exact EB relative-error range table (s3_eb_rel_k60) on dev OOF for 80, 70, 60, 50%
        ("eb_rel_k60_80", 0.80, 0.10, 0.90, False, False),
        ("eb_rel_k60_70", 0.70, 0.15, 0.85, False, False),
        ("eb_rel_k60_60", 0.60, 0.20, 0.80, False, False),
        ("eb_rel_k60_50", 0.50, 0.25, 0.75, False, False),
        # 3. Elevation-stratified EB relative-error table (mountain_high vs low_elev) at 80% & 50%
        ("eb_rel_k60_elev_80", 0.80, 0.10, 0.90, False, True),
        ("eb_rel_k60_elev_50", 0.50, 0.25, 0.75, False, True),
    ]

    oof_preds: dict[str, pd.DataFrame] = {}
    all_rows: list[dict[str, Any]] = []

    for name, nom_cov, q_lo, q_hi, is_interp, is_elev in variant_specs:
        oof = _predict_oof_variant(
            wdfs_dev,
            q_lo=q_lo,
            q_hi=q_hi,
            shrink_k=60.0,
            ranges_interp=is_interp,
            elev_stratified=is_elev,
        )
        oof_preds[name] = oof

        for w in WINDOWS_DAYS:
            df_w = wdfs_dev[w]
            pr_w = oof[oof["window_days"] == w].reset_index(drop=True)
            assert len(df_w) == len(pr_w), f"Row count mismatch for {name} W={w}"
            assert (df_w["station_id"].to_numpy() == pr_w["station_id"].to_numpy()).all()
            assert (df_w["init_time_utc"].to_numpy() == pr_w["init_time_utc"].to_numpy()).all()

            all_rows.append(
                _score_slice(
                    df_w,
                    pr_w,
                    section="overall",
                    variant=name,
                    nominal_cov=nom_cov,
                    region="ALL",
                    elev_tier="all",
                    window_days=w,
                    mono_violations=0,
                )
            )

            # Tier-sliced evaluation for key 80% / 50% EB & elev-stratified variants (all regions & west)
            if name in ("live_ranges_oof_80", "eb_rel_k60_80", "eb_rel_k60_elev_80", "eb_rel_k60_50", "eb_rel_k60_elev_50"):
                west_mask = df_w["region"].isin(_WESTERN_REGIONS).to_numpy()
                tiers = elev_tiers_by_w[w]
                for reg_label, rmask in (("WEST_ALL", west_mask), ("ALL", np.ones(len(df_w), dtype=bool))):
                    for tier in ("mountain_high", "low_elev"):
                        m = rmask & (tiers == tier)
                        all_rows.append(
                            _score_slice(
                                df_w.loc[m].reset_index(drop=True),
                                pr_w.loc[m].reset_index(drop=True),
                                section="elev_eval",
                                variant=name,
                                nominal_cov=nom_cov,
                                region=reg_label,
                                elev_tier=tier,
                                window_days=w,
                                mono_violations=0,
                            )
                        )

            # Per-region breakdown for primary variants
            if name in ("live_ranges_oof_80", "eb_rel_k60_80", "eb_rel_k60_50", "eb_rel_k60_elev_80"):
                for rg in sorted(df_w["region"].unique()):
                    m = (df_w["region"] == rg).to_numpy()
                    all_rows.append(
                        _score_slice(
                            df_w.loc[m].reset_index(drop=True),
                            pr_w.loc[m].reset_index(drop=True),
                            section="region",
                            variant=name,
                            nominal_cov=nom_cov,
                            region=rg,
                            elev_tier="all",
                            window_days=w,
                            mono_violations=0,
                        )
                    )

    # 4. Jointly monotonic Dual-Band (P10, P25, P50, P75, P90) from eb_rel_k60_80 + eb_rel_k60_50
    p80 = oof_preds["eb_rel_k60_80"]
    p50 = oof_preds["eb_rel_k60_50"]
    dual = p80[["station_id", "init_time_utc", "region", "window_days", "snow_in"]].copy()
    dual["snow_p10_in"] = p80["snow_lo_in"].to_numpy()
    dual["snow_p25_in"] = p50["snow_lo_in"].to_numpy()
    dual["snow_p50_in"] = p80["snow_p50_in"].to_numpy()
    dual["snow_p75_in"] = p50["snow_hi_in"].to_numpy()
    dual["snow_p90_in"] = p80["snow_hi_in"].to_numpy()
    dual, dual_viols = _enforce_5q_monotonicity(dual)
    assert dual_viols == 0, f"Dual-band 5q monotonicity violations={dual_viols}"

    for w in WINDOWS_DAYS:
        df_w = wdfs_dev[w]
        dw = dual[dual["window_days"] == w].reset_index(drop=True)
        y = df_w["obs_total_in"].to_numpy(dtype=np.float64)
        crps_5q = _crps_from_5q(
            dw["snow_p10_in"].to_numpy(),
            dw["snow_p25_in"].to_numpy(),
            dw["snow_p50_in"].to_numpy(),
            dw["snow_p75_in"].to_numpy(),
            dw["snow_p90_in"].to_numpy(),
            y,
        )
        # Outer 80% band with 5-quantile CRPS
        outer_df = dw.rename(columns={"snow_p10_in": "snow_lo_in", "snow_p90_in": "snow_hi_in"})
        all_rows.append(
            _score_slice(
                df_w,
                outer_df,
                section="overall",
                variant="dual_band_eb_k60_outer80",
                nominal_cov=0.80,
                region="ALL",
                elev_tier="all",
                window_days=w,
                mono_violations=dual_viols,
                crps_5q_arr=crps_5q,
            )
        )
        # Inner 50% band with 5-quantile CRPS
        inner_df = dw.rename(columns={"snow_p25_in": "snow_lo_in", "snow_p75_in": "snow_hi_in"})
        all_rows.append(
            _score_slice(
                df_w,
                inner_df,
                section="overall",
                variant="dual_band_eb_k60_inner50",
                nominal_cov=0.50,
                region="ALL",
                elev_tier="all",
                window_days=w,
                mono_violations=dual_viols,
                crps_5q_arr=crps_5q,
            )
        )

    # 5. Elevation diagnosis rows (raw western 11d & 7d relative error tails)
    all_rows.extend(_elevation_diagnosis_rows(wdfs_dev))

    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(RESULTS_CSV, index=False)
    print(f"\n[track1] Saved {len(res_df)} rows to {RESULTS_CSV}", flush=True)

    # Print clean summary tables
    ov = res_df[res_df["section"] == "overall"].copy()
    print("\n=== OVERALL DEV OOF SUMMARY (15 REGIONS, IDENTICAL PAIRS) ===", flush=True)
    for w in WINDOWS_DAYS:
        sub = ov[ov["window_days"] == w]
        print(f"\n--- Window = {w}d (n={sub['n_pairs'].iloc[0]}, sd={sub['n_snow_days'].iloc[0]}, 6\"+={sub['n_6in_plus'].iloc[0]}, 20\"+={sub['n_20in_plus'].iloc[0]}) ---")
        cols = [
            "variant", "nominal_cov", "mean_width_snow_day_in", "mean_width_obs_6in_in",
            "mean_width_obs_20in_in", "median_rel_width_expected",
            "cov_all", "cov_snow_day", "cov_obs_6in", "winkler_snow_day_in", "crps_in", "crps_5q_in",
        ]
        print(sub[cols].to_string(index=False), flush=True)

    # Print elevation-stratified comparison on western 11d mountain_high vs low_elev
    ev = res_df[(res_df["section"] == "elev_eval") & (res_df["region"] == "WEST_ALL") & (res_df["window_days"] == 11)]
    print("\n=== WESTERN 11d ELEVATION-TIER COMPARISON (mountain_high vs low_elev) ===", flush=True)
    ecols = [
        "variant", "elev_tier", "n_pairs", "mean_width_snow_day_in", "mean_width_obs_20in_in",
        "cov_snow_day", "cov_obs_6in", "winkler_snow_day_in", "crps_in",
    ]
    print(ev[ecols].to_string(index=False), flush=True)

    # Illustrative 39" 11-day western mountain forecast example
    print("\n=== ILLUSTRATIVE 39\" 11-DAY FORECAST BAND (dev OOF rows with NBM in [35\", 43\"]) ===", flush=True)
    df11 = wdfs_dev[11]
    ex_mask = (df11["nbm_total_in"] >= 35.0) & (df11["nbm_total_in"] <= 43.0)
    print(f"Matched dev 11d rows with NBM in [35\", 43\"]: n={int(ex_mask.sum())}, mean NBM={df11.loc[ex_mask, 'nbm_total_in'].mean():.1f}\", mean obs={df11.loc[ex_mask, 'obs_total_in'].mean():.1f}\"")
    for vname in ("live_ranges_oof_80", "ranges_interp_oof_70", "ranges_interp_oof_60", "ranges_interp_oof_50", "eb_rel_k60_80", "eb_rel_k60_50"):
        pr = oof_preds[vname]
        pr11 = pr[pr["window_days"] == 11].reset_index(drop=True)
        s = pr11.loc[ex_mask]
        print(
            f"  {vname:22s}: mean [lo, p50, hi] = [{s['snow_lo_in'].mean():5.1f}\", {s['snow_p50_in'].mean():5.1f}\", {s['snow_hi_in'].mean():5.1f}\"] "
            f"| mean width = {(s['snow_hi_in'] - s['snow_lo_in']).mean():5.1f}\""
        )


if __name__ == "__main__":
    main()
