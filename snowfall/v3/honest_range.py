"""Stage 3: NBM with an honest uncertainty range across all 15 regions.

Uses ONLY NBM (ready ~13:10 UTC, exact same time as the live site).
Compares strictly on dev OOF (leave-one-water-year-out CV):
  1. global_err       : one pooled table across all 15 regions (v2-style baseline)
  2. group_err        : climate-group pooled tables (6 snow climates)
  3. eb_k{25,60,120}  : Empirical-Bayes shrinkage blending region -> climate group
  4. eb_scale_k60     : Empirical-Bayes blended with NBM magnitude-scaled width
  5. eb_p50_unbiased  : EB additive quantiles with raw NBM P50 kept unchanged vs shifted

Then opens the sealed test set ONCE for the single dev-selected Stage 3 winner and
assigns each of the 15 regions a plain verdict against site_current:
  better | no clear difference | worse | not enough data
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd

from snowfall.backtest.site_current import build_site_current_windows
from snowfall.backtest.windows import (
    count_window_monotonicity_violations,
    enforce_window_monotonicity,
)
from snowfall.v3.metrics_v3 import (
    WINDOWS_DAYS,
    assert_monotonic_windows,
    region_verdict,
    score_region_window,
)
from snowfall.v3.nbm_version_check import build_aligned_daily_nbm
from snowfall.v3.paths import REPORTS_DIR, V3_DATA_DIR, ensure_dirs
from snowfall.v3.splits_v3 import SPLITS_V3_JSON, assign_split_column

# Physically grounded North American snow climate groups
CLIMATE_GROUPS: dict[str, str] = {
    "bc_coast": "maritime",
    "pacific_northwest": "maritime",
    "sierra_california": "sierra",
    "wasatch": "intermountain",
    "northern_rockies": "intermountain",
    "canadian_rockies": "intermountain",
    "colorado_rockies": "continental",
    "green_mountains": "northeast_mtn",
    "northern_new_england": "northeast_mtn",
    "ny_catskills_adirondacks": "northeast_mtn",
    "quebec": "northeast_mtn",
    "southern_new_england": "eastern_low",
    "mid_atlantic_appalachians": "eastern_low",
    "midwest_great_lakes": "eastern_low",
    "ontario": "eastern_low",
}

_BASE_MAG_EDGES: tuple[float, ...] = (0.0, 0.15, 1.0, 3.0, 6.0, float("inf"))
_MIN_REG_OWN_N = 100  # below this across all bins, flag region as heavily borrowed


def _mag_bins(values: np.ndarray, window_days: int) -> np.ndarray:
    scale = math.sqrt(max(1, int(window_days)))
    edges = np.array([e * scale if math.isfinite(e) else float("inf") for e in _BASE_MAG_EDGES])
    v = np.maximum(0.0, np.nan_to_num(values, nan=0.0))
    return np.clip(np.digitize(v, edges[1:-1], right=False), 0, len(edges) - 2)


def build_nbm_window_table(daily_df: pd.DataFrame, window_days: int) -> pd.DataFrame:
    """Aggregate complete W-day cumulative totals from aligned daily NBM + truth."""
    max_lead = 24 * int(window_days)
    sub = daily_df[daily_df["lead_hours"] <= max_lead].copy()
    if sub.empty:
        return pd.DataFrame()
    agg = sub.groupby(["station_id", "init_time_utc"], sort=False).agg(
        _n=("lead_hours", "count"),
        region=("region", "first"),
        water_year=("water_year", "first"),
        valid_end_utc=("valid_end_utc", "max"),
        nbm_total_in=("nbm_snow_in", "sum"),
        obs_total_in=("obs_snow_in", "sum"),
        nbm_qpf_total_in=("nbm_qpf_in", "sum"),
        elevation_ft=("elevation_ft", "first"),
        dz_nbm_ft=("dz_nbm_ft", "first"),
        nbm_version=("nbm_version", "first"),
        offset_vs_12z_h=("offset_vs_12z_h", "first"),
    ).reset_index()
    agg = agg[agg["_n"] == int(window_days)].drop(columns=["_n"]).copy()
    agg["window_days"] = int(window_days)
    agg["climate_group"] = agg["region"].map(CLIMATE_GROUPS)

    # Attach exact site_current baseline on identical (station_id, init_time_utc) pairs
    sc = build_site_current_windows(daily_df, window_days).rename(
        columns={
            "snow_in": "site_snow_in",
            "snow_p10_in": "site_p10_in",
            "snow_p50_in": "site_p50_in",
            "snow_p90_in": "site_p90_in",
        }
    )
    agg = agg.merge(sc, on=["station_id", "init_time_utc"], how="left")
    if agg["site_p50_in"].isna().any():
        raise RuntimeError(f"site_current missing values for W={window_days}: {int(agg['site_p50_in'].isna().sum())}")
    return agg.reset_index(drop=True)


def _bin_stats(err: np.ndarray, y: np.ndarray) -> dict[str, float]:
    q10, q50, q90 = np.quantile(err, [0.10, 0.50, 0.90])
    # Also compute conditional error quantiles for scaling experiments
    return {
        "q10": float(q10),
        "q50": float(q50),
        "q90": float(q90),
        "zfrac": float(np.mean(y <= 0.0)),
        "mean_err": float(np.mean(err)),
        "n": int(len(err)),
    }


def _rel_bin_stats(err: np.ndarray, nbm: np.ndarray, y: np.ndarray, w: int) -> dict[str, float]:
    denom = np.maximum(0.5 * math.sqrt(max(1, w)), nbm)
    rel = err / denom
    q10, q50, q90 = np.quantile(rel, [0.10, 0.50, 0.90])
    return {
        "rq10": float(q10),
        "rq50": float(q50),
        "rq90": float(q90),
        "zfrac": float(np.mean(y <= 0.0)),
        "n": int(len(err)),
    }


def fit_honest_range_table(
    train_df: pd.DataFrame,
    *,
    window_days: int,
    mode: str = "eb",
    shrink_k: float = 60.0,
) -> dict[str, Any]:
    """Fit NBM-only error range lookup table for one window length."""
    y = train_df["obs_total_in"].to_numpy(dtype=np.float64)
    n = np.maximum(0.0, train_df["nbm_total_in"].to_numpy(dtype=np.float64))
    err = y - n
    mb = _mag_bins(n, window_days)
    reg = train_df["region"].astype(str).to_numpy()
    grp = train_df["climate_group"].astype(str).to_numpy()

    n_bins = len(_BASE_MAG_EDGES) - 1
    global_stats: dict[int, dict[str, float]] = {}
    global_rel: dict[int, dict[str, float]] = {}
    overall = _bin_stats(err, y)
    overall_rel = _rel_bin_stats(err, n, y, window_days)
    for b in range(n_bins):
        sel = mb == b
        if np.sum(sel) >= 15:
            global_stats[b] = _bin_stats(err[sel], y[sel])
            global_rel[b] = _rel_bin_stats(err[sel], n[sel], y[sel], window_days)
        else:
            global_stats[b] = dict(overall)
            global_rel[b] = dict(overall_rel)

    # Climate-group tables (shrunk gently toward global if sparse)
    group_stats: dict[str, dict[int, dict[str, float]]] = {}
    group_rel: dict[str, dict[int, dict[str, float]]] = {}
    for g in sorted(np.unique(grp)):
        gm: dict[int, dict[str, float]] = {}
        gr: dict[int, dict[str, float]] = {}
        for b in range(n_bins):
            sel = (grp == g) & (mb == b)
            cnt = int(np.sum(sel))
            prior = global_stats[b]
            prior_r = global_rel[b]
            if cnt >= 10:
                st = _bin_stats(err[sel], y[sel])
                sr = _rel_bin_stats(err[sel], n[sel], y[sel], window_days)
                wg = cnt / (cnt + 30.0)
                gm[b] = {k: wg * st[k] + (1.0 - wg) * prior[k] for k in ("q10", "q50", "q90", "zfrac", "mean_err")}
                gm[b]["n"] = cnt
                gr[b] = {k: wg * sr[k] + (1.0 - wg) * prior_r[k] for k in ("rq10", "rq50", "rq90", "zfrac")}
                gr[b]["n"] = cnt
            else:
                gm[b] = dict(prior)
                gm[b]["n"] = cnt
                gr[b] = dict(prior_r)
                gr[b]["n"] = cnt
        group_stats[g] = gm
        group_rel[g] = gr

    # Per-region tables shrunk toward climate group with Empirical-Bayes weight n/(n+k)
    reg_stats: dict[str, dict[int, dict[str, float]]] = {}
    reg_rel: dict[str, dict[int, dict[str, float]]] = {}
    reg_counts: dict[str, int] = {}
    for r in sorted(np.unique(reg)):
        gname = CLIMATE_GROUPS[r]
        rm: dict[int, dict[str, float]] = {}
        rr: dict[int, dict[str, float]] = {}
        tot_r = int(np.sum(reg == r))
        reg_counts[r] = tot_r
        for b in range(n_bins):
            sel = (reg == r) & (mb == b)
            cnt = int(np.sum(sel))
            prior = group_stats.get(gname, global_stats)[b]
            prior_r = group_rel.get(gname, global_rel)[b]
            if cnt >= 5:
                st = _bin_stats(err[sel], y[sel])
                sr = _rel_bin_stats(err[sel], n[sel], y[sel], window_days)
                wr = cnt / (cnt + float(shrink_k))
                rm[b] = {k: wr * st[k] + (1.0 - wr) * prior[k] for k in ("q10", "q50", "q90", "zfrac", "mean_err")}
                rm[b]["n"] = cnt
                rm[b]["w_region"] = round(wr, 3)
                rr[b] = {k: wr * sr[k] + (1.0 - wr) * prior_r[k] for k in ("rq10", "rq50", "rq90", "zfrac")}
                rr[b]["n"] = cnt
            else:
                rm[b] = dict(prior)
                rm[b]["n"] = cnt
                rm[b]["w_region"] = 0.0
                rr[b] = dict(prior_r)
                rr[b]["n"] = cnt
        reg_stats[r] = rm
        reg_rel[r] = rr

    return {
        "window_days": int(window_days),
        "mode": mode,
        "shrink_k": float(shrink_k),
        "global_stats": global_stats,
        "global_rel": global_rel,
        "group_stats": group_stats,
        "group_rel": group_rel,
        "reg_stats": reg_stats,
        "reg_rel": reg_rel,
        "reg_counts": reg_counts,
        "borrowed_regions": [r for r, c in reg_counts.items() if c < _MIN_REG_OWN_N],
    }


def apply_honest_range_table(table: dict[str, Any], eval_df: pd.DataFrame) -> pd.DataFrame:
    """Apply fitted honest-range table to eval_df (never uses obs)."""
    w = int(table["window_days"])
    mode = str(table["mode"])
    n = np.maximum(0.0, eval_df["nbm_total_in"].to_numpy(dtype=np.float64))
    mb = _mag_bins(n, w)
    regs = eval_df["region"].astype(str).to_numpy()
    grps = eval_df["climate_group"].astype(str).to_numpy() if "climate_group" in eval_df else np.array([CLIMATE_GROUPS.get(r, "eastern_low") for r in regs])
    denom = np.maximum(0.5 * math.sqrt(max(1, w)), n)

    pt = np.empty(len(eval_df), dtype=np.float64)
    p10 = np.empty(len(eval_df), dtype=np.float64)
    p50 = np.empty(len(eval_df), dtype=np.float64)
    p90 = np.empty(len(eval_df), dtype=np.float64)

    for i in range(len(eval_df)):
        b = int(mb[i])
        r = regs[i]
        g = grps[i]
        if mode == "global":
            st = table["global_stats"][b]
            sr = table["global_rel"][b]
        elif mode == "group":
            st = table["group_stats"].get(g, table["global_stats"])[b]
            sr = table["group_rel"].get(g, table["global_rel"])[b]
        else:
            st = table["reg_stats"].get(r, table["group_stats"].get(g, table["global_stats"]))[b]
            sr = table["reg_rel"].get(r, table["group_rel"].get(g, table["global_rel"]))[b]

        if mode == "eb_scale":
            # 50/50 blend of additive EB quantiles and magnitude-scaled EB quantiles
            lo_a = 0.0 if st["zfrac"] >= 0.10 else max(0.0, n[i] + st["q10"])
            md_a = max(0.0, n[i] + st["q50"])
            hi_a = max(md_a, n[i] + st["q90"])
            lo_r = 0.0 if sr["zfrac"] >= 0.10 else max(0.0, n[i] + sr["rq10"] * denom[i])
            md_r = max(0.0, n[i] + sr["rq50"] * denom[i])
            hi_r = max(md_r, n[i] + sr["rq90"] * denom[i])
            lo = 0.5 * (lo_a + lo_r)
            md = max(lo, 0.5 * (md_a + md_r))
            hi = max(md, 0.5 * (hi_a + hi_r))
            mean_v = max(0.0, n[i] + st["mean_err"])
        elif mode == "eb_rel_only":
            lo = 0.0 if sr["zfrac"] >= 0.10 else max(0.0, n[i] + sr["rq10"] * denom[i])
            md = max(lo, n[i] + sr["rq50"] * denom[i])
            hi = max(md, n[i] + sr["rq90"] * denom[i])
            mean_v = max(0.0, n[i] + st["mean_err"])
        elif mode == "eb_p50_raw":
            lo = 0.0 if st["zfrac"] >= 0.10 else max(0.0, n[i] + st["q10"])
            md = max(lo, n[i])
            hi = max(md, n[i] + st["q90"])
            mean_v = n[i]
        else:
            lo = 0.0 if st["zfrac"] >= 0.10 else max(0.0, n[i] + st["q10"])
            md = max(lo, n[i] + st["q50"])
            hi = max(md, n[i] + st["q90"])
            mean_v = max(0.0, n[i] + st["mean_err"])

        p10[i], p50[i], p90[i], pt[i] = lo, md, hi, mean_v

    return pd.DataFrame(
        {
            "station_id": eval_df["station_id"].to_numpy(),
            "init_time_utc": eval_df["init_time_utc"].to_numpy(),
            "region": regs,
            "window_days": w,
            "snow_in": pt,
            "snow_p10_in": p10,
            "snow_p50_in": p50,
            "snow_p90_in": p90,
        }
    )


def _predict_dev_oof_all_windows(
    wdfs_dev: dict[int, pd.DataFrame],
    *,
    mode: str,
    shrink_k: float,
) -> pd.DataFrame:
    parts = []
    for w in WINDOWS_DAYS:
        df = wdfs_dev[w]
        wys = sorted(df["water_year"].unique())
        preds_w = []
        for val_wy in wys:
            tr = df[df["water_year"] != val_wy]
            va = df[df["water_year"] == val_wy]
            tbl = fit_honest_range_table(tr, window_days=w, mode=mode, shrink_k=shrink_k)
            preds_w.append(apply_honest_range_table(tbl, va))
        key = ["station_id", "init_time_utc"]
        merged = df[key].merge(pd.concat(preds_w, ignore_index=True), on=key, how="left")
        parts.append(merged)
    full = enforce_window_monotonicity(pd.concat(parts, ignore_index=True))
    assert_monotonic_windows(full)
    return full


def run_stage3() -> tuple[str, pd.DataFrame]:
    ensure_dirs()
    splits = json.loads(SPLITS_V3_JSON.read_text(encoding="utf-8"))
    daily = build_aligned_daily_nbm()
    daily["split"] = assign_split_column(daily, splits)

    wdfs_dev: dict[int, pd.DataFrame] = {}
    wdfs_test: dict[int, pd.DataFrame] = {}
    for w in WINDOWS_DAYS:
        wd = build_nbm_window_table(daily, w)
        # Strict window split: if ANY day in window is excluded, drop; if ANY is sealed_test, assign sealed_test?
        # Here init_time_utc picks a fixed station & water_year; check station_id + water_year directly!
        wd["split"] = assign_split_column(wd, splits)
        wdfs_dev[w] = wd[wd["split"] == "dev"].reset_index(drop=True)
        wdfs_test[w] = wd[wd["split"] == "sealed_test"].reset_index(drop=True)
        print(f"[stage3] W={w:2d}d | dev={len(wdfs_dev[w]):5d} rows | sealed_test={len(wdfs_test[w]):5d} rows", flush=True)

    # First build global baseline OOF for reference
    candidates = [
        ("global_err", "global", 0.0),
        ("group_err", "group", 0.0),
        ("eb_k25", "eb", 25.0),
        ("eb_k60", "eb", 60.0),
        ("eb_k120", "eb", 120.0),
        ("eb_p50_raw_k60", "eb_p50_raw", 60.0),
        ("eb_scale_k60", "eb_scale", 60.0),
        ("eb_rel_k60", "eb_rel_only", 60.0),
    ]

    print("\n=== STAGE 3 DEV OOF CANDIDATE COMPARISON (equal-weight across 15 regions & 4 windows) ===", flush=True)
    oof_cache: dict[str, pd.DataFrame] = {}
    summary_rows = []
    for name, mode, sk in candidates:
        oof = _predict_dev_oof_all_windows(wdfs_dev, mode=mode, shrink_k=sk)
        oof_cache[name] = oof
        skills_site, skills_nbm, cov_all, cov_sd, bias_6 = [], [], [], [], []
        for w in WINDOWS_DAYS:
            df = wdfs_dev[w]
            pw = oof[oof["window_days"] == w].reset_index(drop=True)
            sc = df[["site_snow_in", "site_p10_in", "site_p50_in", "site_p90_in"]].rename(
                columns={"site_snow_in": "snow_in", "site_p10_in": "snow_p10_in", "site_p50_in": "snow_p50_in", "site_p90_in": "snow_p90_in"}
            )
            nb = pd.DataFrame({"snow_in": df["nbm_total_in"], "snow_p10_in": np.nan, "snow_p50_in": np.nan, "snow_p90_in": np.nan})
            for rg in sorted(df["region"].unique()):
                mr = (df["region"] == rg).to_numpy()
                rec = score_region_window(
                    df.loc[mr].reset_index(drop=True),
                    pw.loc[mr].reset_index(drop=True),
                    {"site_current": sc.loc[mr].reset_index(drop=True), "nbm": nb.loc[mr].reset_index(drop=True)},
                    region=rg, window_days=w, model_name=name, split_label="dev_oof", n_boot=200,
                )
                if rec["skill_vs_site_current"] is not None:
                    skills_site.append(rec["skill_vs_site_current"])
                if rec["skill_vs_nbm"] is not None:
                    skills_nbm.append(rec["skill_vs_nbm"])
                if rec["cov80_all"] is not None:
                    cov_all.append(rec["cov80_all"])
                if rec["cov80_snow_day"] is not None:
                    cov_sd.append(rec["cov80_snow_day"])
                if rec["p50_bias_6in_plus"] is not None:
                    bias_6.append(rec["p50_bias_6in_plus"])
        # Mean across 15*4 slices
        row = {
            "candidate": name,
            "mean_skill_vs_site": round(float(np.mean(skills_site)) * 100, 2),
            "min_reg_w_vs_site": round(float(np.min(skills_site)) * 100, 2),
            "mean_skill_vs_nbm": round(float(np.mean(skills_nbm)) * 100, 2),
            "cov80_all": round(float(np.mean(cov_all)) * 100, 1),
            "cov80_snow_day": round(float(np.mean(cov_sd)) * 100, 1),
            "mean_p50_b6+": round(float(np.mean(bias_6)), 2),
        }
        summary_rows.append(row)
        print(
            f"  {name:16s} | vs_site={row['mean_skill_vs_site']:+6.2f}% (min={row['min_reg_w_vs_site']:+6.2f}%) "
            f"| vs_nbm={row['mean_skill_vs_nbm']:+6.2f}% | cov80_all={row['cov80_all']:4.1f}% "
            f"cov80_sd={row['cov80_snow_day']:4.1f}% | p50_b6+={row['mean_p50_b6+']:+5.2f}\"",
            flush=True,
        )

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(REPORTS_DIR / "stage3_dev_ablation.csv", index=False)

    # Pick single Stage 3 winner strictly on dev OOF mean skill vs site_current
    # (tie-break: prefer simpler model / better snow-day coverage near 80%)
    best_idx = int(sum_df["mean_skill_vs_site"].idxmax())
    best_name, best_mode, best_k = candidates[best_idx]
    print(f"\n--> STAGE 3 WINNER (strictly from dev_oof): {best_name} (mode={best_mode}, shrink_k={best_k})", flush=True)

    # Fit single chosen Stage 3 model on full dev and open SEALED TEST ONCE!
    print("\n=== ONE-SHOT STAGE 3 SEALED TEST OPENING (15 regions x 4 windows, 1000 storm-block bootstraps) ===", flush=True)
    tables_final: dict[int, dict[str, Any]] = {}
    test_parts = []
    global_test_parts = []
    for w in WINDOWS_DAYS:
        t_best = fit_honest_range_table(wdfs_dev[w], window_days=w, mode=best_mode, shrink_k=best_k)
        tables_final[w] = t_best
        test_parts.append(apply_honest_range_table(t_best, wdfs_test[w]))
        t_glob = fit_honest_range_table(wdfs_dev[w], window_days=w, mode="global", shrink_k=0.0)
        global_test_parts.append(apply_honest_range_table(t_glob, wdfs_test[w]))

    pred_test_all = enforce_window_monotonicity(pd.concat(test_parts, ignore_index=True))
    glob_test_all = enforce_window_monotonicity(pd.concat(global_test_parts, ignore_index=True))
    assert_monotonic_windows(pred_test_all)

    # Score every (region, window_days) on sealed_test with 1,000 storm-block bootstraps!
    score_rows = []
    for w in WINDOWS_DAYS:
        df = wdfs_test[w]
        pw = pred_test_all[pred_test_all["window_days"] == w].reset_index(drop=True)
        gw = glob_test_all[glob_test_all["window_days"] == w].reset_index(drop=True)
        sc = df[["site_snow_in", "site_p10_in", "site_p50_in", "site_p90_in"]].rename(
            columns={"site_snow_in": "snow_in", "site_p10_in": "snow_p10_in", "site_p50_in": "snow_p50_in", "site_p90_in": "snow_p90_in"}
        )
        nb = pd.DataFrame({"snow_in": df["nbm_total_in"], "snow_p10_in": np.nan, "snow_p50_in": np.nan, "snow_p90_in": np.nan})
        for rg in sorted(df["region"].unique()):
            mr = (df["region"] == rg).to_numpy()
            rec = score_region_window(
                df.loc[mr].reset_index(drop=True),
                pw.loc[mr].reset_index(drop=True),
                {
                    "site_current": sc.loc[mr].reset_index(drop=True),
                    "nbm": nb.loc[mr].reset_index(drop=True),
                    "global_err": gw.loc[mr].reset_index(drop=True),
                },
                region=rg, window_days=w, model_name=best_name, split_label="sealed_test", n_boot=1000,
            )
            rec["climate_group"] = CLIMATE_GROUPS[rg]
            rec["is_borrowed"] = bool(rg in tables_final[w]["borrowed_regions"])
            score_rows.append(rec)

    # Also store site_current's own metrics on sealed_test for side-by-side reporting
    for w in WINDOWS_DAYS:
        df = wdfs_test[w]
        sc = df[["site_snow_in", "site_p10_in", "site_p50_in", "site_p90_in"]].rename(
            columns={"site_snow_in": "snow_in", "site_p10_in": "snow_p10_in", "site_p50_in": "snow_p50_in", "site_p90_in": "snow_p90_in"}
        )
        nb = pd.DataFrame({"snow_in": df["nbm_total_in"], "snow_p10_in": np.nan, "snow_p50_in": np.nan, "snow_p90_in": np.nan})
        for rg in sorted(df["region"].unique()):
            mr = (df["region"] == rg).to_numpy()
            rec = score_region_window(
                df.loc[mr].reset_index(drop=True),
                sc.loc[mr].reset_index(drop=True),
                {"nbm": nb.loc[mr].reset_index(drop=True)},
                region=rg, window_days=w, model_name="site_current", split_label="sealed_test", n_boot=500,
            )
            rec["climate_group"] = CLIMATE_GROUPS[rg]
            rec["is_borrowed"] = False
            score_rows.append(rec)

    out_df = pd.DataFrame(score_rows)
    out_df.to_csv(REPORTS_DIR / "stage3_range_scores.csv", index=False)

    # Assign 15 verdicts vs site_current
    cand_df = out_df[out_df["model"] == best_name]
    verdict_rows = []
    print("\n=== STAGE 3 VERDICTS (15 REGIONS, ONE-SHOT SEALED TEST vs site_current) ===", flush=True)
    for rg in sorted(CLIMATE_GROUPS):
        rsub = cand_df[cand_df["region"] == rg].sort_values("window_days")
        borrowed = bool(rsub["is_borrowed"].any()) if not rsub.empty else True
        v = region_verdict(rsub, ref_name="site_current", is_borrowed=borrowed)
        sk_str = " / ".join(f"{x*100:+.1f}%" for x in rsub["skill_vs_site_current"].fillna(0.0))
        ci_str = " / ".join(f"[{lo*100:+.1f},{hi*100:+.1f}]" for lo, hi in zip(rsub["ci_lo_vs_site_current"].fillna(0.0), rsub["ci_hi_vs_site_current"].fillna(0.0)))
        cov_sd = " / ".join(f"{x*100:.0f}%" if pd.notna(x) else "n/a" for x in rsub["cov80_snow_day"])
        print(f"  {rg:26s} | {v:19s} | n={int(rsub['n_pairs'].min()):3d} | {sk_str:30s} | cov_sd={cov_sd}", flush=True)
        verdict_rows.append(
            {
                "region": rg,
                "climate_group": CLIMATE_GROUPS[rg],
                "stage3_model": best_name,
                "verdict_vs_site_current": v,
                "is_borrowed": borrowed,
                "min_n_pairs": int(rsub["n_pairs"].min()) if not rsub.empty else 0,
                "min_n_blocks": int(rsub["n_blocks"].min()) if not rsub.empty else 0,
                "skills_1_3_7_11": sk_str,
                "ci95_1_3_7_11": ci_str,
                "cov80_sd_1_3_7_11": cov_sd,
            }
        )
    v_df = pd.DataFrame(verdict_rows)
    v_df.to_csv(REPORTS_DIR / "stage3_verdicts.csv", index=False)

    # Save fitted Stage 3 tables for Stage 4 reference & Stage 5 fallback
    import joblib
    joblib.dump({"model_name": best_name, "mode": best_mode, "shrink_k": best_k, "tables": tables_final}, V3_DATA_DIR / "stage3_honest_range.joblib")
    return best_name, out_df


if __name__ == "__main__":
    run_stage3()
