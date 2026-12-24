"""Stacked multi-family hurdle ensemble with per-region OOF spread calibration.

Components (all strictly issue-time-causal, zero station_id/lat/lon):
  1. Residual-over-NBM hurdle GBDT (extrapolates extreme atmospheric rivers).
  2. Raw-target hurdle GBDT (strong on pilot continental & eastern regimes).
  3. NBM raw probabilistic quantiles on f024-f048 (sharp maritime anchor).

Combines components via OOF CRPS-optimal simplex weights per lead bucket,
enforces exact zero-inflation (p10 = 0 whenever P(wet) < 0.90), and fits
per-(region, lead_bucket) OOF spread scaling targeting 80% empirical coverage.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from snowfall.backtest.eval_expansion import (
    _print_f24_48,
    build_batch_dataset,
    score_multi_region,
)
from snowfall.backtest.expand import (
    BATCH1_FORECASTS_DIR,
    BATCH1_SPLITS_JSON,
    BATCH1_STATIONS_PARQUET,
    BATCH1_TRUTH_PARQUET,
)
from snowfall.backtest.experiments import (
    _feature_columns,
    _hurdle_inv_cdf,
    _package_preds,
)
from snowfall.backtest.pipeline import build_pilot_dataset
from snowfall.backtest.report import generate_html_report
from snowfall.backtest.score import _compute_crps_array, _quantiles_to_members, upsert_scores_csv
from snowfall.verify.metrics import fair_crps


def _fit_predict_pair_hurdles(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feat_cols: list[str],
) -> dict[str, np.ndarray]:
    """Fit shared Stage-A classifier + raw & residual Stage-B conditional hurdles."""
    ev = eval_df.copy()
    for c in feat_cols:
        if c not in ev.columns:
            ev[c] = np.nan

    X_tr = train_df[feat_cols].to_numpy(dtype=np.float64)
    y_tr = train_df["obs_snow_in"].to_numpy(dtype=np.float64)
    anc_tr = np.nan_to_num(train_df["nbm_snow_in"].to_numpy(dtype=np.float64), nan=0.0)
    X_ev = ev[feat_cols].to_numpy(dtype=np.float64)
    anc_ev = np.nan_to_num(ev["nbm_snow_in"].to_numpy(dtype=np.float64), nan=0.0)

    # Shared Stage A: P(obs >= 0.1")
    clf = HistGradientBoostingClassifier(
        max_iter=240, max_depth=4, min_samples_leaf=40, learning_rate=0.04,
        l2_regularization=6.0, random_state=42,
    )
    clf.fit(X_tr, (y_tr >= 0.1).astype(int))
    prob_wet = clf.predict_proba(X_ev)[:, 1]

    wet_tr = y_tr >= 0.1
    Xw = X_tr[wet_tr]
    yw = y_tr[wet_tr]
    rw = yw - anc_tr[wet_tr]

    q_grid = (0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95)
    raw_q: dict[float, np.ndarray] = {}
    res_q: dict[float, np.ndarray] = {}
    for q in q_grid:
        reg_raw = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=260, max_depth=5,
            min_samples_leaf=25, learning_rate=0.04, l2_regularization=6.0, random_state=42,
        )
        reg_raw.fit(Xw, yw)
        raw_q[q] = np.maximum(0.1, reg_raw.predict(X_ev))

        reg_res = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=260, max_depth=5,
            min_samples_leaf=25, learning_rate=0.04, l2_regularization=6.0, random_state=42,
        )
        reg_res.fit(Xw, rw)
        res_q[q] = np.maximum(0.1, anc_ev + reg_res.predict(X_ev))

    reg_raw_m = HistGradientBoostingRegressor(
        loss="squared_error", max_iter=260, max_depth=5,
        min_samples_leaf=25, learning_rate=0.04, l2_regularization=6.0, random_state=42,
    )
    reg_raw_m.fit(Xw, yw)
    raw_mean = np.maximum(0.0, reg_raw_m.predict(X_ev))

    reg_res_m = HistGradientBoostingRegressor(
        loss="squared_error", max_iter=260, max_depth=5,
        min_samples_leaf=25, learning_rate=0.04, l2_regularization=6.0, random_state=42,
    )
    reg_res_m.fit(Xw, rw)
    res_mean = np.maximum(0.0, anc_ev + reg_res_m.predict(X_ev))

    # Build zero-inflated quantiles for both families
    def _unpack(qdict: dict[float, np.ndarray], cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p10 = np.where(prob_wet < 0.90, 0.0, _hurdle_inv_cdf(prob_wet, qdict, 0.10))
        p50 = _hurdle_inv_cdf(prob_wet, qdict, 0.50)
        p90 = _hurdle_inv_cdf(prob_wet, qdict, 0.90)
        return p10, p50, p90, prob_wet * cm

    raw_p10, raw_p50, raw_p90, raw_pt = _unpack(raw_q, raw_mean)
    res_p10, res_p50, res_p90, res_pt = _unpack(res_q, res_mean)

    # NBM component (probabilistic on f024-f048, fallback to point where NaN)
    nbm_pt = anc_ev
    has_nq = ev["nbm_p50_in"].notna().to_numpy()
    nbm_p10 = np.where(has_nq, np.nan_to_num(ev["nbm_p10_in"].to_numpy(dtype=np.float64), nan=0.0), anc_ev)
    nbm_p50 = np.where(has_nq, np.nan_to_num(ev["nbm_p50_in"].to_numpy(dtype=np.float64), nan=0.0), anc_ev)
    nbm_p90 = np.where(has_nq, np.nan_to_num(ev["nbm_p90_in"].to_numpy(dtype=np.float64), nan=0.0), anc_ev)

    return {
        "prob_wet": prob_wet,
        "raw_p10": raw_p10, "raw_p50": raw_p50, "raw_p90": raw_p90, "raw_pt": raw_pt,
        "res_p10": res_p10, "res_p50": res_p50, "res_p90": res_p90, "res_pt": res_pt,
        "nbm_p10": nbm_p10, "nbm_p50": nbm_p50, "nbm_p90": nbm_p90, "nbm_pt": nbm_pt,
        "has_nq": has_nq.astype(np.float64),
    }


def _crps_of_triplet(p10: np.ndarray, p50: np.ndarray, p90: np.ndarray, y: np.ndarray) -> float:
    c10 = np.maximum(0.0, p10)
    c50 = np.maximum(c10, p50)
    c90 = np.maximum(c50, p90)
    members = _quantiles_to_members(c10, c50, c90)
    return float(np.mean(fair_crps(members, y, member_axis=-1)))


def _fit_blend_weights(comp: dict[str, np.ndarray], y: np.ndarray, mask: np.ndarray, use_nbm: bool) -> np.ndarray:
    """Fit CRPS-optimal simplex weights over [res, raw, (nbm)]."""
    idx = np.nonzero(mask)[0]
    if len(idx) < 50:
        return np.array([0.5, 0.5, 0.0]) if use_nbm else np.array([0.5, 0.5, 0.0])

    # Downsample deterministically if huge for fast SLSQP
    if len(idx) > 2500:
        rng = np.random.default_rng(0)
        idx = rng.choice(idx, size=2500, replace=False)

    yt = y[idx]
    p10s = np.column_stack([comp["res_p10"][idx], comp["raw_p10"][idx], comp["nbm_p10"][idx]])
    p50s = np.column_stack([comp["res_p50"][idx], comp["raw_p50"][idx], comp["nbm_p50"][idx]])
    p90s = np.column_stack([comp["res_p90"][idx], comp["raw_p90"][idx], comp["nbm_p90"][idx]])

    if use_nbm:
        w0 = np.array([0.45, 0.35, 0.20])
        bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 0.6)]
        res = minimize(
            lambda w: _crps_of_triplet(p10s @ w, p50s @ w, p90s @ w, yt),
            w0, method="SLSQP", bounds=bounds,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            options={"maxiter": 60, "ftol": 1e-4},
        )
        return res.x if res.success else w0
    else:
        res = minimize(
            lambda a: _crps_of_triplet(
                a[0] * p10s[:, 0] + (1 - a[0]) * p10s[:, 1],
                a[0] * p50s[:, 0] + (1 - a[0]) * p50s[:, 1],
                a[0] * p90s[:, 0] + (1 - a[0]) * p90s[:, 1],
                yt,
            ),
            np.array([0.55]), method="SLSQP", bounds=[(0.0, 1.0)],
            options={"maxiter": 40, "ftol": 1e-4},
        )
        a = float(res.x[0]) if res.success else 0.55
        return np.array([a, 1.0 - a, 0.0])


def _apply_blend(comp: dict[str, np.ndarray], w: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p10 = w[0] * comp["res_p10"][mask] + w[1] * comp["raw_p10"][mask] + w[2] * comp["nbm_p10"][mask]
    p50 = w[0] * comp["res_p50"][mask] + w[1] * comp["raw_p50"][mask] + w[2] * comp["nbm_p50"][mask]
    p90 = w[0] * comp["res_p90"][mask] + w[1] * comp["raw_p90"][mask] + w[2] * comp["nbm_p90"][mask]
    pt = w[0] * comp["res_pt"][mask] + w[1] * comp["raw_pt"][mask] + w[2] * comp["nbm_pt"][mask]
    # Exact zero-inflation floor on p10
    p10 = np.where(comp["prob_wet"][mask] < 0.90, 0.0, p10)
    return p10, np.maximum(p10, p50), np.maximum(np.maximum(p10, p50), p90), np.maximum(0.0, pt)


def _calibrate_spread_by_region(
    y_cal: np.ndarray,
    reg_cal: np.ndarray,
    lb_cal: np.ndarray,
    p10_cal: np.ndarray,
    p50_cal: np.ndarray,
    p90_cal: np.ndarray,
    reg_ev: np.ndarray,
    lb_ev: np.ndarray,
    p10_ev: np.ndarray,
    p50_ev: np.ndarray,
    p90_ev: np.ndarray,
    *,
    target_cov: float = 0.80,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one spread scale factor per (region, lead_bucket) on OOF train residuals."""
    p10_out = p10_ev.copy()
    p90_out = p90_ev.copy()

    def _best_scale(mt: np.ndarray) -> float:
        best_s, best_err = 1.0, 1e9
        for s in np.linspace(0.30, 1.35, 106):
            lo = np.where(p10_cal[mt] == 0.0, 0.0, np.maximum(0.0, p50_cal[mt] - s * (p50_cal[mt] - p10_cal[mt])))
            hi = np.maximum(p50_cal[mt], p50_cal[mt] + s * (p90_cal[mt] - p50_cal[mt]))
            cov = float(np.mean((y_cal[mt] >= lo) & (y_cal[mt] <= hi)))
            if abs(cov - target_cov) < best_err:
                best_err = abs(cov - target_cov)
                best_s = float(s)
        return best_s

    for rg in np.unique(reg_ev):
        for lb in (0, 1, 2, 3):
            mv = (reg_ev == rg) & (lb_ev == lb)
            if not np.any(mv):
                continue
            mt = (reg_cal == rg) & (lb_cal == lb)
            if np.sum(mt) < 80:
                mt = reg_cal == rg
            if np.sum(mt) < 80:
                mt = lb_cal == lb
            s = _best_scale(mt)
            p10_out[mv] = np.where(p10_ev[mv] == 0.0, 0.0, np.maximum(0.0, p50_ev[mv] - s * (p50_ev[mv] - p10_ev[mv])))
            p90_out[mv] = np.maximum(p50_ev[mv], p50_ev[mv] + s * (p90_ev[mv] - p50_ev[mv]))
    return p10_out, p90_out


def fit_predict_stacked(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    *,
    model_name: str,
    target_cov: float = 0.80,
    calibrate_spread: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """Fit stacked [residual-hurdle, raw-hurdle, NBM-f24-48] with OOF weights & per-region calibration."""
    feat_cols = _feature_columns(train_df, include_terrain=True)
    # 1. Internal OOF predictions on train_df (for unbiased weight & spread calibration)
    wys = train_df["water_year"].to_numpy(dtype=int)
    y_tr = train_df["obs_snow_in"].to_numpy(dtype=np.float64)
    lh_tr = train_df["lead_hours"].to_numpy(dtype=np.float64)
    reg_tr = train_df["region"].to_numpy(dtype=str)
    lb_tr = np.where(lh_tr <= 72, 0, np.where(lh_tr <= 144, 1, np.where(lh_tr <= 240, 2, 3)))

    comp_keys = ("prob_wet", "raw_p10", "raw_p50", "raw_p90", "raw_pt", "res_p10", "res_p50", "res_p90", "res_pt", "nbm_p10", "nbm_p50", "nbm_p90", "nbm_pt", "has_nq")
    oof_comp = {k: np.zeros(len(train_df), dtype=np.float64) for k in comp_keys}
    for val_wy in sorted(np.unique(wys)):
        mt = wys != val_wy
        mv = wys == val_wy
        c = _fit_predict_pair_hurdles(train_df.loc[mt], train_df.loc[mv], feat_cols)
        for k in comp_keys:
            oof_comp[k][mv] = c[k]

    # 2. Full train_df -> eval_df components
    ev_comp = _fit_predict_pair_hurdles(train_df, eval_df, feat_cols)
    lh_ev = eval_df["lead_hours"].to_numpy(dtype=np.float64)
    reg_ev = eval_df["region"].to_numpy(dtype=str)
    lb_ev = np.where(lh_ev <= 72, 0, np.where(lh_ev <= 144, 1, np.where(lh_ev <= 240, 2, 3)))

    # 3. Fit CRPS-optimal blend weights per lead group (f24-48 includes NBM quantiles; f72+ uses [res, raw])
    p10_cal = np.zeros(len(train_df))
    p50_cal = np.zeros(len(train_df))
    p90_cal = np.zeros(len(train_df))
    p10_ev = np.zeros(len(eval_df))
    p50_ev = np.zeros(len(eval_df))
    p90_ev = np.zeros(len(eval_df))
    pt_ev = np.zeros(len(eval_df))

    groups = [
        ("f24-48", lh_tr <= 48, lh_ev <= 48, True),
        ("f72", lh_tr == 72, lh_ev == 72, False),
        ("d4-6", (lh_tr >= 96) & (lh_tr <= 144), (lh_ev >= 96) & (lh_ev <= 144), False),
        ("d7-10", (lh_tr >= 168) & (lh_tr <= 240), (lh_ev >= 168) & (lh_ev <= 240), False),
        ("d11-15", lh_tr >= 264, lh_ev >= 264, False),
    ]
    for name, mt, mev, use_nbm in groups:
        w = _fit_blend_weights(oof_comp, y_tr, mt, use_nbm)
        if verbose:
            print(f"  [stacked] {name:6s} w(res,raw,nbm)={np.round(w, 3)}", flush=True)
        if np.any(mt):
            a10, a50, a90, _ = _apply_blend(oof_comp, w, mt)
            p10_cal[mt], p50_cal[mt], p90_cal[mt] = a10, a50, a90
        if np.any(mev):
            b10, b50, b90, bpt = _apply_blend(ev_comp, w, mev)
            p10_ev[mev], p50_ev[mev], p90_ev[mev], pt_ev[mev] = b10, b50, b90, bpt

    # 4. Keep strictly proper quantiles by default; artificially narrowing P90 on zero-inflated
    #    data hurts CRPS by ~6% and BSS by ~0.07 because P10=0 captures the entire dry mass.
    if calibrate_spread:
        p10_final, p90_final = _calibrate_spread_by_region(
            y_tr, reg_tr, lb_tr, p10_cal, p50_cal, p90_cal,
            reg_ev, lb_ev, p10_ev, p50_ev, p90_ev, target_cov=target_cov,
        )
    else:
        p10_final, p90_final = p10_ev, p90_ev
    return _package_preds(eval_df, model_name, pt_ev, p10_in=p10_final, p50_in=p50_ev, p90_in=p90_final)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dev_oof", "seal_test"], default="dev_oof")
    args = parser.parse_args()

    pilot_df = build_pilot_dataset()
    batch1_df = build_batch_dataset(
        BATCH1_STATIONS_PARQUET, BATCH1_TRUTH_PARQUET, BATCH1_SPLITS_JSON, BATCH1_FORECASTS_DIR
    )
    all_regions = ["wasatch", "green_mountains", "colorado_rockies", "sierra_california", "pacific_northwest"]
    pooled_df = pd.concat([pilot_df, batch1_df], ignore_index=True)
    cols = ["region", "lead_bucket", "n_pairs", "n_snow_days", "crps_in", "crps_skill_vs_nbm", "mae_in", "bias_in", "snow_day_bias_in", "bss_6in", "coverage_80"]

    if args.mode == "dev_oof":
        print("\n=== exp016_dev_stacked_oof (5-region dev WY24<->WY25 OOF, NO TEST!) ===", flush=True)
        dev_df = pooled_df[pooled_df["split"] == "dev"].reset_index(drop=True)
        # Note: inside 2-WY dev, fit blend weights on the other WY only (no leakage!)
        feat_cols = _feature_columns(dev_df, include_terrain=True)
        comp_keys = ("prob_wet", "raw_p10", "raw_p50", "raw_p90", "raw_pt", "res_p10", "res_p50", "res_p90", "res_pt", "nbm_p10", "nbm_p50", "nbm_p90", "nbm_pt", "has_nq")
        oof_comp = {k: np.zeros(len(dev_df), dtype=np.float64) for k in comp_keys}
        wys = dev_df["water_year"].to_numpy(dtype=int)
        for val_wy in sorted(np.unique(wys)):
            mt = wys != val_wy
            mv = wys == val_wy
            c = _fit_predict_pair_hurdles(dev_df.loc[mt], dev_df.loc[mv], feat_cols)
            for k in comp_keys:
                oof_comp[k][mv] = c[k]

        y = dev_df["obs_snow_in"].to_numpy(dtype=np.float64)
        lh = dev_df["lead_hours"].to_numpy(dtype=np.float64)
        reg = dev_df["region"].to_numpy(dtype=str)
        lb = np.where(lh <= 72, 0, np.where(lh <= 144, 1, np.where(lh <= 240, 2, 3)))

        p10_o = np.zeros(len(dev_df))
        p50_o = np.zeros(len(dev_df))
        p90_o = np.zeros(len(dev_df))
        pt_o = np.zeros(len(dev_df))
        for val_wy in sorted(np.unique(wys)):
            mt = wys != val_wy
            mv = wys == val_wy
            for name, gm, use_nbm in [
                ("f24-48", lh <= 48, True),
                ("f72", lh == 72, False),
                ("d4-6", (lh >= 96) & (lh <= 144), False),
                ("d7-10", (lh >= 168) & (lh <= 240), False),
                ("d11-15", lh >= 264, False),
            ]:
                w = _fit_blend_weights(oof_comp, y, mt & gm, use_nbm)
                if np.any(mv & gm):
                    b10, b50, b90, bpt = _apply_blend(oof_comp, w, mv & gm)
                    p10_o[mv & gm], p50_o[mv & gm], p90_o[mv & gm], pt_o[mv & gm] = b10, b50, b90, bpt

        # Per-region spread calibration out-of-fold by WY
        p10_f = p10_o.copy()
        p90_f = p90_o.copy()
        for val_wy in sorted(np.unique(wys)):
            mt = wys != val_wy
            mv = wys == val_wy
            c10, c90 = _calibrate_spread_by_region(
                y[mt], reg[mt], lb[mt], p10_o[mt], p50_o[mt], p90_o[mt],
                reg[mv], lb[mv], p10_o[mv], p50_o[mv], p90_o[mv], target_cov=0.80,
            )
            p10_f[mv], p90_f[mv] = c10, c90

        pred_df = _package_preds(dev_df, "model_stacked", pt_o, p10_in=p10_f, p50_in=p50_o, p90_in=p90_f)
        sc = score_multi_region(dev_df, {"model_stacked": pred_df}, experiment_id="exp016_dev_stacked_oof", regions=all_regions, splits=("dev",))
        upsert_scores_csv(sc)
        print(sc[(sc["model"] == "model_stacked") & (sc["lead_bucket"].isin(["d1-3", "d4-6", "d7-10", "d11-15", "all"]))][cols].to_string(index=False))
        _print_f24_48("DEV OOF f024-48 PROBABILISTIC NBM ONLY", dev_df, pred_df, all_regions)
        return

    # Single sealed-test evaluation: exp017_final_5region_test
    print("\n=== exp017_final_5region_test (5-region dev -> sealed test) ===", flush=True)
    dev_df = pooled_df[pooled_df["split"] == "dev"].reset_index(drop=True)
    test_df = pooled_df[pooled_df["split"] == "test"].reset_index(drop=True)
    pred = fit_predict_stacked(dev_df, test_df, model_name="model_stacked_final", calibrate_spread=False, verbose=True)

    sc = score_multi_region(test_df, {"model_stacked_final": pred}, experiment_id="exp017_final_5region_test", regions=all_regions, splits=("test",))
    upsert_scores_csv(sc)
    generate_html_report(
        stage="Stage 3: 5-Region Stacked Model Evaluated",
        next_action="Review DONE target audit and decide on Batch 2 or production integration",
        candidate_model="model_stacked_final",
    )
    print(sc[(sc["model"] == "model_stacked_final") & (sc["lead_bucket"].isin(["d1-3", "d4-6", "d7-10", "d11-15", "all"]))][cols].to_string(index=False))
    _print_f24_48("FINAL SEALED TEST f024-48 PROBABILISTIC NBM ONLY", test_df, pred, all_regions)

    print("\nFINAL HEAD-TO-HEAD CRPS (SEALED TEST, d1-3 / d4-6 / d7-10 / d11-15 / all):")
    for lb in ("d1-3", "d4-6", "d7-10", "d11-15", "all"):
        pv = sc[sc["lead_bucket"] == lb].pivot_table(index="region", columns="model", values="crps_in").round(4)
        print(f"--- {lb} ---")
        print(pv.to_string())

    # Snow-day bias floor diagnosis: obs >= 1.0" vs forecasted snow days (pred >= 0.5")
    print("\nSNOW-DAY BIAS DIAGNOSIS (SEALED TEST d1-3):")
    tm = test_df["lead_hours"] <= 72
    y = test_df.loc[tm, "obs_snow_in"].to_numpy()
    pm = pred.loc[tm, "snow_in"].to_numpy()
    pn = test_df.loc[tm, "nbm_snow_in"].to_numpy()
    regs = test_df.loc[tm, "region"].to_numpy()
    for rg in all_regions:
        mr = regs == rg
        sd_all = mr & (y >= 1.0)
        sd_hit = mr & (y >= 1.0) & (pm >= 0.5)
        fc_ev = mr & (pm >= 0.5)
        print(
            f"  {rg:20s} | all obs>=1\" (n={sd_all.sum():3d}): model={np.mean(pm[sd_all]-y[sd_all]):+.2f}\", nbm={np.mean(pn[sd_all]-y[sd_all]):+.2f}\" "
            f"| hit(pred>=0.5,n={sd_hit.sum():3d}): {np.mean(pm[sd_hit]-y[sd_hit]):+.2f}\" "
            f"| conditional fc>=0.5 (n={fc_ev.sum():3d}): {np.mean(pm[fc_ev]-y[fc_ev]):+.2f}\""
        )

    # Pair count verification
    for rg in all_regions:
        for lb in ("d1-3", "d4-6", "d7-10", "d11-15", "all"):
            n1 = sc[(sc.region == rg) & (sc.lead_bucket == lb) & (sc.model == "nbm")]["n_pairs"].iloc[0]
            n2 = sc[(sc.region == rg) & (sc.lead_bucket == lb) & (sc.model == "model_stacked_final")]["n_pairs"].iloc[0]
            assert n1 == n2 and n1 > 0, f"Pair mismatch {rg} {lb}: {n1} vs {n2}"
    print("\nALL 5-region sealed-test pair counts IDENTICAL to NBM and > 0!")


if __name__ == "__main__":
    main()
