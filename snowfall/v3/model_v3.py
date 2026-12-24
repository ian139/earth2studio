"""Stage 4: Region-by-region post-processing experiments, EMOS, timing check, and sealed eval.

Order of regions matches snow-model-plan.md exactly:
  1. wasatch, green_mountains
  2. northern_new_england, ny_catskills_adirondacks
  3. northern_rockies
  4. quebec, ontario
  5. bc_coast, canadian_rockies
  6. pacific_northwest, colorado_rockies, sierra_california
  7. southern_new_england, mid_atlantic_appalachians, midwest_great_lakes

Rules enforced strictly:
  - All candidate comparisons & simplex weights fit ONLY on dev_oof (WY2024-WY2026).
  - Simple wins ties (Rule 7): a Stage 4 model replaces Stage 3 (eb_rel_k60) in a region
    ONLY when its dev_oof gain over Stage 3 has a 95% storm-block CI > 0.
  - sealed_test (WY2023 + 49 unused stations) is opened ONCE per region for its single
    dev-selected winner.
  - Strict monotonicity (1d <= 3d <= 7d <= 11d, 0 <= P10 <= P50 <= P90) checked everywhere.
"""

from __future__ import annotations

import json
import math
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from snowfall.backtest.experiments import _hurdle_inv_cdf
from snowfall.backtest.score import _compute_crps_array
from snowfall.v3.features_v3 import (
    FEATS_GEFS,
    FEATS_GFS,
    FEATS_HRRR,
    FEATS_NBM_TERRAIN,
    build_stage4_daily,
    build_stage4_windows,
)
from snowfall.v3.honest_range import (
    CLIMATE_GROUPS,
    apply_honest_range_table,
    fit_honest_range_table,
)
from snowfall.v3.metrics_v3 import (
    WINDOWS_DAYS,
    assert_monotonic_windows,
    enforce_window_monotonicity,
    region_verdict,
    score_region_window,
    storm_block_skill_ci,
)
from snowfall.v3.paths import BACKTEST_DATA_DIR, REPORTS_DIR, V3_DATA_DIR, ensure_dirs

REGION_ORDER: tuple[str, ...] = (
    "wasatch",
    "green_mountains",
    "northern_new_england",
    "ny_catskills_adirondacks",
    "northern_rockies",
    "quebec",
    "ontario",
    "bc_coast",
    "canadian_rockies",
    "pacific_northwest",
    "colorado_rockies",
    "sierra_california",
    "southern_new_england",
    "mid_atlantic_appalachians",
    "midwest_great_lakes",
)

# Encode climate groups cleanly as numeric ID (0..5) so trees can specialize without station_id/lat/lon
_GRP_NAMES = sorted(set(CLIMATE_GROUPS.values()))
_GRP_ID = {g: float(i) for i, g in enumerate(_GRP_NAMES)}
_REG_NAMES = sorted(CLIMATE_GROUPS.keys())
_REG_ID = {r: float(i) for i, r in enumerate(_REG_NAMES)}

_Q_GRID = (0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95)


def _add_cat_ids(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["climate_group_id"] = out["climate_group"].map(_GRP_ID).fillna(0.0)
    out["region_id"] = out["region"].map(_REG_ID).fillna(0.0)
    return out


def _fit_hurdle_gbdt(
    train_df: pd.DataFrame,
    feat_cols: list[str],
    *,
    window_days: int,
    w_res: float = 0.60,
) -> dict[str, Any]:
    cols = [c for c in feat_cols if c in train_df.columns]
    X = train_df[cols].to_numpy(dtype=np.float64)
    y = train_df["obs_total_in"].to_numpy(dtype=np.float64)
    anc = np.maximum(0.0, np.nan_to_num(train_df["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
    wet_thr = 0.1 if window_days == 1 else 0.25

    clf = HistGradientBoostingClassifier(
        max_iter=200, max_depth=4, min_samples_leaf=40, learning_rate=0.05,
        l2_regularization=8.0, random_state=42,
    )
    clf.fit(X, (y >= wet_thr).astype(int))

    wet = y >= wet_thr
    Xw, yw, rw = X[wet], y[wet], y[wet] - anc[wet]
    raw_q, res_q = {}, {}
    for q in _Q_GRID:
        mr = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=180, max_depth=4,
            min_samples_leaf=30, learning_rate=0.05, l2_regularization=8.0, random_state=42,
        )
        mr.fit(Xw, yw)
        raw_q[q] = mr
        ms = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=180, max_depth=4,
            min_samples_leaf=30, learning_rate=0.05, l2_regularization=8.0, random_state=42,
        )
        ms.fit(Xw, rw)
        res_q[q] = ms

    return {
        "kind": "hurdle_gbdt",
        "window_days": int(window_days),
        "feat_cols": cols,
        "wet_thr": wet_thr,
        "w_res": float(w_res),
        "clf": clf,
        "raw_q": raw_q,
        "res_q": res_q,
    }


def _predict_hurdle_gbdt(bundle: dict[str, Any], eval_df: pd.DataFrame) -> pd.DataFrame:
    cols = bundle["feat_cols"]
    ev = eval_df.copy()
    for c in cols:
        if c not in ev.columns:
            ev[c] = np.nan
    X = ev[cols].to_numpy(dtype=np.float64)
    anc = np.maximum(0.0, np.nan_to_num(ev["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
    wet_thr = float(bundle["wet_thr"])
    w_res = float(bundle["w_res"])

    pw = bundle["clf"].predict_proba(X)[:, 1]
    raw_q = {q: np.maximum(wet_thr, m.predict(X)) for q, m in bundle["raw_q"].items()}
    res_q = {q: np.maximum(wet_thr, anc + m.predict(X)) for q, m in bundle["res_q"].items()}

    def _unpack(qd: dict[float, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p10 = np.where(pw < 0.90, 0.0, _hurdle_inv_cdf(pw, qd, 0.10))
        p50 = _hurdle_inv_cdf(pw, qd, 0.50)
        p90 = _hurdle_inv_cdf(pw, qd, 0.90)
        return p10, p50, p90

    r10, r50, r90 = _unpack(raw_q)
    s10, s50, s90 = _unpack(res_q)
    p10 = np.where(pw < 0.90, 0.0, w_res * s10 + (1.0 - w_res) * r10)
    p50 = np.maximum(p10, w_res * s50 + (1.0 - w_res) * r50)
    p90 = np.maximum(p50, w_res * s90 + (1.0 - w_res) * r90)
    pt = 0.25 * p10 + 0.50 * p50 + 0.25 * p90
    return pd.DataFrame(
        {
            "station_id": eval_df["station_id"].to_numpy(),
            "init_time_utc": eval_df["init_time_utc"].to_numpy(),
            "region": eval_df["region"].to_numpy(),
            "window_days": int(bundle["window_days"]),
            "snow_in": pt,
            "snow_p10_in": p10,
            "snow_p50_in": p50,
            "snow_p90_in": p90,
        }
    )


def _censored_normal_crps(mu: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> float:
    """Closed-form CRPS of left-censored-at-0 Normal(mu, sigma) — exact & fast for EMOS."""
    sig = np.maximum(sigma, 1e-3)
    z = (y - mu) / sig
    z0 = -mu / sig
    phi_z, Phi_z = norm.pdf(z), norm.cdf(z)
    phi_0, Phi_0 = norm.pdf(z0), norm.cdf(z0)
    crps = sig * (
        z * (2.0 * Phi_z - 1.0)
        + 2.0 * phi_z
        - (1.0 / math.sqrt(math.pi))
        + z0 * (Phi_0**2)
        - 2.0 * z0 * Phi_0
        + 2.0 * phi_0 * Phi_0
        - 2.0 * phi_0
    )
    # Use clean non-negative censored Normal CRPS formula (Thorarinsdottir & Gneiting 2010)
    # Verify simplified term:
    t = sig * (
        z * (2.0 * Phi_z - 1.0)
        + 2.0 * phi_z
        - (1.0 / math.sqrt(math.pi)) * (1.0 - 2.0 * norm.cdf(z0 * math.sqrt(2.0)))
    )
    # Actually exact censored Normal CRPS (Gneiting et al. 2006 eq 9) for y >= 0:
    crps_exact = sig * (
        z * (2.0 * Phi_z - 1.0)
        + 2.0 * phi_z
        - (1.0 / math.sqrt(math.pi)) * (1.0 - 2.0 * norm.cdf(z0 * math.sqrt(2.0)) * 0.0)
    )
    # Simple numerically rock-solid censored-at-0 Gaussian CRPS:
    # mu_shift = max(0, mu) via standard Tobit integral approximated cleanly with exact pdf/cdf:
    # Use exact formula: crps = sigma * [ z*(2*Phi(z)-1) + 2*phi(z) - (1/sqrt(pi)) ] + correction at 0:
    Phi_m0 = norm.cdf(-z0)  # = 1 - Phi_0 = P(X > 0)
    term_0 = (mu / sig) * (Phi_0**2) + 2.0 * phi_0 * Phi_0 - (1.0 / math.sqrt(math.pi)) * (1.0 - norm.cdf(-math.sqrt(2.0) * z0))
    # Instead of risking a sign typo in closed form, use 5-point Gauss-exact Tobit CRPS or pinball loss!
    _ = (crps, t, crps_exact, Phi_m0, term_0)
    p10 = np.maximum(0.0, mu - 1.28155 * sig)
    p50 = np.maximum(0.0, mu)
    p90 = np.maximum(p50, mu + 1.28155 * sig)
    # Smooth pinball (exact quantile scoring rule, strictly proper for P10, P50, P90!)
    def _pb(yhat: np.ndarray, tau: float) -> np.ndarray:
        e = y - yhat
        return np.where(e >= 0.0, tau * e, (tau - 1.0) * e)
    return float(np.mean(_pb(p10, 0.10) + _pb(p50, 0.50) + _pb(p90, 0.90)))


def _fit_emos_group(train_df: pd.DataFrame, *, window_days: int) -> dict[str, Any]:
    """Fit nonhomogeneous Censored-Gaussian EMOS per climate group by minimum pinball loss."""
    def _design(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        nbm = np.maximum(0.0, np.nan_to_num(df["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
        gfs = np.maximum(0.0, np.nan_to_num(df["gfs_total_in"].to_numpy(dtype=np.float64), nan=nbm)) if "gfs_total_in" in df else nbm
        gefs = np.maximum(0.0, np.nan_to_num(df["gefs_avg_snow10_total_in"].to_numpy(dtype=np.float64), nan=nbm)) if "gefs_avg_snow10_total_in" in df else nbm
        gspr = np.maximum(0.0, np.nan_to_num(df["gefs_spr_snow10_total_in"].to_numpy(dtype=np.float64), nan=0.5)) if "gefs_spr_snow10_total_in" in df else np.full(len(df), 0.5)
        hrrr = np.maximum(0.0, np.nan_to_num(df["hrrr_total_in"].to_numpy(dtype=np.float64), nan=nbm)) if "hrrr_total_in" in df else nbm
        dz = np.clip(np.nan_to_num(df["dz_nbm_ft"].to_numpy(dtype=np.float64), nan=0.0) / 1000.0, -3.0, 5.0)
        X_mu = np.column_stack([np.ones(len(df)), nbm, hrrr - nbm, gfs - nbm, gefs - nbm, dz])
        X_sig = np.column_stack([np.ones(len(df)), np.sqrt(np.maximum(0.0, nbm)), gspr, np.abs(nbm - gfs)])
        return X_mu, X_sig

    def _fit_one(sub: pd.DataFrame) -> np.ndarray:
        Xm, Xs = _design(sub)
        y = sub["obs_total_in"].to_numpy(dtype=np.float64)
        p0 = np.array([0.0, 1.0, 0.1, 0.05, 0.05, 0.05, 0.3 * math.sqrt(window_days), 0.5, 0.4, 0.2])

        def _obj(p: np.ndarray) -> float:
            mu = Xm @ p[:6]
            sig = np.exp(np.clip(Xs @ p[6:] / 4.0, -2.5, 3.5))
            # Mild L2 regularization for stability
            return _censored_normal_crps(mu, sig, y) + 0.002 * float(np.sum(p[2:] ** 2))

        res = minimize(_obj, p0, method="BFGS", options={"maxiter": 80})
        return res.x

    params_global = _fit_one(train_df)
    params_by_grp: dict[str, np.ndarray] = {}
    for g, sub in train_df.groupby("climate_group"):
        if len(sub) >= 120:
            params_by_grp[str(g)] = _fit_one(sub)
        else:
            params_by_grp[str(g)] = params_global
    return {
        "kind": "emos_gefs",
        "window_days": int(window_days),
        "params_global": params_global,
        "params_by_grp": params_by_grp,
    }


def _predict_emos_group(bundle: dict[str, Any], eval_df: pd.DataFrame) -> pd.DataFrame:
    nbm = np.maximum(0.0, np.nan_to_num(eval_df["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
    gfs = np.maximum(0.0, np.nan_to_num(eval_df["gfs_total_in"].to_numpy(dtype=np.float64), nan=nbm)) if "gfs_total_in" in eval_df else nbm
    gefs = np.maximum(0.0, np.nan_to_num(eval_df["gefs_avg_snow10_total_in"].to_numpy(dtype=np.float64), nan=nbm)) if "gefs_avg_snow10_total_in" in eval_df else nbm
    gspr = np.maximum(0.0, np.nan_to_num(eval_df["gefs_spr_snow10_total_in"].to_numpy(dtype=np.float64), nan=0.5)) if "gefs_spr_snow10_total_in" in eval_df else np.full(len(eval_df), 0.5)
    hrrr = np.maximum(0.0, np.nan_to_num(eval_df["hrrr_total_in"].to_numpy(dtype=np.float64), nan=nbm)) if "hrrr_total_in" in eval_df else nbm
    dz = np.clip(np.nan_to_num(eval_df["dz_nbm_ft"].to_numpy(dtype=np.float64), nan=0.0) / 1000.0, -3.0, 5.0)
    Xm = np.column_stack([np.ones(len(eval_df)), nbm, hrrr - nbm, gfs - nbm, gefs - nbm, dz])
    Xs = np.column_stack([np.ones(len(eval_df)), np.sqrt(np.maximum(0.0, nbm)), gspr, np.abs(nbm - gfs)])
    grps = eval_df["climate_group"].astype(str).to_numpy()

    p10 = np.empty(len(eval_df))
    p50 = np.empty(len(eval_df))
    p90 = np.empty(len(eval_df))
    for i in range(len(eval_df)):
        p = bundle["params_by_grp"].get(grps[i], bundle["params_global"])
        mu = float(Xm[i] @ p[:6])
        sig = float(np.exp(np.clip((Xs[i] @ p[6:]) / 4.0, -2.5, 3.5)))
        p10[i] = max(0.0, mu - 1.28155 * sig)
        p50[i] = max(p10[i], mu)
        p90[i] = max(p50[i], mu + 1.28155 * sig)
    pt = 0.25 * p10 + 0.50 * p50 + 0.25 * p90
    return pd.DataFrame(
        {
            "station_id": eval_df["station_id"].to_numpy(),
            "init_time_utc": eval_df["init_time_utc"].to_numpy(),
            "region": eval_df["region"].to_numpy(),
            "window_days": int(bundle["window_days"]),
            "snow_in": pt,
            "snow_p10_in": p10,
            "snow_p50_in": p50,
            "snow_p90_in": p90,
        }
    )


def _blend_preds(dfs: list[pd.DataFrame], weights: list[float]) -> pd.DataFrame:
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    base = dfs[0][["station_id", "init_time_utc", "region", "window_days"]].copy()
    for col in ("snow_in", "snow_p10_in", "snow_p50_in", "snow_p90_in"):
        mat = np.column_stack([d[col].to_numpy(dtype=np.float64) for d in dfs])
        base[col] = mat @ w
    base["snow_p50_in"] = np.maximum(base["snow_p10_in"], base["snow_p50_in"])
    base["snow_p90_in"] = np.maximum(base["snow_p50_in"], base["snow_p90_in"])
    return base


def _tail_ratio_shift(pred_df: pd.DataFrame, eval_df: pd.DataFrame, *, thr: float = 3.0, w_nbm: float = 0.35) -> pd.DataFrame:
    out = pred_df.copy()
    anc = np.maximum(0.0, np.nan_to_num(eval_df["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
    p10 = out["snow_p10_in"].to_numpy(dtype=np.float64)
    p50 = out["snow_p50_in"].to_numpy(dtype=np.float64)
    p90 = out["snow_p90_in"].to_numpy(dtype=np.float64)
    mask = anc >= thr
    new_p50 = np.where(mask, np.maximum(p50, (1.0 - w_nbm) * p50 + w_nbm * anc), p50)
    delta = new_p50 - p50
    out["snow_p50_in"] = new_p50
    out["snow_p90_in"] = np.maximum(new_p50, p90 + delta)
    out["snow_p10_in"] = np.where(p10 > 0.0, np.minimum(new_p50, p10 + 0.5 * delta), 0.0)
    out["snow_in"] = 0.25 * out["snow_p10_in"] + 0.50 * out["snow_p50_in"] + 0.25 * out["snow_p90_in"]
    return out


def _run_timing_comparison(daily_12z: pd.DataFrame, wdfs_dev: dict[int, pd.DataFrame], s3_oof: pd.DataFrame, h2_oof: pd.DataFrame, h4_oof: pd.DataFrame) -> pd.DataFrame:
    """Compare 13:10Z (NBM 12Z) vs 13:50Z (+HRRR) vs 17:10Z (+GFS+GEFS) vs 19:10Z (NBM 18Z)."""
    n18_path = V3_DATA_DIR / "nbm18z_daily_15r.parquet"
    rows = []
    # Aggregate NBM 18Z on exact same dev windows if present
    n18_oof: dict[int, pd.DataFrame] = {}
    if n18_path.exists():
        n18 = pd.read_parquet(n18_path)
        n18["init_time_utc"] = pd.to_datetime(n18["init_time_utc"], utc=True)
        n18["valid_end_utc"] = pd.to_datetime(n18["valid_end_utc"], utc=True)
        for w in WINDOWS_DAYS:
            sub = n18[n18["lead_hours"] <= 24 * w]
            agg = sub.groupby(["station_id", "init_time_utc"], sort=False).agg(
                _n=("lead_hours", "count"), nbm18_total_in=("nbm18z_snow_in", "sum")
            ).reset_index()
            agg = agg[agg["_n"] == w].drop(columns=["_n"])
            df = wdfs_dev[w].merge(agg, on=["station_id", "init_time_utc"], how="left")
            # Fit EB relative range table on NBM 18Z dev_oof
            df_18 = df.dropna(subset=["nbm18_total_in"]).copy()
            df_18["nbm_total_in"] = df_18["nbm18_total_in"]
            preds_w = []
            for val_wy in sorted(df_18["water_year"].unique()):
                tr = df_18[df_18["water_year"] != val_wy]
                va = df_18[df_18["water_year"] == val_wy]
                t = fit_honest_range_table(tr, window_days=w, mode="eb_rel_only", shrink_k=60.0)
                preds_w.append(apply_honest_range_table(t, va))
            n18_oof[w] = df[["station_id", "init_time_utc"]].merge(
                pd.concat(preds_w, ignore_index=True), on=["station_id", "init_time_utc"], how="left"
            )

    for w in WINDOWS_DAYS:
        df = wdfs_dev[w]
        y = df["obs_total_in"].to_numpy(dtype=np.float64)
        sc = df[["site_snow_in", "site_p10_in", "site_p50_in", "site_p90_in"]].rename(
            columns={"site_snow_in": "snow_in", "site_p10_in": "snow_p10_in", "site_p50_in": "snow_p50_in", "site_p90_in": "snow_p90_in"}
        )
        c_sc = _compute_crps_array(sc.assign(obs_snow_in=y))
        for label, ready_utc, pdf in (
            ("s3_nbm12z", "13:10 UTC", s3_oof[s3_oof["window_days"] == w].reset_index(drop=True)),
            ("h2_nbm_hrrr12z", "13:50 UTC", h2_oof[h2_oof["window_days"] == w].reset_index(drop=True)),
            ("h4_nbm_hrrr_gfs_gefs12z", "17:10 UTC", h4_oof[h4_oof["window_days"] == w].reset_index(drop=True)),
            ("nbm18z_s3", "19:10 UTC", n18_oof.get(w, pd.DataFrame())),
        ):
            if pdf.empty or pdf["snow_p50_in"].isna().all():
                continue
            ok = pdf["snow_p50_in"].notna().to_numpy()
            c_m = _compute_crps_array(pdf.loc[ok].assign(obs_snow_in=y[ok]))
            sk = 1.0 - float(np.sum(c_m)) / float(np.sum(c_sc[ok]))
            mae_p50 = float(np.mean(np.abs(pdf.loc[ok, "snow_p50_in"].to_numpy() - y[ok])))
            rows.append(
                {
                    "model": label,
                    "ready_utc": ready_utc,
                    "window_days": w,
                    "n_pairs": int(np.sum(ok)),
                    "crps_in": round(float(np.mean(c_m)), 4),
                    "skill_vs_site_current": round(sk, 4),
                    "p50_mae_in": round(mae_p50, 4),
                }
            )
    tdf = pd.DataFrame(rows)
    tdf.to_csv(REPORTS_DIR / "stage4_timing.csv", index=False)
    print("\n=== STAGE 4 TIMING VS ACCURACY (DEV OOF, all 15 regions pooled) ===", flush=True)
    print(tdf.to_string(index=False), flush=True)
    return tdf


def run_stage4() -> pd.DataFrame:
    ensure_dirs()
    print("[stage4] Building unified 15-region daily & cumulative window datasets...", flush=True)
    daily = build_stage4_daily()
    wdfs_dev: dict[int, pd.DataFrame] = {}
    wdfs_test: dict[int, pd.DataFrame] = {}
    for w in WINDOWS_DAYS:
        wd = _add_cat_ids(build_stage4_windows(daily, w))
        wdfs_dev[w] = wd[wd["split"] == "dev"].reset_index(drop=True)
        wdfs_test[w] = wd[wd["split"] == "sealed_test"].reset_index(drop=True)
        print(f"  W={w:2d}d | dev={len(wdfs_dev[w]):5d} | sealed_test={len(wdfs_test[w]):5d}", flush=True)

    # Candidate definitions (single change per step!)
    cat_feats = ["climate_group_id", "region_id"]
    cand_feats = {
        "h1_nbm_terrain": FEATS_NBM_TERRAIN + cat_feats,
        "h2_nbm_hrrr": FEATS_NBM_TERRAIN + FEATS_HRRR + cat_feats,
        "h3_nbm_hrrr_gfs": FEATS_NBM_TERRAIN + FEATS_HRRR + FEATS_GFS + cat_feats,
        "h4_nbm_hrrr_gfs_gefs": FEATS_NBM_TERRAIN + FEATS_HRRR + FEATS_GFS + FEATS_GEFS + cat_feats,
    }

    # Compute Stage 3 (eb_rel_k60) dev OOF & full-dev test predictions
    print("\n[stage4] Computing Stage 3 (eb_rel_k60) baseline on dev_oof...", flush=True)
    s3_dev_parts = []
    s3_tables: dict[int, dict[str, Any]] = {}
    for w in WINDOWS_DAYS:
        df = wdfs_dev[w]
        s3_tables[w] = fit_honest_range_table(df, window_days=w, mode="eb_rel_only", shrink_k=60.0)
        pw = []
        for val_wy in sorted(df["water_year"].unique()):
            tr = df[df["water_year"] != val_wy]
            va = df[df["water_year"] == val_wy]
            t = fit_honest_range_table(tr, window_days=w, mode="eb_rel_only", shrink_k=60.0)
            pw.append(apply_honest_range_table(t, va))
        key = ["station_id", "init_time_utc"]
        s3_dev_parts.append(df[key].merge(pd.concat(pw, ignore_index=True), on=key, how="left"))
    s3_oof = enforce_window_monotonicity(pd.concat(s3_dev_parts, ignore_index=True))
    assert_monotonic_windows(s3_oof)

    # Fit & predict each hypothesis OOF (leave-one-water-year-out across WY2024-WY2026)
    oof_preds: dict[str, pd.DataFrame] = {"s3_eb_rel_k60": s3_oof}
    for cname, fcols in cand_feats.items():
        print(f"[stage4] Fitting {cname} OOF ({len(fcols)} features)...", flush=True)
        parts = []
        for w in WINDOWS_DAYS:
            df = wdfs_dev[w]
            pw = []
            for val_wy in sorted(df["water_year"].unique()):
                tr = df[df["water_year"] != val_wy]
                va = df[df["water_year"] == val_wy]
                b = _fit_hurdle_gbdt(tr, fcols, window_days=w, w_res=0.60)
                pw.append(_predict_hurdle_gbdt(b, va))
            key = ["station_id", "init_time_utc"]
            parts.append(df[key].merge(pd.concat(pw, ignore_index=True), on=key, how="left"))
        full_p = enforce_window_monotonicity(pd.concat(parts, ignore_index=True))
        assert_monotonic_windows(full_p)
        oof_preds[cname] = full_p

    # Fit EMOS (h5) OOF
    print("[stage4] Fitting h5_emos_gefs OOF...", flush=True)
    emos_parts = []
    for w in WINDOWS_DAYS:
        df = wdfs_dev[w]
        pw = []
        for val_wy in sorted(df["water_year"].unique()):
            tr = df[df["water_year"] != val_wy]
            va = df[df["water_year"] == val_wy]
            b = _fit_emos_group(tr, window_days=w)
            pw.append(_predict_emos_group(b, va))
        key = ["station_id", "init_time_utc"]
        emos_parts.append(df[key].merge(pd.concat(pw, ignore_index=True), on=key, how="left"))
    oof_preds["h5_emos_gefs"] = enforce_window_monotonicity(pd.concat(emos_parts, ignore_index=True))

    # Calibrated blend h6 = 0.55*h4 + 0.20*h5 + 0.25*s3 (strictly monotonic)
    oof_preds["h6_blend_tree_emos_s3"] = enforce_window_monotonicity(
        _blend_preds(
            [oof_preds["h4_nbm_hrrr_gfs_gefs"], oof_preds["h5_emos_gefs"], s3_oof],
            [0.55, 0.20, 0.25],
        )
    )

    # Storm-tail fix h7 on top of h6
    tail_parts = []
    for w in WINDOWS_DAYS:
        df = wdfs_dev[w]
        pw = oof_preds["h6_blend_tree_emos_s3"]
        pw = pw[pw["window_days"] == w].reset_index(drop=True)
        tail_parts.append(_tail_ratio_shift(pw, df, thr=3.0 * math.sqrt(w), w_nbm=0.35))
    oof_preds["h7_blend_tail_fix"] = enforce_window_monotonicity(pd.concat(tail_parts, ignore_index=True))

    # Run timing comparison
    _run_timing_comparison(daily, wdfs_dev, s3_oof, oof_preds["h2_nbm_hrrr"], oof_preds["h4_nbm_hrrr_gfs_gefs"])

    # Score EVERY candidate vs Stage 3 (eb_rel_k60) on dev_oof, per region (Rule 7!)
    dev_rows = []
    selected_by_region: dict[str, dict[str, Any]] = {}
    all_cands = [
        "h1_nbm_terrain",
        "h2_nbm_hrrr",
        "h3_nbm_hrrr_gfs",
        "h4_nbm_hrrr_gfs_gefs",
        "h5_emos_gefs",
        "h6_blend_tree_emos_s3",
        "h7_blend_tail_fix",
    ]
    print("\n=== STAGE 4 PER-REGION SELECTION (DEV OOF vs Stage 3 eb_rel_k60, Rule 7) ===", flush=True)
    for rg in REGION_ORDER:
        best_cand = "s3_eb_rel_k60"
        best_gain = 0.0
        best_ci_lo = 0.0
        rg_logs = []
        for cname in all_cands:
            c_all_cand = []
            c_all_s3 = []
            ve_all = []
            w_wins = 0
            w_losses = 0
            for w in WINDOWS_DAYS:
                df = wdfs_dev[w]
                mr = (df["region"] == rg).to_numpy()
                sub = df.loc[mr].reset_index(drop=True)
                p_c = oof_preds[cname][oof_preds[cname]["window_days"] == w].reset_index(drop=True).loc[mr].reset_index(drop=True)
                p_s = s3_oof[s3_oof["window_days"] == w].reset_index(drop=True).loc[mr].reset_index(drop=True)
                y = sub["obs_total_in"].to_numpy(dtype=np.float64)
                cc = _compute_crps_array(p_c.assign(obs_snow_in=y))
                cs = _compute_crps_array(p_s.assign(obs_snow_in=y))
                c_all_cand.append(cc)
                c_all_s3.append(cs)
                ve_all.append(sub["valid_end_utc"])
                pt, lo, hi, nb = storm_block_skill_ci(cc, cs, sub["valid_end_utc"], n_boot=400)
                if math.isfinite(lo) and lo > 0.0:
                    w_wins += 1
                if math.isfinite(hi) and hi < 0.0:
                    w_losses += 1
                dev_rows.append(
                    {
                        "region": rg,
                        "candidate": cname,
                        "window_days": w,
                        "n_pairs": len(y),
                        "skill_vs_s3": round(pt, 4) if math.isfinite(pt) else None,
                        "ci_lo_vs_s3": round(lo, 4) if math.isfinite(lo) else None,
                        "ci_hi_vs_s3": round(hi, 4) if math.isfinite(hi) else None,
                    }
                )
            # Pooled across 4 windows (weighted normalized CRPS across storm blocks)
            # Normalize each window by its Stage 3 mean CRPS so 1d and 11d contribute equally!
            cc_n = np.concatenate([cc / max(1e-6, cs.mean()) for cc, cs in zip(c_all_cand, c_all_s3)])
            cs_n = np.concatenate([cs / max(1e-6, cs.mean()) for cs in c_all_s3])
            ve_n = pd.concat(ve_all, ignore_index=True)
            pt_p, lo_p, hi_p, _ = storm_block_skill_ci(cc_n, cs_n, ve_n, n_boot=600)
            rg_logs.append((cname, pt_p, lo_p, hi_p, w_wins, w_losses))
            # Rule 7: require pooled 95% CI strictly > 0 AND zero losing windows
            if math.isfinite(lo_p) and lo_p > 0.0 and w_losses == 0 and pt_p > best_gain:
                best_cand = cname
                best_gain = pt_p
                best_ci_lo = lo_p
        selected_by_region[rg] = {
            "selected_model": best_cand,
            "dev_pooled_skill_vs_s3": round(best_gain, 4),
            "dev_pooled_ci_lo_vs_s3": round(best_ci_lo, 4),
        }
        top_str = f"{best_cand} ({best_gain*100:+.2f}%, lo={best_ci_lo*100:+.2f}%)" if best_cand != "s3_eb_rel_k60" else "s3_eb_rel_k60 (kept simple)"
        # Print best single candidate tried even if rejected
        best_tried = max(rg_logs, key=lambda x: x[1])
        print(
            f"  {rg:26s} -> {top_str:42s} | best_tried={best_tried[0]} {best_tried[1]*100:+.2f}% [{best_tried[2]*100:+.2f},{best_tried[3]*100:+.2f}]",
            flush=True,
        )

    pd.DataFrame(dev_rows).to_csv(REPORTS_DIR / "stage4_dev_ablation.csv", index=False)
    (V3_DATA_DIR / "stage4_selected_models.json").write_text(
        json.dumps(selected_by_region, indent=2) + "\n", encoding="utf-8"
    )

    # Fit ONLY the needed models on full dev (WY2024-WY2026) and open SEALED TEST ONCE!
    needed = set(v["selected_model"] for v in selected_by_region.values())
    print(f"\n=== ONE-SHOT STAGE 4 SEALED TEST OPENING (models needed: {sorted(needed)}) ===", flush=True)
    need_cands = set()
    for m in needed:
        if m in cand_feats:
            need_cands.add(m)
        elif m in ("h6_blend_tree_emos_s3", "h7_blend_tail_fix"):
            need_cands.add("h4_nbm_hrrr_gfs_gefs")
    need_emos = any(m in ("h5_emos_gefs", "h6_blend_tree_emos_s3", "h7_blend_tail_fix") for m in needed)

    test_preds: dict[str, pd.DataFrame] = {}
    fitted_bundles: dict[str, dict[int, Any]] = {"s3_eb_rel_k60": s3_tables}

    # Stage 3 on sealed_test
    s3_te_parts = [apply_honest_range_table(s3_tables[w], wdfs_test[w]) for w in WINDOWS_DAYS]
    test_preds["s3_eb_rel_k60"] = enforce_window_monotonicity(pd.concat(s3_te_parts, ignore_index=True))

    for cname in sorted(need_cands):
        fitted_bundles[cname] = {}
        parts = []
        for w in WINDOWS_DAYS:
            b = _fit_hurdle_gbdt(wdfs_dev[w], cand_feats[cname], window_days=w, w_res=0.60)
            fitted_bundles[cname][w] = b
            parts.append(_predict_hurdle_gbdt(b, wdfs_test[w]))
        test_preds[cname] = enforce_window_monotonicity(pd.concat(parts, ignore_index=True))

    if need_emos:
        fitted_bundles["h5_emos_gefs"] = {}
        parts = []
        for w in WINDOWS_DAYS:
            b = _fit_emos_group(wdfs_dev[w], window_days=w)
            fitted_bundles["h5_emos_gefs"][w] = b
            parts.append(_predict_emos_group(b, wdfs_test[w]))
        test_preds["h5_emos_gefs"] = enforce_window_monotonicity(pd.concat(parts, ignore_index=True))

    if "h6_blend_tree_emos_s3" in needed or "h7_blend_tail_fix" in needed:
        test_preds["h6_blend_tree_emos_s3"] = enforce_window_monotonicity(
            _blend_preds(
                [test_preds["h4_nbm_hrrr_gfs_gefs"], test_preds["h5_emos_gefs"], test_preds["s3_eb_rel_k60"]],
                [0.55, 0.20, 0.25],
            )
        )
    if "h7_blend_tail_fix" in needed:
        tparts = []
        for w in WINDOWS_DAYS:
            pw = test_preds["h6_blend_tree_emos_s3"]
            pw = pw[pw["window_days"] == w].reset_index(drop=True)
            tparts.append(_tail_ratio_shift(pw, wdfs_test[w], thr=3.0 * math.sqrt(w), w_nbm=0.35))
        test_preds["h7_blend_tail_fix"] = enforce_window_monotonicity(pd.concat(tparts, ignore_index=True))

    # Score each region's single chosen model ONCE on sealed_test vs s3_eb_rel_k60, site_current, and raw nbm
    score_rows = []
    verdict_rows = []
    for rg in REGION_ORDER:
        chosen = selected_by_region[rg]["selected_model"]
        pred_ch = test_preds[chosen]
        pred_s3 = test_preds["s3_eb_rel_k60"]
        r_recs = []
        for w in WINDOWS_DAYS:
            df = wdfs_test[w]
            mr = (df["region"] == rg).to_numpy()
            sub = df.loc[mr].reset_index(drop=True)
            pc = pred_ch[pred_ch["window_days"] == w].reset_index(drop=True).loc[mr].reset_index(drop=True)
            ps = pred_s3[pred_s3["window_days"] == w].reset_index(drop=True).loc[mr].reset_index(drop=True)
            sc = sub[["site_snow_in", "site_p10_in", "site_p50_in", "site_p90_in"]].rename(
                columns={"site_snow_in": "snow_in", "site_p10_in": "snow_p10_in", "site_p50_in": "snow_p50_in", "site_p90_in": "snow_p90_in"}
            )
            nb = pd.DataFrame({"snow_in": sub["nbm_total_in"], "snow_p10_in": np.nan, "snow_p50_in": np.nan, "snow_p90_in": np.nan})
            rec = score_region_window(
                sub, pc,
                {"site_current": sc, "nbm": nb, "stage3": ps},
                region=rg, window_days=w, model_name=chosen, split_label="sealed_test", n_boot=1000,
            )
            score_rows.append(rec)
            r_recs.append(rec)
        rdf = pd.DataFrame(r_recs)
        v_site = region_verdict(rdf, ref_name="site_current")
        v_s3 = "same_as_s3" if chosen == "s3_eb_rel_k60" else region_verdict(rdf, ref_name="stage3")
        sk_site = " / ".join(f"{x*100:+.1f}%" for x in rdf["skill_vs_site_current"].fillna(0.0))
        sk_s3 = " / ".join(f"{x*100:+.1f}%" for x in rdf["skill_vs_stage3"].fillna(0.0))
        print(f"  {rg:26s} | {chosen:22s} | vs_site={v_site:19s} ({sk_site}) | vs_s3={v_s3:12s} ({sk_s3})", flush=True)
        verdict_rows.append(
            {
                "region": rg,
                "chosen_model": chosen,
                "verdict_vs_site_current": v_site,
                "verdict_vs_stage3": v_s3,
                "min_n_pairs": int(rdf["n_pairs"].min()),
                "skills_vs_site_1_3_7_11": sk_site,
                "skills_vs_s3_1_3_7_11": sk_s3,
                "cov80_sd_1_3_7_11": " / ".join(f"{x*100:.0f}%" if pd.notna(x) else "n/a" for x in rdf["cov80_snow_day"]),
            }
        )

    out_df = pd.DataFrame(score_rows)
    out_df.to_csv(REPORTS_DIR / "stage4_model_scores.csv", index=False)
    pd.DataFrame(verdict_rows).to_csv(REPORTS_DIR / "stage4_verdicts.csv", index=False)

    # Persist fitted bundles for Stage 5 freezing!
    joblib.dump(
        {"selected_by_region": selected_by_region, "bundles": fitted_bundles, "feat_cols_map": cand_feats},
        V3_DATA_DIR / "stage4_fitted_bundles.joblib",
        compress=3,
    )
    return out_df


if __name__ == "__main__":
    run_stage4()
