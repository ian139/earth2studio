"""Track 4: ECMWF IFS / AIFS ensemble spread value & feasibility experiment.

Evaluates whether adding 12Z ECMWF IFS-ENS spread (ready ~20:30 UTC) on top of
12Z NBM + HRRR + GFS + GEFS (ready 17:10 UTC) and 18Z NBM (ready 19:10 UTC)
meaningfully improves 1-11 day range precision (80% P10-P90 and 50% P25-P75
sharpness, coverage, Winkler score, and CRPS) on strictly dev WY2024-WY2026
leave-one-winter-out OOF CV pairs.

Strict guards:
  - Uses ONLY dev data (WY2024-WY2026, non-sealed stations from splits_v3.json).
  - NEVER tunes on or evaluates WY2023 (sealed_test).
  - Enforces strict quantile ordering (0 <= P10 <= P25 <= P50 <= P75 <= P90) and
    window monotonicity (1d <= 3d <= 7d <= 11d) with 0 violations.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pygrib
import requests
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
from snowfall.v3.honest_range import CLIMATE_GROUPS
from snowfall.v3.metrics_v3 import WINDOWS_DAYS, storm_block_skill_ci
from snowfall.v3.paths import BACKTEST_DATA_DIR, V3_DATA_DIR

OUT_CSV = Path(__file__).resolve().parent / "results_ecmwf.csv"
CACHE_PATH = V3_DATA_DIR / "ifs_ens_dev_48cyc.parquet"

_GRP_ID = {g: float(i) for i, g in enumerate(sorted(set(CLIMATE_GROUPS.values())))}
_REG_ID = {r: float(i) for i, r in enumerate(sorted(CLIMATE_GROUPS.keys()))}
_Q_GRID = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
_Q5 = (0.10, 0.25, 0.50, 0.75, 0.90)

BASE_FEATS = (
    FEATS_NBM_TERRAIN
    + FEATS_HRRR
    + FEATS_GFS
    + FEATS_GEFS
    + ["climate_group_id", "region_id"]
)

ECMWF_ENS_FEATS = [
    "ifs_ens_tp_mean_in",
    "ifs_ens_tp_std_in",
    "ifs_ens_tp_iqr_in",
    "ifs_ens_tp_p90_p10_in",
    "ifs_ens_t2m_mean_c",
    "ifs_ens_t2m_std_c",
    "ifs_ens_t2m_iqr_c",
    "ifs_ens_snow_proxy_mean_in",
    "ifs_ens_snow_proxy_std_in",
    "ifs_ens_snow_proxy_p90_p10_in",
    "ifs_ens_rel_spr",
    "mm_nbm_ifs_qpf_diff",
    "mm_gefs_ifs_qpf_diff",
    "mm_qpf_std_with_ifs",
]

NBM18Z_FEATS = [
    "nbm18z_total_in",
    "nbm18z_minus_12z_in",
    "abs_nbm18z_minus_12z_in",
]

IFS_DET_FEATS = [
    "ifs_det_snow_total_in",
    "ifs_det_qpf_total_in",
    "ifs_det_t2m_mean_c",
    "mm_nbm_ifs_det_diff",
    "abs_nbm_ifs_det_diff",
    "mm_gefs_ifs_det_diff",
]


def _select_dev_cycles_for_ifs_ens(daily_dev: pd.DataFrame) -> list[pd.Timestamp]:
    """Select 48 evenly-spaced dev cycles post-2024-02-29 across WY2024, WY2025, WY2026."""
    inits = sorted(pd.to_datetime(daily_dev["init_time_utc"].unique(), utc=True))
    inits = [t for t in inits if t >= pd.Timestamp("2024-02-29", tz="UTC")]
    by_wy: dict[int, list[pd.Timestamp]] = {}
    for t in inits:
        wy = t.year + (1 if t.month >= 10 else 0)
        if wy in (2024, 2025, 2026):
            by_wy.setdefault(wy, []).append(t)
    selected: list[pd.Timestamp] = []
    # WY2024 has 20 post-Feb-29 cycles -> every 2nd (10 cycles)
    selected.extend(by_wy.get(2024, [])[::2])
    # WY2025 has 56 cycles -> every 3rd (19 cycles)
    selected.extend(by_wy.get(2025, [])[::3])
    # WY2026 has 56 cycles -> every 3rd (19 cycles)
    selected.extend(by_wy.get(2026, [])[::3])
    return sorted(selected)


def _fetch_one_cycle_ifs_ens(
    init_ts: pd.Timestamp,
    stations_df: pd.DataFrame,
    sess: requests.Session,
    *,
    fhs: tuple[int, ...] = (24, 72, 168, 264),
    n_pf: int = 20,
) -> list[dict[str, Any]]:
    """Fetch 21-member (cf + 20 pf) 12Z ECMWF IFS-ENS cumulative tp and 2t from GCS."""
    init_ymd = init_ts.strftime("%Y%m%d")
    sids = stations_df["station_id"].astype(str).tolist()
    lats = stations_df["lat"].to_numpy(dtype=np.float64)
    lons = stations_df["lon"].to_numpy(dtype=np.float64) % 360.0

    tasks = []
    for fh in fhs:
        base = (
            f"https://storage.googleapis.com/ecmwf-open-data/{init_ymd}/12z/"
            f"ifs/0p25/enfo/{init_ymd}120000-{fh}h-enfo-ef"
        )
        r = sess.get(base + ".index", timeout=25)
        if r.status_code != 200:
            continue
        recs = [json.loads(line) for line in r.text.strip().splitlines() if line.strip()]
        for param in ("tp", "2t"):
            sub = [x for x in recs if x.get("param") == param and x.get("levtype") == "sfc"]
            cf = [x for x in sub if x.get("type") == "cf"]
            pf = sorted(
                [x for x in sub if x.get("type") == "pf"],
                key=lambda x: int(x.get("number", 999)),
            )[:n_pf]
            for rec in cf + pf:
                tasks.append(
                    (fh, param, int(rec.get("number", 0)), base + ".grib2", rec["_offset"], rec["_length"])
                )

    if not tasks:
        return []

    grid_idx: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _dl(item: tuple[int, str, int, str, int, int]) -> tuple[int, str, int, np.ndarray] | None:
        fh, param, num, url, off, length = item
        for attempt in range(3):
            try:
                resp = sess.get(url, headers={"Range": f"bytes={off}-{off + length - 1}"}, timeout=30)
                resp.raise_for_status()
                g = pygrib.fromstring(resp.content)
                vals = g.values
                if "ij" not in grid_idx:
                    glats, glons = g.latlons()
                    lat0 = glats[:, 0]
                    lon0 = glons[0, :] % 360.0
                    i_idx = np.argmin(np.abs(lat0[:, None] - lats[None, :]), axis=0)
                    j_idx = np.argmin(np.abs(lon0[:, None] - lons[None, :]), axis=0)
                    grid_idx["ij"] = (i_idx, j_idx)
                ii, jj = grid_idx["ij"]
                return fh, param, num, np.asarray(vals[ii, jj], dtype=np.float32)
            except Exception:
                if attempt == 2:
                    return None
                time.sleep(0.4 * (attempt + 1))
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        results = [res for res in ex.map(_dl, tasks) if res is not None]

    rows: list[dict[str, Any]] = []
    for fh in fhs:
        w = fh // 24
        tp_list = [v for f, p, _, v in results if f == fh and p == "tp"]
        t2_list = [v for f, p, _, v in results if f == fh and p == "2t"]
        if len(tp_list) < 10 or len(t2_list) < 10:
            continue
        # ECMWF tp is cumulative 0-fh in meters -> inches
        tp_mat = np.maximum(0.0, np.stack(tp_list, axis=0).astype(np.float64)) * 39.3700787
        t2_mat = np.stack(t2_list, axis=0).astype(np.float64) - 273.15

        tp_mean = np.mean(tp_mat, axis=0)
        tp_std = np.std(tp_mat, axis=0, ddof=1)
        tp_q10, tp_q25, tp_q75, tp_q90 = np.quantile(tp_mat, [0.10, 0.25, 0.75, 0.90], axis=0)

        t2_mean = np.mean(t2_mat, axis=0)
        t2_std = np.std(t2_mat, axis=0, ddof=1)
        t2_q25, t2_q75 = np.quantile(t2_mat, [0.25, 0.75], axis=0)

        for i, sid in enumerate(sids):
            rows.append(
                {
                    "station_id": sid,
                    "init_time_utc": init_ts,
                    "window_days": int(w),
                    "ifs_ens_n_members": int(len(tp_list)),
                    "ifs_ens_tp_mean_in": float(tp_mean[i]),
                    "ifs_ens_tp_std_in": float(tp_std[i]),
                    "ifs_ens_tp_iqr_in": float(tp_q75[i] - tp_q25[i]),
                    "ifs_ens_tp_p90_p10_in": float(tp_q90[i] - tp_q10[i]),
                    "ifs_ens_t2m_mean_c": float(t2_mean[i]),
                    "ifs_ens_t2m_std_c": float(t2_std[i]),
                    "ifs_ens_t2m_iqr_c": float(t2_q75[i] - t2_q25[i]),
                }
            )
    return rows


def load_or_fetch_ifs_ens(cycles: list[pd.Timestamp]) -> pd.DataFrame:
    """Load cached IFS-ENS station features or fetch missing cycles from GCS."""
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = pd.read_parquet(CACHE_PATH) if CACHE_PATH.exists() else pd.DataFrame()
    done_inits: set[pd.Timestamp] = set()
    if not existing.empty:
        existing["init_time_utc"] = pd.to_datetime(existing["init_time_utc"], utc=True)
        done_inits = set(existing["init_time_utc"].unique())

    todo = [c for c in cycles if c not in done_inits]
    if not todo:
        print(f"[ecmwf] Loaded cached IFS-ENS: {len(existing)} rows ({len(done_inits)} cycles)", flush=True)
        return existing

    stations_df = pd.read_parquet(V3_DATA_DIR / "stations_15r.parquet")
    sess = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
    sess.mount("https://", adapter)

    all_rows: list[dict[str, Any]] = []
    t_start = time.time()
    for idx, ts in enumerate(todo, start=1):
        t0 = time.time()
        rows = _fetch_one_cycle_ifs_ens(ts, stations_df, sess)
        all_rows.extend(rows)
        if idx % 6 == 0 or idx == len(todo):
            print(
                f"[ecmwf] Fetched {idx}/{len(todo)} cycles ({ts.strftime('%Y-%m-%d')}, "
                f"{len(rows)} rows, {time.time() - t0:.1f}s; elapsed {time.time() - t_start:.0f}s)",
                flush=True,
            )
        if idx % 12 == 0 and all_rows:
            tmp = pd.concat([existing, pd.DataFrame(all_rows)], ignore_index=True)
            tmp.to_parquet(CACHE_PATH, index=False)

    out = pd.concat([existing, pd.DataFrame(all_rows)], ignore_index=True) if all_rows else existing
    if not out.empty:
        out["init_time_utc"] = pd.to_datetime(out["init_time_utc"], utc=True)
        out = out.drop_duplicates(subset=["station_id", "init_time_utc", "window_days"]).reset_index(drop=True)
        out.to_parquet(CACHE_PATH, index=False)
    print(f"[ecmwf] Saved IFS-ENS cache: {len(out)} rows ({out['init_time_utc'].nunique()} cycles)", flush=True)
    return out


def _fit_hurdle_5q(
    train_df: pd.DataFrame,
    feat_cols: list[str],
    *,
    window_days: int,
    w_res: float = 0.60,
) -> dict[str, Any]:
    """Hurdle quantile GBDT (matching v3 h4 architecture) outputting P10/P25/P50/P75/P90."""
    cols = [c for c in feat_cols if c in train_df.columns]
    X = train_df[cols].to_numpy(dtype=np.float64)
    y = train_df["obs_total_in"].to_numpy(dtype=np.float64)
    anc = np.maximum(0.0, np.nan_to_num(train_df["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
    wet_thr = 0.1 if window_days == 1 else 0.25

    clf = HistGradientBoostingClassifier(
        max_iter=180,
        max_depth=4,
        min_samples_leaf=35,
        learning_rate=0.05,
        l2_regularization=8.0,
        random_state=42,
    )
    clf.fit(X, (y >= wet_thr).astype(int))

    wet = y >= wet_thr
    Xw, yw, rw = X[wet], y[wet], y[wet] - anc[wet]
    raw_q, res_q = {}, {}
    for q in _Q_GRID:
        mr = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=160,
            max_depth=4,
            min_samples_leaf=25,
            learning_rate=0.05,
            l2_regularization=8.0,
            random_state=42,
        )
        mr.fit(Xw, yw)
        raw_q[q] = mr
        ms = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=160,
            max_depth=4,
            min_samples_leaf=25,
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


def _predict_hurdle_5q(bundle: dict[str, Any], eval_df: pd.DataFrame) -> pd.DataFrame:
    cols = bundle["feat_cols"]
    X = eval_df[cols].to_numpy(dtype=np.float64)
    anc = np.maximum(0.0, np.nan_to_num(eval_df["nbm_total_in"].to_numpy(dtype=np.float64), nan=0.0))
    wet_thr = float(bundle["wet_thr"])
    w_res = float(bundle["w_res"])

    pw = bundle["clf"].predict_proba(X)[:, 1]
    raw_q = {q: np.maximum(wet_thr, m.predict(X)) for q, m in bundle["raw_q"].items()}
    res_q = {q: np.maximum(wet_thr, anc + m.predict(X)) for q, m in bundle["res_q"].items()}

    out_q: dict[float, np.ndarray] = {}
    for q in _Q5:
        rq = np.where(pw < (1.0 - q), 0.0, _hurdle_inv_cdf(pw, raw_q, q))
        sq = np.where(pw < (1.0 - q), 0.0, _hurdle_inv_cdf(pw, res_q, q))
        out_q[q] = np.maximum(0.0, w_res * sq + (1.0 - w_res) * rq)

    # Enforce strict quantile monotonicity 0 <= P10 <= P25 <= P50 <= P75 <= P90
    p10 = out_q[0.10]
    p25 = np.maximum(p10, out_q[0.25])
    p50 = np.maximum(p25, out_q[0.50])
    p75 = np.maximum(p50, out_q[0.75])
    p90 = np.maximum(p75, out_q[0.90])
    pt = 0.25 * p10 + 0.50 * p50 + 0.25 * p90

    return pd.DataFrame(
        {
            "station_id": eval_df["station_id"].to_numpy(),
            "init_time_utc": eval_df["init_time_utc"].to_numpy(),
            "valid_end_utc": eval_df["valid_end_utc"].to_numpy(),
            "region": eval_df["region"].to_numpy(),
            "water_year": eval_df["water_year"].to_numpy(),
            "window_days": int(bundle["window_days"]),
            "obs_total_in": eval_df["obs_total_in"].to_numpy(dtype=np.float64),
            "snow_in": pt,
            "snow_p10_in": p10,
            "snow_p25_in": p25,
            "snow_p50_in": p50,
            "snow_p75_in": p75,
            "snow_p90_in": p90,
        }
    )


def _enforce_5q_window_monotonicity(pred_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Enforce 1d <= 3d <= 7d <= 11d across all 5 quantiles and return (df, n_violations_after)."""
    df = pred_df.sort_values(["station_id", "init_time_utc", "window_days"]).copy()
    qcols = ["snow_p10_in", "snow_p25_in", "snow_p50_in", "snow_p75_in", "snow_p90_in", "snow_in"]
    gkeys = ["station_id", "init_time_utc"]
    for c in qcols:
        df[c] = df.groupby(gkeys, sort=False)[c].cummax()
    # Re-enforce quantile ordering after window cummax
    df["snow_p25_in"] = np.maximum(df["snow_p10_in"], df["snow_p25_in"])
    df["snow_p50_in"] = np.maximum(df["snow_p25_in"], df["snow_p50_in"])
    df["snow_p75_in"] = np.maximum(df["snow_p50_in"], df["snow_p75_in"])
    df["snow_p90_in"] = np.maximum(df["snow_p75_in"], df["snow_p90_in"])
    df["snow_in"] = 0.25 * df["snow_p10_in"] + 0.50 * df["snow_p50_in"] + 0.25 * df["snow_p90_in"]

    # Verify 0 violations
    viols = 0
    for c in ("snow_p10_in", "snow_p25_in", "snow_p50_in", "snow_p75_in", "snow_p90_in"):
        diffs = df.groupby(gkeys, sort=False)[c].diff()
        viols += int((diffs < -1e-9).sum())
    viols += int((df["snow_p10_in"] > df["snow_p25_in"] + 1e-9).sum())
    viols += int((df["snow_p25_in"] > df["snow_p50_in"] + 1e-9).sum())
    viols += int((df["snow_p50_in"] > df["snow_p75_in"] + 1e-9).sum())
    viols += int((df["snow_p75_in"] > df["snow_p90_in"] + 1e-9).sum())
    return df.reset_index(drop=True), viols


def _winkler_array(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    return (hi - lo) + (2.0 / alpha) * np.maximum(0.0, lo - y) + (2.0 / alpha) * np.maximum(0.0, y - hi)


def _crps_5q_array(df: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    """5-quantile CRPS approximation: 2 * mean(pinball_loss) across {0.10, 0.25, 0.50, 0.75, 0.90}."""
    tot = np.zeros_like(y, dtype=np.float64)
    for q, col in (
        (0.10, "snow_p10_in"),
        (0.25, "snow_p25_in"),
        (0.50, "snow_p50_in"),
        (0.75, "snow_p75_in"),
        (0.90, "snow_p90_in"),
    ):
        err = y - df[col].to_numpy(dtype=np.float64)
        tot += np.maximum(q * err, (q - 1.0) * err)
    return 2.0 * (tot / 5.0)


def _fit_cqr_scales(oof_tr: pd.DataFrame) -> tuple[float, float]:
    """Fit multiplicative CQR scale factors (k80, k50) strictly on inner-OOF training snow days."""
    y = oof_tr["obs_total_in"].to_numpy(dtype=np.float64)
    sd = y >= 1.0
    if sd.sum() < 20:
        return 1.0, 1.0
    ys = y[sd]
    p10 = oof_tr["snow_p10_in"].to_numpy(dtype=np.float64)[sd]
    p25 = oof_tr["snow_p25_in"].to_numpy(dtype=np.float64)[sd]
    p50 = oof_tr["snow_p50_in"].to_numpy(dtype=np.float64)[sd]
    p75 = oof_tr["snow_p75_in"].to_numpy(dtype=np.float64)[sd]
    p90 = oof_tr["snow_p90_in"].to_numpy(dtype=np.float64)[sd]

    def _solve_k(lo: np.ndarray, hi: np.ndarray, target: float) -> float:
        d_lo = np.maximum(0.25, p50 - lo)
        d_hi = np.maximum(0.25, hi - p50)
        # Normalized conformity score: smallest k such that y in [max(0, p50 - k*d_lo), p50 + k*d_hi]
        s_lo = np.where(ys < p50, (p50 - ys) / d_lo, 0.0)
        s_hi = np.where(ys > p50, (ys - p50) / d_hi, 0.0)
        scores = np.maximum(s_lo, s_hi)
        # Finite-sample conformal quantile
        n = len(scores)
        q_lvl = min(1.0, math.ceil((n + 1) * target) / n)
        return float(np.clip(np.quantile(scores, q_lvl), 0.70, 2.50))

    return _solve_k(p10, p90, 0.80), _solve_k(p25, p75, 0.50)


def _apply_cqr_scales(pred_df: pd.DataFrame, k80: float, k50: float) -> pd.DataFrame:
    out = pred_df.copy()
    p50 = out["snow_p50_in"].to_numpy(dtype=np.float64)
    p10 = out["snow_p10_in"].to_numpy(dtype=np.float64)
    p25 = out["snow_p25_in"].to_numpy(dtype=np.float64)
    p75 = out["snow_p75_in"].to_numpy(dtype=np.float64)
    p90 = out["snow_p90_in"].to_numpy(dtype=np.float64)

    # Only scale rows with non-zero forecast signal (keep dry 0/0/0 rows clean)
    active = (p90 > 1e-6) | (p50 > 1e-6)
    p10_new = np.where(active, np.maximum(0.0, p50 - k80 * np.maximum(0.25, p50 - p10)), 0.0)
    p90_new = np.where(active, p50 + k80 * np.maximum(0.25, p90 - p50), 0.0)
    p25_new = np.where(active, np.maximum(0.0, p50 - k50 * np.maximum(0.25, p50 - p25)), 0.0)
    p75_new = np.where(active, p50 + k50 * np.maximum(0.25, p75 - p50), 0.0)

    # Enforce 0 <= P10 <= P25 <= P50 <= P75 <= P90
    p10_new = np.maximum(0.0, np.minimum(p10_new, p50))
    p25_new = np.clip(p25_new, p10_new, p50)
    p75_new = np.maximum(p50, p75_new)
    p90_new = np.maximum(p75_new, p90_new)

    out["snow_p10_in"] = p10_new
    out["snow_p25_in"] = p25_new
    out["snow_p75_in"] = p75_new
    out["snow_p90_in"] = p90_new
    out["snow_in"] = 0.25 * p10_new + 0.50 * p50 + 0.25 * p90_new
    return out


def _run_loowo_oof(
    win_frames: dict[int, pd.DataFrame],
    feat_cols: list[str],
    model_name: str,
) -> tuple[pd.DataFrame, int]:
    """Leave-one-water-year-out OOF CV with strictly leak-free inner-OOF CQR calibration."""
    preds_all: list[pd.DataFrame] = []
    for w in WINDOWS_DAYS:
        dfw = win_frames[w]
        assert (dfw["split"] == "dev").all(), "Non-dev row leaked into OOF!"
        assert (dfw["water_year"] != 2023).all(), "WY2023 leaked into OOF!"
        wys = sorted(dfw["water_year"].unique().tolist())
        for wy in wys:
            tr = dfw[dfw["water_year"] != wy]
            va = dfw[dfw["water_year"] == wy]
            if tr.empty or va.empty:
                continue
            # Inner leave-one-winter-out on training winters ONLY to fit CQR scales
            tr_wys = sorted(tr["water_year"].unique().tolist())
            inner_preds = []
            for iwy in tr_wys:
                itr = tr[tr["water_year"] != iwy]
                iva = tr[tr["water_year"] == iwy]
                if itr.empty or iva.empty:
                    continue
                ib = _fit_hurdle_5q(itr, feat_cols, window_days=w)
                inner_preds.append(_predict_hurdle_5q(ib, iva))
            if inner_preds:
                k80, k50 = _fit_cqr_scales(pd.concat(inner_preds, ignore_index=True))
            else:
                k80, k50 = 1.0, 1.0
            bundle = _fit_hurdle_5q(tr, feat_cols, window_days=w)
            va_pred = _apply_cqr_scales(_predict_hurdle_5q(bundle, va), k80, k50)
            preds_all.append(va_pred)
    raw = pd.concat(preds_all, ignore_index=True)
    clean, viols = _enforce_5q_window_monotonicity(raw)
    clean["model"] = model_name
    return clean, viols


def _score_experiment(
    experiment_name: str,
    preds_by_model: dict[str, tuple[pd.DataFrame, int]],
    ready_utc_map: dict[str, str],
    ref_model: str,
    nbm18z_model: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ref_df_all = preds_by_model[ref_model][0]
    n18_df_all = preds_by_model[nbm18z_model][0]
    for model_name, (mdf_all, viols) in preds_by_model.items():
        for w in WINDOWS_DAYS:
            mdf = mdf_all[mdf_all["window_days"] == w].sort_values(["station_id", "init_time_utc"]).reset_index(drop=True)
            rdf = ref_df_all[ref_df_all["window_days"] == w].sort_values(["station_id", "init_time_utc"]).reset_index(drop=True)
            n18 = n18_df_all[n18_df_all["window_days"] == w].sort_values(["station_id", "init_time_utc"]).reset_index(drop=True)
            assert len(mdf) == len(rdf) == len(n18), f"Pair mismatch {model_name} vs {ref_model} w={w}"
            assert (mdf["station_id"].to_numpy() == rdf["station_id"].to_numpy()).all()
            assert (mdf["init_time_utc"].to_numpy() == rdf["init_time_utc"].to_numpy()).all()

            y = mdf["obs_total_in"].to_numpy(dtype=np.float64)
            p10 = mdf["snow_p10_in"].to_numpy(dtype=np.float64)
            p25 = mdf["snow_p25_in"].to_numpy(dtype=np.float64)
            p50 = mdf["snow_p50_in"].to_numpy(dtype=np.float64)
            p75 = mdf["snow_p75_in"].to_numpy(dtype=np.float64)
            p90 = mdf["snow_p90_in"].to_numpy(dtype=np.float64)

            sd = y >= 1.0
            s6 = y >= 6.0
            s20 = y >= 20.0

            w80_arr = _winkler_array(p10, p90, y, 0.20)
            w50_arr = _winkler_array(p25, p75, y, 0.50)
            c5_arr = _crps_5q_array(mdf, y)
            c3_arr = _compute_crps_array(mdf.assign(obs_snow_in=y))

            w80_ref = _winkler_array(
                rdf["snow_p10_in"].to_numpy(dtype=np.float64),
                rdf["snow_p90_in"].to_numpy(dtype=np.float64),
                y,
                0.20,
            )
            c5_ref = _crps_5q_array(rdf, y)
            w80_n18 = _winkler_array(
                n18["snow_p10_in"].to_numpy(dtype=np.float64),
                n18["snow_p90_in"].to_numpy(dtype=np.float64),
                y,
                0.20,
            )
            c5_n18 = _crps_5q_array(n18, y)

            ve = mdf["valid_end_utc"]
            w80_sk, w80_lo, w80_hi, n_blk = storm_block_skill_ci(w80_arr, w80_ref, ve, n_boot=1000)
            c5_sk, c5_lo, c5_hi, _ = storm_block_skill_ci(c5_arr, c5_ref, ve, n_boot=1000)
            w80_sk18, w80_lo18, w80_hi18, _ = storm_block_skill_ci(w80_arr, w80_n18, ve, n_boot=1000)
            c5_sk18, c5_lo18, c5_hi18, _ = storm_block_skill_ci(c5_arr, c5_n18, ve, n_boot=1000)

            rows.append(
                {
                    "experiment": experiment_name,
                    "model": model_name,
                    "ready_utc": ready_utc_map[model_name],
                    "window_days": int(w),
                    "n_pairs": int(len(y)),
                    "n_stations": int(mdf["station_id"].nunique()),
                    "n_cycles": int(mdf["init_time_utc"].nunique()),
                    "n_snow_days": int(sd.sum()),
                    "n_6in_plus": int(s6.sum()),
                    "n_20in_plus": int(s20.sum()),
                    "n_blocks": int(n_blk),
                    "width80_snow_in": round(float(np.mean((p90 - p10)[sd])), 4) if sd.any() else np.nan,
                    "width80_6in_in": round(float(np.mean((p90 - p10)[s6])), 4) if s6.any() else np.nan,
                    "width80_20in_in": round(float(np.mean((p90 - p10)[s20])), 4) if s20.any() else np.nan,
                    "width50_snow_in": round(float(np.mean((p75 - p25)[sd])), 4) if sd.any() else np.nan,
                    "width50_6in_in": round(float(np.mean((p75 - p25)[s6])), 4) if s6.any() else np.nan,
                    "width50_20in_in": round(float(np.mean((p75 - p25)[s20])), 4) if s20.any() else np.nan,
                    "cov80_all": round(float(np.mean((y >= p10) & (y <= p90))), 4),
                    "cov80_snow": round(float(np.mean((y[sd] >= p10[sd]) & (y[sd] <= p90[sd]))), 4) if sd.any() else np.nan,
                    "cov80_6in": round(float(np.mean((y[s6] >= p10[s6]) & (y[s6] <= p90[s6]))), 4) if s6.any() else np.nan,
                    "cov50_all": round(float(np.mean((y >= p25) & (y <= p75))), 4),
                    "cov50_snow": round(float(np.mean((y[sd] >= p25[sd]) & (y[sd] <= p75[sd]))), 4) if sd.any() else np.nan,
                    "cov50_6in": round(float(np.mean((y[s6] >= p25[s6]) & (y[s6] <= p75[s6]))), 4) if s6.any() else np.nan,
                    "winkler80_in": round(float(np.mean(w80_arr)), 4),
                    "winkler50_in": round(float(np.mean(w50_arr)), 4),
                    "crps5q_in": round(float(np.mean(c5_arr)), 4),
                    "crps3q_in": round(float(np.mean(c3_arr)), 4),
                    "p50_mae_in": round(float(np.mean(np.abs(p50 - y))), 4),
                    "winkler80_skill_vs_ref": round(float(w80_sk), 4) if math.isfinite(w80_sk) else np.nan,
                    "winkler80_ci_lo": round(float(w80_lo), 4) if math.isfinite(w80_lo) else np.nan,
                    "winkler80_ci_hi": round(float(w80_hi), 4) if math.isfinite(w80_hi) else np.nan,
                    "crps5q_skill_vs_ref": round(float(c5_sk), 4) if math.isfinite(c5_sk) else np.nan,
                    "crps5q_ci_lo": round(float(c5_lo), 4) if math.isfinite(c5_lo) else np.nan,
                    "crps5q_ci_hi": round(float(c5_hi), 4) if math.isfinite(c5_hi) else np.nan,
                    "winkler80_skill_vs_nbm18z": round(float(w80_sk18), 4) if math.isfinite(w80_sk18) else np.nan,
                    "winkler80_ci18_lo": round(float(w80_lo18), 4) if math.isfinite(w80_lo18) else np.nan,
                    "winkler80_ci18_hi": round(float(w80_hi18), 4) if math.isfinite(w80_hi18) else np.nan,
                    "crps5q_skill_vs_nbm18z": round(float(c5_sk18), 4) if math.isfinite(c5_sk18) else np.nan,
                    "crps5q_ci18_lo": round(float(c5_lo18), 4) if math.isfinite(c5_lo18) else np.nan,
                    "crps5q_ci18_hi": round(float(c5_hi18), 4) if math.isfinite(c5_hi18) else np.nan,
                    "mono_violations": int(viols),
                }
            )
    return rows


def _build_nbm18z_windows() -> pd.DataFrame:
    df = pd.read_parquet(V3_DATA_DIR / "nbm18z_daily_15r.parquet")
    df["init_time_utc"] = pd.to_datetime(df["init_time_utc"], utc=True)
    df["lead_hours"] = df["lead_hours"].astype(int)
    out = []
    for w in WINDOWS_DAYS:
        sub = df[df["lead_hours"] <= 24 * w]
        g = (
            sub.groupby(["station_id", "init_time_utc"], sort=False)
            .agg(nbm18z_total_in=("nbm18z_snow_in", "sum"), _n=("lead_hours", "count"))
            .reset_index()
        )
        g = g[g["_n"] == w].drop(columns=["_n"])
        g["window_days"] = int(w)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def _build_ifs_det_windows() -> pd.DataFrame:
    parts = [
        pd.read_parquet(BACKTEST_DATA_DIR / "forecasts/ifs.parquet"),
        pd.read_parquet(BACKTEST_DATA_DIR / "forecasts_batch1/ifs.parquet"),
    ]
    df = pd.concat(parts, ignore_index=True)
    df["init_time_utc"] = pd.to_datetime(df["init_time_utc"], utc=True)
    df["lead_hours"] = df["lead_hours"].astype(int)
    df = df.drop_duplicates(subset=["station_id", "init_time_utc", "lead_hours"])
    out = []
    for w in WINDOWS_DAYS:
        sub = df[df["lead_hours"] <= 24 * w]
        g = (
            sub.groupby(["station_id", "init_time_utc"], sort=False)
            .agg(
                ifs_det_snow_total_in=("snow_in", "sum"),
                ifs_det_qpf_total_in=("qpf_in", "sum"),
                ifs_det_t2m_mean_c=("t2m_c", "mean"),
                _n=("lead_hours", "count"),
            )
            .reset_index()
        )
        g = g[g["_n"] == w].drop(columns=["_n"])
        g["window_days"] = int(w)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def main() -> None:
    print("[ecmwf] Building v3 stage4 daily features...", flush=True)
    daily = build_stage4_daily()
    # Immediately drop WY2023 so sealed winter can never enter any code path
    daily = daily[daily["water_year"].isin([2024, 2025, 2026])].copy()

    win_dev: dict[int, pd.DataFrame] = {}
    for w in WINDOWS_DAYS:
        fw = build_stage4_windows(daily, w)
        fw = fw[(fw["split"] == "dev") & (fw["water_year"].isin([2024, 2025, 2026]))].copy()
        fw["climate_group_id"] = fw["climate_group"].map(_GRP_ID).fillna(0.0)
        fw["region_id"] = fw["region"].map(_REG_ID).fillna(0.0)
        win_dev[w] = fw.reset_index(drop=True)

    # Merge 18Z NBM onto dev windows
    nbm18z_w = _build_nbm18z_windows()
    for w in WINDOWS_DAYS:
        m = win_dev[w].merge(
            nbm18z_w[nbm18z_w["window_days"] == w].drop(columns=["window_days"]),
            on=["station_id", "init_time_utc"],
            how="left",
        )
        m["nbm18z_minus_12z_in"] = m["nbm18z_total_in"] - m["nbm_total_in"]
        m["abs_nbm18z_minus_12z_in"] = np.abs(m["nbm18z_minus_12z_in"])
        win_dev[w] = m

    # === EXPERIMENT 1: Real 12Z ECMWF IFS-ENS Spread (48 dev cycles x 191 dev stations) ===
    cycles = _select_dev_cycles_for_ifs_ens(daily)
    print(f"[ecmwf] Selected {len(cycles)} dev cycles across WY2024-WY2026 for IFS-ENS fetch", flush=True)
    ifs_ens = load_or_fetch_ifs_ens(cycles)

    # Build aligned 4-window dev frame where ALL 4 windows exist for each (station_id, init_time_utc)
    ens_win: dict[int, pd.DataFrame] = {}
    common_keys = None
    for w in WINDOWS_DAYS:
        sub_ens = ifs_ens[ifs_ens["window_days"] == w].drop(columns=["window_days"])
        m = win_dev[w].merge(sub_ens, on=["station_id", "init_time_utc"], how="inner")
        m = m[m["nbm18z_total_in"].notna()].copy()
        # Snow-scaled spread proxy using NBM snow-to-precip ratio (strictly forecast-time, zero obs)
        slr_eff = np.clip(
            m["nbm_total_in"].to_numpy(dtype=np.float64)
            / np.maximum(0.05, m["nbm_qpf_total_in"].to_numpy(dtype=np.float64)),
            0.0,
            25.0,
        )
        m["ifs_ens_snow_proxy_mean_in"] = m["ifs_ens_tp_mean_in"] * slr_eff
        m["ifs_ens_snow_proxy_std_in"] = m["ifs_ens_tp_std_in"] * slr_eff
        m["ifs_ens_snow_proxy_p90_p10_in"] = m["ifs_ens_tp_p90_p10_in"] * slr_eff
        m["ifs_ens_rel_spr"] = m["ifs_ens_tp_std_in"] / np.maximum(0.05 * math.sqrt(w), m["ifs_ens_tp_mean_in"])
        m["mm_nbm_ifs_qpf_diff"] = m["nbm_qpf_total_in"] - m["ifs_ens_tp_mean_in"]
        m["mm_gefs_ifs_qpf_diff"] = m["gefs_avg_qpf_total_in"] - m["ifs_ens_tp_mean_in"]
        qmat = m[["nbm_qpf_total_in", "gfs_qpf_total_in", "gefs_avg_qpf_total_in", "ifs_ens_tp_mean_in"]].to_numpy(
            dtype=np.float64
        )
        with np.errstate(all="ignore"):
            m["mm_qpf_std_with_ifs"] = np.nan_to_num(np.nanstd(qmat, axis=1), nan=0.0)
        ens_win[w] = m
        keys = set(zip(m["station_id"], m["init_time_utc"]))
        common_keys = keys if common_keys is None else (common_keys & keys)

    # Restrict to exact (station_id, init_time_utc) pairs present in all 4 windows for strict 1d<=3d<=7d<=11d check
    assert common_keys, "No overlapping IFS-ENS dev pairs!"
    for w in WINDOWS_DAYS:
        dfw = ens_win[w]
        mask = [k in common_keys for k in zip(dfw["station_id"], dfw["init_time_utc"])]
        ens_win[w] = dfw.loc[mask].reset_index(drop=True)
    print(
        f"[ecmwf] Exp1 (IFS-ENS) aligned dev pairs per window: {len(ens_win[1])} "
        f"(stations={ens_win[1]['station_id'].nunique()}, cycles={ens_win[1]['init_time_utc'].nunique()})",
        flush=True,
    )

    exp1_models = {
        "m1_nbm12z_gefs": BASE_FEATS,
        "m2_nbm12z_gefs_ecmwf_ens": BASE_FEATS + ECMWF_ENS_FEATS,
        "m3_nbm18z_gefs": BASE_FEATS + NBM18Z_FEATS,
        "m4_nbm18z_gefs_ecmwf_ens": BASE_FEATS + NBM18Z_FEATS + ECMWF_ENS_FEATS,
    }
    exp1_ready = {
        "m1_nbm12z_gefs": "17:10 UTC",
        "m2_nbm12z_gefs_ecmwf_ens": "20:30 UTC",
        "m3_nbm18z_gefs": "19:10 UTC",
        "m4_nbm18z_gefs_ecmwf_ens": "20:30 UTC",
    }
    exp1_preds = {name: _run_loowo_oof(ens_win, cols, name) for name, cols in exp1_models.items()}
    rows = _score_experiment(
        "exp1_ifs_ens_191st_48cyc",
        exp1_preds,
        exp1_ready,
        ref_model="m1_nbm12z_gefs",
        nbm18z_model="m3_nbm18z_gefs",
    )

    # === EXPERIMENT 2: Local Deterministic 12Z IFS (43 dev stations x 75 cycles) ===
    ifs_det_w = _build_ifs_det_windows()
    det_win: dict[int, pd.DataFrame] = {}
    det_keys = None
    for w in WINDOWS_DAYS:
        sub_det = ifs_det_w[ifs_det_w["window_days"] == w].drop(columns=["window_days"])
        m = win_dev[w].merge(sub_det, on=["station_id", "init_time_utc"], how="inner")
        m = m[m["nbm18z_total_in"].notna()].copy()
        m["mm_nbm_ifs_det_diff"] = m["nbm_total_in"] - m["ifs_det_snow_total_in"]
        m["abs_nbm_ifs_det_diff"] = np.abs(m["mm_nbm_ifs_det_diff"])
        m["mm_gefs_ifs_det_diff"] = m["gefs_avg_snow10_total_in"] - m["ifs_det_snow_total_in"]
        det_win[w] = m
        keys = set(zip(m["station_id"], m["init_time_utc"]))
        det_keys = keys if det_keys is None else (det_keys & keys)

    for w in WINDOWS_DAYS:
        dfw = det_win[w]
        mask = [k in det_keys for k in zip(dfw["station_id"], dfw["init_time_utc"])]
        det_win[w] = dfw.loc[mask].reset_index(drop=True)
    print(
        f"[ecmwf] Exp2 (local IFS det) aligned dev pairs per window: {len(det_win[1])} "
        f"(stations={det_win[1]['station_id'].nunique()}, cycles={det_win[1]['init_time_utc'].nunique()})",
        flush=True,
    )

    exp2_models = {
        "d1_nbm12z_gefs": BASE_FEATS,
        "d2_nbm12z_gefs_ifs_det": BASE_FEATS + IFS_DET_FEATS,
        "d3_nbm18z_gefs": BASE_FEATS + NBM18Z_FEATS,
        "d4_nbm18z_gefs_ifs_det": BASE_FEATS + NBM18Z_FEATS + IFS_DET_FEATS,
    }
    exp2_ready = {
        "d1_nbm12z_gefs": "17:10 UTC",
        "d2_nbm12z_gefs_ifs_det": "20:30 UTC",
        "d3_nbm18z_gefs": "19:10 UTC",
        "d4_nbm18z_gefs_ifs_det": "20:30 UTC",
    }
    exp2_preds = {name: _run_loowo_oof(det_win, cols, name) for name, cols in exp2_models.items()}
    rows.extend(
        _score_experiment(
            "exp2_ifs_det_43st_75cyc",
            exp2_preds,
            exp2_ready,
            ref_model="d1_nbm12z_gefs",
            nbm18z_model="d3_nbm18z_gefs",
        )
    )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_CSV, index=False)
    print(f"\n[ecmwf] Saved {len(res_df)} rows to {OUT_CSV}\n", flush=True)
    cols_show = [
        "experiment", "model", "ready_utc", "window_days", "n_pairs",
        "width80_snow_in", "cov80_snow", "width50_snow_in", "cov50_snow",
        "winkler80_in", "winkler80_skill_vs_ref", "winkler80_ci_lo", "winkler80_ci_hi",
        "crps5q_in", "crps5q_skill_vs_ref", "crps5q_ci_lo", "crps5q_ci_hi", "mono_violations",
    ]
    print(res_df[cols_show].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
