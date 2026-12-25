"""Read-only split evaluation of frozen_model_v3 and Stage 3 vs live ranges.py.

Compares against the CURRENT live forecast in `snowfall/conus/ranges.py` on
`origin/main` (NOT the old `site_current`), calling `region_weights`,
`main_share`, `cumulative_range`, and `resorts._below_snow_level` directly.

Separates `sealed_test` into:
  1. Unseen winter (WY2023, all unused stations) -> reports/sealed_unseen_winter_wy2023.csv
  2. New stations during training winters (WY2024-WY2026, 49 sealed stations)
     -> reports/sealed_new_stations_wy24_26.csv

Never modifies frozen_model_v3.joblib or its manifest. Does zero tuning on 2022-23.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from snowfall.conus.ranges import cumulative_range, main_share, region_weights
from snowfall.conus.resorts import _below_snow_level
from snowfall.nationwide import load_na_resorts
from snowfall.v3.features_v3 import build_stage4_daily, build_stage4_windows
from snowfall.v3.freeze_v3 import FROZEN_V3_JOBLIB
from snowfall.v3.honest_range import apply_honest_range_table
from snowfall.v3.metrics_v3 import (
    WINDOWS_DAYS,
    assert_monotonic_windows,
    enforce_window_monotonicity,
    region_verdict,
    score_region_window,
)
from snowfall.v3.model_v3 import (
    REGION_ORDER,
    _add_cat_ids,
    _blend_preds,
    _predict_emos_group,
    _predict_hurdle_gbdt,
)
from snowfall.v3.paths import REPORTS_DIR, V3_DATA_DIR, ensure_dirs
from snowfall.v3.splits_v3 import SPLITS_V3_JSON


def build_live_ranges_windows(
    daily_df: pd.DataFrame,
    stations_df: pd.DataFrame,
) -> dict[int, pd.DataFrame]:
    """Replay origin/main's live forecast (`conus/ranges.py` + `conus/resorts.py` mid-mountain)."""
    resorts = load_na_resorts()
    st_sub = stations_df[["station_id", "lat", "lon", "elevation_ft"]].drop_duplicates("station_id")
    weights_all = region_weights(st_sub["lat"].to_numpy(), st_sub["lon"].to_numpy(), resorts)
    share_all = main_share(weights_all)
    w_by_sid = {str(s): weights_all[i] for i, s in enumerate(st_sub["station_id"].astype(str))}
    sh_by_sid = {str(s): float(share_all[i]) for i, s in enumerate(st_sub["station_id"].astype(str))}

    d = daily_df.sort_values(["init_time_utc", "station_id", "lead_hours"]).copy()
    d["_sid"] = d["station_id"].astype(str)
    lead_hours = [24 * day for day in range(1, 12)]
    out_rows: dict[int, list[dict]] = {w: [] for w in WINDOWS_DAYS}

    for init_ts, grp in d.groupby("init_time_utc", sort=False):
        # Keep only stations with all 11 leads for clean vectorized cumulative_range call
        # (and handle shorter prefixes 1d/3d/7d cleanly as well)
        for max_w in (11,):
            pass
        # Group by station count of consecutive leads from 24
        piv_main = grp.pivot(index="_sid", columns="lead_hours", values="nbm_snow_in")
        piv_p50 = grp.pivot(index="_sid", columns="lead_hours", values="nbm_p50_in") if "nbm_p50_in" in grp else piv_main
        piv_sl = grp.pivot(index="_sid", columns="lead_hours", values="nbm_snow_level_ft") if "nbm_snow_level_ft" in grp else None
        piv_el = grp.groupby("_sid", sort=False)["elevation_ft"].first()

        present_leads = [lh for lh in lead_hours if lh in piv_main.columns]
        if not present_leads:
            continue
        sids = piv_main.index.tolist()
        mat_main = np.maximum(0.0, np.nan_to_num(piv_main[present_leads].to_numpy(dtype=np.float64), nan=0.0)).T
        mat_p50_raw = piv_p50.reindex(columns=present_leads).to_numpy(dtype=np.float64).T
        lh_arr = np.asarray(present_leads, dtype=np.int64)[:, None]
        # Native median used on f024-f048 when finite; main number otherwise (matches nbm_ingest.py)
        mat_p50 = np.where((lh_arr <= 48) & np.isfinite(mat_p50_raw), np.maximum(0.0, mat_p50_raw), mat_main)
        if piv_sl is not None:
            mat_sl = piv_sl.reindex(columns=present_leads).to_numpy(dtype=np.float64).T
        else:
            mat_sl = np.full_like(mat_main, np.nan)
        elev = piv_el.reindex(sids).to_numpy(dtype=np.float64)[None, :]
        below = _below_snow_level(elev, mat_sl).astype(np.float64)

        w_mat = np.vstack([w_by_sid[s] for s in sids])
        sh_vec = np.array([sh_by_sid[s] for s in sids], dtype=np.float64)[None, :]
        step = mat_p50 * below * (1.0 - sh_vec) + mat_main * sh_vec
        expected = np.cumsum(step, axis=0, dtype=np.float64)
        main_cum = np.cumsum(mat_main, axis=0, dtype=np.float64)
        low, high = cumulative_range(present_leads, main_cum, expected, w_mat)

        # Availability mask: only emit complete w-day windows (matching aggregate_window_features)
        avail = piv_main[present_leads].notna().to_numpy()
        lead_pos = {lh: i for i, lh in enumerate(present_leads)}
        for w in WINDOWS_DAYS:
            req_leads = [24 * day for day in range(1, w + 1)]
            if not all(rl in lead_pos for rl in req_leads):
                continue
            idxs = [lead_pos[rl] for rl in req_leads]
            ok_st = avail[:, idxs].all(axis=1)
            t_end = idxs[-1]
            for j in np.flatnonzero(ok_st):
                out_rows[w].append(
                    {
                        "station_id": sids[j],
                        "init_time_utc": init_ts,
                        "live_snow_in": float(expected[t_end, j]),
                        "live_p10_in": float(low[t_end, j]),
                        "live_p50_in": float(expected[t_end, j]),
                        "live_p90_in": float(high[t_end, j]),
                    }
                )

    return {w: pd.DataFrame(rows) for w, rows in out_rows.items()}


def _predict_frozen_all_windows(
    wdfs: dict[int, pd.DataFrame],
    payload: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    routing = payload["routing"]
    s3_tables = payload["s3_tables"]
    ml_bundles = payload["ml_bundles"]

    s3_parts = []
    v3_parts = []
    for w in WINDOWS_DAYS:
        df = wdfs[w]
        s3_p = apply_honest_range_table(s3_tables[w], df)
        v3_p = s3_p.copy()
        for rg in sorted(df["region"].astype(str).unique()):
            target = routing.get(rg, "s3_eb_rel_k60")
            if target == "s3_eb_rel_k60":
                continue
            mask = (df["region"].astype(str) == rg).to_numpy()
            if not np.any(mask):
                continue
            sub = df.loc[mask].reset_index(drop=True)
            if target in ml_bundles and w in ml_bundles[target]:
                b = ml_bundles[target][w]
                mp = _predict_emos_group(b, sub) if b.get("kind") == "emos_gefs" else _predict_hurdle_gbdt(b, sub)
            elif target == "h6_blend_tree_emos_s3":
                p_h4 = _predict_hurdle_gbdt(ml_bundles["h4_nbm_hrrr_gfs_gefs"][w], sub)
                p_em = _predict_emos_group(ml_bundles["h5_emos_gefs"][w], sub)
                p_s3 = s3_p.loc[mask].reset_index(drop=True)
                mp = _blend_preds([p_h4, p_em, p_s3], [0.55, 0.20, 0.25])
            else:
                raise KeyError(f"Unsupported model in frozen bundle: {target}")
            for col in ("snow_in", "snow_p10_in", "snow_p50_in", "snow_p90_in"):
                v3_p.loc[mask, col] = mp[col].to_numpy(dtype=np.float64)
        s3_parts.append(s3_p)
        v3_parts.append(v3_p)

    s3_all = enforce_window_monotonicity(pd.concat(s3_parts, ignore_index=True))
    v3_all = enforce_window_monotonicity(pd.concat(v3_parts, ignore_index=True))
    assert_monotonic_windows(s3_all)
    assert_monotonic_windows(v3_all)
    return s3_all, v3_all


def _score_slice(
    wdfs: dict[int, pd.DataFrame],
    s3_all: pd.DataFrame,
    v3_all: pd.DataFrame,
    routing: dict[str, str],
    *,
    mask_fn,
    slice_label: str,
    out_csv_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    verdict_rows = []
    for rg in REGION_ORDER:
        v3_recs = []
        s3_recs = []
        for w in WINDOWS_DAYS:
            df = wdfs[w]
            m = ((df["region"].astype(str) == rg) & mask_fn(df)).to_numpy()
            if not np.any(m):
                continue
            sub = df.loc[m].reset_index(drop=True)
            ps = s3_all[s3_all["window_days"] == w].reset_index(drop=True).loc[m].reset_index(drop=True)
            pv = v3_all[v3_all["window_days"] == w].reset_index(drop=True).loc[m].reset_index(drop=True)
            lr = sub[["live_snow_in", "live_p10_in", "live_p50_in", "live_p90_in"]].rename(
                columns={"live_snow_in": "snow_in", "live_p10_in": "snow_p10_in", "live_p50_in": "snow_p50_in", "live_p90_in": "snow_p90_in"}
            )
            nb = pd.DataFrame({"snow_in": sub["nbm_total_in"], "snow_p10_in": np.nan, "snow_p50_in": np.nan, "snow_p90_in": np.nan})

            r_s3 = score_region_window(
                sub, ps, {"live_ranges": lr, "nbm": nb},
                region=rg, window_days=w, model_name="s3_eb_rel_k60", split_label=slice_label, n_boot=1000,
            )
            r_v3 = score_region_window(
                sub, pv, {"live_ranges": lr, "nbm": nb, "stage3": ps},
                region=rg, window_days=w, model_name=routing[rg], split_label=slice_label, n_boot=1000,
            )
            rows.append(r_s3)
            rows.append(r_v3)
            s3_recs.append(r_s3)
            v3_recs.append(r_v3)

        s3_df = pd.DataFrame(s3_recs)
        v3_df = pd.DataFrame(v3_recs)
        v_s3_live = region_verdict(s3_df, ref_name="live_ranges")
        v_v3_live = region_verdict(v3_df, ref_name="live_ranges")
        v_v3_s3 = "same_as_s3" if routing[rg] == "s3_eb_rel_k60" else region_verdict(v3_df, ref_name="stage3")

        def _fmt_sk(df_r: pd.DataFrame, col: str) -> str:
            return " / ".join(f"{x*100:+.1f}%" if pd.notna(x) else "n/a" for x in df_r[col])

        def _fmt_ci(df_r: pd.DataFrame, lo_c: str, hi_c: str) -> str:
            return " / ".join(
                f"[{lo*100:+.1f},{hi*100:+.1f}]" if pd.notna(lo) and pd.notna(hi) else "n/a"
                for lo, hi in zip(df_r[lo_c], df_r[hi_c])
            )

        verdict_rows.append({
            "region": rg,
            "v3_routed": routing[rg],
            "min_n_pairs": int(v3_df["n_pairs"].min()) if not v3_df.empty else 0,
            "min_n_blocks": int(v3_df["n_blocks"].min()) if not v3_df.empty else 0,
            "s3_vs_live": _fmt_sk(s3_df, "skill_vs_live_ranges"),
            "s3_verdict_vs_live": v_s3_live,
            "v3_vs_live": _fmt_sk(v3_df, "skill_vs_live_ranges"),
            "v3_ci_vs_live": _fmt_ci(v3_df, "ci_lo_vs_live_ranges", "ci_hi_vs_live_ranges"),
            "v3_verdict_vs_live": v_v3_live,
            "v3_vs_s3": _fmt_sk(v3_df, "skill_vs_stage3"),
            "v3_verdict_vs_s3": v_v3_s3,
            "v3_cov_sd": " / ".join(f"{x*100:.0f}%" if pd.notna(x) else "n/a" for x in v3_df["cov80_snow_day"]),
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(REPORTS_DIR / out_csv_name, index=False)
    v_out = pd.DataFrame(verdict_rows)
    print(f"\n=== {slice_label.upper()} VS LIVE ranges.py (15 regions, 1000 storm-block bootstraps) ===", flush=True)
    print(v_out[["region", "v3_routed", "min_n_pairs", "s3_verdict_vs_live", "v3_vs_live", "v3_verdict_vs_live", "v3_vs_s3", "v3_verdict_vs_s3"]].to_string(index=False), flush=True)
    return out_df, v_out


def run() -> None:
    ensure_dirs()
    payload = joblib.load(FROZEN_V3_JOBLIB)
    routing = payload["routing"]
    splits = json.loads(SPLITS_V3_JSON.read_text(encoding="utf-8"))
    sealed_st = set(splits["sealed_station_ids"])
    stations_df = pd.read_parquet(V3_DATA_DIR / "stations_15r.parquet")

    daily = build_stage4_daily()
    live_by_w = build_live_ranges_windows(daily, stations_df)

    wdfs_sealed: dict[int, pd.DataFrame] = {}
    for w in WINDOWS_DAYS:
        wd = _add_cat_ids(build_stage4_windows(daily, w))
        wd = wd.merge(live_by_w[w], on=["station_id", "init_time_utc"], how="left")
        sub_sealed = wd[wd["split"] == "sealed_test"].reset_index(drop=True)
        if sub_sealed["live_p50_in"].isna().any():
            raise RuntimeError(f"live_ranges missing values for W={w}: {int(sub_sealed['live_p50_in'].isna().sum())}")
        wdfs_sealed[w] = sub_sealed

    s3_all, v3_all = _predict_frozen_all_windows(wdfs_sealed, payload)

    _, v_wy23 = _score_slice(
        wdfs_sealed, s3_all, v3_all, routing,
        mask_fn=lambda d: d["water_year"] == 2023,
        slice_label="unseen_winter_wy2023",
        out_csv_name="sealed_unseen_winter_wy2023.csv",
    )
    _, v_new = _score_slice(
        wdfs_sealed, s3_all, v3_all, routing,
        mask_fn=lambda d: (d["water_year"] != 2023) & d["station_id"].isin(sealed_st),
        slice_label="new_stations_wy24_26",
        out_csv_name="sealed_new_stations_wy24_26.csv",
    )

    v_wy23.to_csv(REPORTS_DIR / "sealed_unseen_winter_wy2023_verdicts.csv", index=False)
    v_new.to_csv(REPORTS_DIR / "sealed_new_stations_wy24_26_verdicts.csv", index=False)


if __name__ == "__main__":
    run()
