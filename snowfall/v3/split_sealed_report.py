"""Read-only split evaluation of frozen_model_v3 and Stage 3:

Separates `sealed_test` into:
  1. Unseen winter (WY2023, all unused stations) -> reports/sealed_unseen_winter_wy2023.csv
  2. New stations during training winters (WY2024-WY2026, 49 sealed stations)
     -> reports/sealed_new_stations_wy24_26.csv

Never modifies frozen_model_v3.joblib or its manifest.
"""

from __future__ import annotations

import json
import math

import joblib
import numpy as np
import pandas as pd

from snowfall.v3.features_v3 import build_stage4_daily, build_stage4_windows
from snowfall.v3.freeze_v3 import FROZEN_V3_JOBLIB
from snowfall.v3.honest_range import CLIMATE_GROUPS, apply_honest_range_table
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
from snowfall.v3.paths import REPORTS_DIR, ensure_dirs
from snowfall.v3.splits_v3 import SPLITS_V3_JSON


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
            sc = sub[["site_snow_in", "site_p10_in", "site_p50_in", "site_p90_in"]].rename(
                columns={"site_snow_in": "snow_in", "site_p10_in": "snow_p10_in", "site_p50_in": "snow_p50_in", "site_p90_in": "snow_p90_in"}
            )
            nb = pd.DataFrame({"snow_in": sub["nbm_total_in"], "snow_p10_in": np.nan, "snow_p50_in": np.nan, "snow_p90_in": np.nan})

            r_s3 = score_region_window(
                sub, ps, {"site_current": sc, "nbm": nb},
                region=rg, window_days=w, model_name="s3_eb_rel_k60", split_label=slice_label, n_boot=1000,
            )
            r_v3 = score_region_window(
                sub, pv, {"site_current": sc, "nbm": nb, "stage3": ps},
                region=rg, window_days=w, model_name=routing[rg], split_label=slice_label, n_boot=1000,
            )
            rows.append(r_s3)
            rows.append(r_v3)
            s3_recs.append(r_s3)
            v3_recs.append(r_v3)

        s3_df = pd.DataFrame(s3_recs)
        v3_df = pd.DataFrame(v3_recs)
        v_s3_site = region_verdict(s3_df, ref_name="site_current")
        v_v3_site = region_verdict(v3_df, ref_name="site_current")
        v_v3_s3 = "same_as_s3" if routing[rg] == "s3_eb_rel_k60" else region_verdict(v3_df, ref_name="stage3")

        def _fmt_sk(df_r: pd.DataFrame, col: str) -> str:
            return " / ".join(f"{x*100:+.1f}%" if pd.notna(x) else "n/a" for x in df_r[col])

        verdict_rows.append({
            "region": rg,
            "v3_routed": routing[rg],
            "min_n_pairs": int(v3_df["n_pairs"].min()) if not v3_df.empty else 0,
            "min_n_blocks": int(v3_df["n_blocks"].min()) if not v3_df.empty else 0,
            "s3_vs_site": _fmt_sk(s3_df, "skill_vs_site_current"),
            "s3_verdict_vs_site": v_s3_site,
            "v3_vs_site": _fmt_sk(v3_df, "skill_vs_site_current"),
            "v3_verdict_vs_site": v_v3_site,
            "v3_vs_s3": _fmt_sk(v3_df, "skill_vs_stage3"),
            "v3_verdict_vs_s3": v_v3_s3,
            "v3_cov_sd": " / ".join(f"{x*100:.0f}%" if pd.notna(x) else "n/a" for x in v3_df["cov80_snow_day"]),
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(REPORTS_DIR / out_csv_name, index=False)
    v_out = pd.DataFrame(verdict_rows)
    print(f"\n=== {slice_label.upper()} (15 regions, 1000 storm-block bootstraps) ===", flush=True)
    print(v_out[["region", "v3_routed", "min_n_pairs", "s3_verdict_vs_site", "v3_vs_site", "v3_verdict_vs_site", "v3_vs_s3", "v3_verdict_vs_s3"]].to_string(index=False), flush=True)
    return out_df, v_out


def run() -> None:
    ensure_dirs()
    payload = joblib.load(FROZEN_V3_JOBLIB)
    routing = payload["routing"]
    splits = json.loads(SPLITS_V3_JSON.read_text(encoding="utf-8"))
    sealed_st = set(splits["sealed_station_ids"])

    daily = build_stage4_daily()
    wdfs_sealed: dict[int, pd.DataFrame] = {}
    for w in WINDOWS_DAYS:
        wd = _add_cat_ids(build_stage4_windows(daily, w))
        wdfs_sealed[w] = wd[wd["split"] == "sealed_test"].reset_index(drop=True)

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
