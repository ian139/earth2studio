# Stage 5: Handover Report (Snowfall Forecast Model v3 vs Live `ranges.py`)

This page compares the **current live forecast on `origin/main`** (`snowfall/conus/ranges.py` and `snowfall/conus/resorts.py` mid-mountain formula, NOT the older `site_current`) against Stage 3 (`s3_eb_rel_k60`, NBM-only) and the unchanged frozen `v3` bundle (`frozen_model_v3.joblib`, SHA256 `a94a4dda87ed092df2a866bf39f8b54faeab802d995560b452be645e06abb756`).

Nothing live was changed, deployed, or scheduled. Your running `v2` trial (`snowfall-frozen-v2`, `snow-trial` branch) is untouched. No tuning was done on `WY2023` (2022–23).

## Corrections and Caveats

1. **Not a "one-shot" sealed test.** Stage 3 evaluated `WY2023 + 49 unused stations` twice (re-scored after fixing the `CAN*` ECCC `+1d` reporting-day bug). Stage 4 reused that same set, and `quebec` was routed back to Stage 3 after inspecting Stage 4's tie on it.
2. **Compared against `snowfall/conus/ranges.py` (`origin/main`).** Earlier versions of this report compared against the old `site_current` formula. Because `origin/main` already ships the learned NBM error range and regional main-vs-median selection (`ranges.py`), the live bar is much stronger and margins are smaller.
3. **`00`, `06`, and `18` UTC forecast accuracy is unmeasured.** `predict_resorts_v3` is mechanically tested on `00`, `06`, `12`, and `18` UTC runs for schema, monotonicity, and fallbacks, but all historical backtest accuracy scores use **12 UTC cycles only**.
4. **No "switch all 15" claim.** Separating the unseen winter (`WY2023`) from new stations in training winters (`WY2024–WY2026`) shows **6 regions** clearly justify `switch (v3)` against `ranges.py`, **1 region** (`pacific_northwest`) is mixed/needs more data, and **8 regions** show no clear gain over live `ranges.py` on `WY2023`.

## Summary of Recommendations (Driven by Unseen Winter `WY2023` vs Live `ranges.py`)

- **`switch (v3)` (6 regions):** `v3` clearly beats BOTH live `ranges.py` and Stage 3 on `WY2023`, and beats live `ranges.py` on new stations (`WY2024–WY2026`): `bc_coast`, `canadian_rockies`, `colorado_rockies`, `mid_atlantic_appalachians`, `midwest_great_lakes`, `northern_rockies`.
- **`needs more data / keep live` (1 region):** `pacific_northwest` (`v3` verdict `better` vs live on `WY2023`, `+8.2% / +7.9% / +0.2% / -4.3%`, but `no clear difference` vs Stage 3 and negative at 11 days).
- **`keep live (ranges.py)` (8 regions):** `no clear difference` vs live `ranges.py` on `WY2023`: `green_mountains` (only `n = 88`, wait for trial), `northern_new_england`, `ny_catskills_adirondacks`, `ontario`, `quebec`, `sierra_california`, `southern_new_england`, `wasatch` (wait for trial).

Note: `frozen_model_v3.joblib` was NOT modified (SHA256 unchanged). Callers apply the recommendation table below when choosing which regions to enable.

## Table 1: Unseen Winter (`WY2023`, All Unused Stations) vs Live `ranges.py`

Generated directly from `snowfall/reports/sealed_unseen_winter_wy2023.csv` and `sealed_unseen_winter_wy2023_verdicts.csv` (1,000 7-day storm-block bootstraps).

| Region | Routed in `v3` | Min `n` | S3 vs live | `v3` vs live (1d / 3d / 7d / 11d) | `v3` vs live | `v3` vs S3 (1d / 3d / 7d / 11d) | `v3` vs S3 | Recommendation |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- |
| `bc_coast` | `h4_nbm_hrrr_gfs_gefs` | 533 | no clear difference | `+8.3% / +12.1% / +16.1% / +16.4%` | better | `+8.9% / +11.6% / +13.1% / +10.1%` | better | **switch (v3)** |
| `canadian_rockies` | `h4_nbm_hrrr_gfs_gefs` | 376 | no clear difference | `+10.6% / +1.9% / +11.4% / +11.4%` | better | `+10.4% / +0.2% / +8.6% / +7.6%` | better | **switch (v3)** |
| `colorado_rockies` | `h4_nbm_hrrr_gfs_gefs` | 210 | no clear difference | `+16.5% / +15.8% / +17.8% / +3.2%` | better | `+9.8% / +14.7% / +20.0% / +7.8%` | better | **switch (v3)** |
| `green_mountains` | `h4_nbm_hrrr_gfs_gefs` | 88 | worse | `+15.3% / -6.8% / +1.2% / -3.7%` | no clear difference | `+15.9% / +2.2% / +8.1% / +10.6%` | no clear difference | **keep live (wait for trial)** |
| `mid_atlantic_appalachians` | `h4_nbm_hrrr_gfs_gefs` | 592 | worse | `+12.5% / +12.6% / +11.1% / +7.6%` | better | `+10.7% / +14.1% / +11.8% / +12.9%` | better | **switch (v3)** |
| `midwest_great_lakes` | `h4_nbm_hrrr_gfs_gefs` | 427 | no clear difference | `+7.6% / +9.5% / +8.5% / +7.5%` | better | `+6.9% / +7.5% / +7.8% / +6.7%` | better | **switch (v3)** |
| `northern_new_england` | `h4_nbm_hrrr_gfs_gefs` | 593 | no clear difference | `+9.2% / +5.8% / +2.9% / +2.2%` | no clear difference | `+7.5% / +4.9% / +1.7% / +0.4%` | no clear difference | **keep live (ranges.py)** |
| `northern_rockies` | `h6_blend_tree_emos_s3` | 555 | better | `+10.2% / +8.2% / +9.5% / +8.7%` | better | `+8.6% / +4.3% / +0.5% / -0.6%` | better | **switch (v3)** |
| `ny_catskills_adirondacks` | `h4_nbm_hrrr_gfs_gefs` | 547 | worse | `+9.8% / +1.7% / -3.5% / -2.4%` | no clear difference | `+11.5% / +10.0% / +6.1% / +10.1%` | better | **keep live (ranges.py)** |
| `ontario` | `h4_nbm_hrrr_gfs_gefs` | 362 | no clear difference | `+4.8% / +2.4% / -3.4% / +0.1%` | no clear difference | `-0.4% / +2.6% / -3.3% / +0.5%` | no clear difference | **keep live (ranges.py)** |
| `pacific_northwest` | `h4_nbm_hrrr_gfs_gefs` | 304 | no clear difference | `+8.2% / +7.9% / +0.2% / -4.3%` | better | `+6.4% / +5.1% / -0.1% / -4.0%` | no clear difference | **needs more data / keep live** |
| `quebec` | `s3_eb_rel_k60` | 394 | no clear difference | `-1.6% / -3.0% / +3.3% / +3.2%` | no clear difference | `+0.0% / +0.0% / +0.0% / +0.0%` | same_as_s3 | **keep live (ranges.py)** |
| `sierra_california` | `h4_nbm_hrrr_gfs_gefs` | 230 | worse | `+2.5% / +5.5% / +4.7% / +0.7%` | no clear difference | `-3.6% / +6.2% / +6.9% / +5.5%` | better | **keep live (ranges.py)** |
| `southern_new_england` | `h4_nbm_hrrr_gfs_gefs` | 361 | worse | `+10.1% / -10.7% / -5.4% / -4.4%` | no clear difference | `+14.7% / -1.7% / +1.2% / -4.1%` | no clear difference | **keep live (ranges.py)** |
| `wasatch` | `h4_nbm_hrrr_gfs_gefs` | 229 | no clear difference | `+6.2% / +2.0% / +4.8% / +1.8%` | no clear difference | `+1.2% / +3.8% / +2.7% / +5.8%` | better | **keep live (wait for trial)** |

## Table 2: New Stations During Training Winters (`WY2024–WY2026`, 49 Sealed Stations) vs Live `ranges.py`

These stations were never in training, but the storm days themselves appeared at neighboring stations in `dev`. Generated directly from `snowfall/reports/sealed_new_stations_wy24_26.csv` and `sealed_new_stations_wy24_26_verdicts.csv`.

| Region | Min `n` | S3 vs live | `v3` vs live (1d / 3d / 7d / 11d) | `v3` vs live | `v3` vs S3 (1d / 3d / 7d / 11d) | `v3` vs S3 |
| --- | ---: | --- | --- | --- | --- | --- |
| `bc_coast` | 576 | no clear difference | `+17.5% / +13.8% / +14.7% / +13.4%` | better | `+18.1% / +14.4% / +14.9% / +16.4%` | better |
| `canadian_rockies` | 427 | worse | `+5.3% / +4.9% / +8.0% / +9.4%` | better | `+7.4% / +6.2% / +10.6% / +12.2%` | better |
| `colorado_rockies` | 149 | better | `+19.4% / +14.0% / +13.4% / +10.0%` | better | `+13.5% / +8.9% / +10.5% / +6.1%` | better |
| `green_mountains` | 102 | worse | `+9.8% / +14.8% / +17.9% / +14.6%` | better | `+16.6% / +19.0% / +19.2% / +16.3%` | better |
| `mid_atlantic_appalachians` | 304 | no clear difference | `+21.3% / +12.7% / +12.0% / +9.8%` | better | `+19.4% / +12.3% / +13.3% / +11.8%` | better |
| `midwest_great_lakes` | 387 | better | `+20.5% / +16.6% / +16.2% / +14.2%` | better | `+12.4% / +14.1% / +14.7% / +15.2%` | better |
| `northern_new_england` | 612 | better | `+18.9% / +24.6% / +21.0% / +16.6%` | better | `+12.5% / +19.2% / +17.2% / +12.4%` | better |
| `northern_rockies` | 437 | better | `+16.9% / +6.3% / +9.2% / +10.4%` | better | `+5.7% / +5.0% / +4.5% / +3.1%` | better |
| `ny_catskills_adirondacks` | 560 | no clear difference | `+13.9% / +14.1% / +12.3% / +11.6%` | better | `+13.0% / +15.6% / +15.1% / +15.7%` | better |
| `ontario` | 357 | no clear difference | `+7.4% / +17.7% / +17.9% / +15.9%` | better | `+8.5% / +18.6% / +18.5% / +15.8%` | better |
| `pacific_northwest` | 148 | worse | `+16.0% / +17.6% / +9.0% / +9.7%` | better | `+13.6% / +14.1% / +13.0% / +12.4%` | better |
| `quebec` | 360 | no clear difference | `+7.5% / +0.7% / +0.1% / +0.3%` | no clear difference | `+0.0% / +0.0% / +0.0% / +0.0%` | same_as_s3 |
| `sierra_california` | 278 | better | `+17.9% / +25.0% / +28.0% / +25.9%` | better | `-3.3% / +6.1% / +13.2% / +10.3%` | better |
| `southern_new_england` | 217 | no clear difference | `+15.1% / +21.3% / +22.7% / +19.8%` | better | `+13.7% / +23.4% / +22.9% / +17.8%` | better |
| `wasatch` | 314 | better | `+19.1% / +8.0% / +19.5% / +19.3%` | better | `+9.5% / +3.6% / +8.2% / +5.9%` | better |

## Frozen Artifact and Single-Function API

- **Bundle (unchanged):** `frozen_model_v3.joblib` (`10,022,868` bytes, `9.55 MiB`)
- **SHA256 (unchanged):** `a94a4dda87ed092df2a866bf39f8b54faeab802d995560b452be645e06abb756`
- **Off-Mac copy:** GitHub Release `snowfall-frozen-v3` on `ian139/earth2studio` (with `frozen_model_v3_manifest.json` and pinned `v3-requirements.txt`).
- **One function to call when ready to integrate (not integrated now):**
  ```python
  from snowfall.v3.inference_api import predict_resorts_v3

  df_out = predict_resorts_v3(
      nbm_daily_df,     # daily 24h NBM rows (lead_hours 24..264)
      resorts_df,       # slug/station_id, region, mid_ft/elevation_ft, optional nbm/hrrr/gfs_elev_ft
      model_path="frozen_model_v3.joblib",
      extra_models={    # raw daily frames matching training schema
          "hrrr": hrrr_daily_df,  # f024, f048
          "gfs": gfs_daily_df,    # f024..f264
          "gefs": gefs_daily_df,  # f024..f240
      },
  )
  ```
- **Shared feature code:** Calls `features_v3.compute_daily_features` and `features_v3.aggregate_window_features`; verified exact parity against training on real WY2025 cached data (`rtol=1e-6`, `atol=1e-6`).
- **Per-field completeness & fallback:** Checks **every daily field the model uses** from `nbm`, `hrrr`, `gfs` (`gfs_dweasd_in` required on `f048+`), and `gefs` (`f024..f240`). If a source is absent or any used field is blank (`NaN`/missing) on a required day, that row uses Stage 3 (`routed_model = "s3_eb_rel_k60_fallback"`) and names the exact missing source or field in `fallback_reason` (for example, `"missing_fields:gfs.gfs_rh700(6/7)"`). Unaffected shorter windows still run ML.
- **Error handling:** Missing `model_path` raises **`FileNotFoundError`**; corrupt or invalid model file raises **`ValueError`**.
- **UTC cycles:** Tested mechanically on `00`, `06`, `12`, and `18` UTC runs, but **`00`, `06`, and `18` UTC forecast accuracy is unmeasured** (all backtests used 12 UTC cycles).
- **Monotonicity:** Always enforces `1d <= 3d <= 7d <= 11d` and `0 <= P10 <= P50 <= P90` (0 violations asserted).

## Honest Limits and Blocked Sources

- **GEFS 0.25° lead limit:** NOAA's `gefs` `pgrb2sp25` archive stops at `f240` (10 days), so `frozen_model_v3`'s 11-day window was trained and is served with GEFS days 1–10 (`min(window_days, 10)` required leads).
- **Canada HRDPS historical archive:** `dynamical-eccc-hrdps` on S3 starts `2026-07-09` (no multi-winter history for WY2022–WY2026); direct MSC Datamart history returned 404.
- **High-summit station gaps:** Median resort summits remain above the highest active GHCN `SNOW` station in `canadian_rockies` (`+2,093 ft`), `green_mountains` (`+1,391 ft`, Stamford VT `2,238 ft`), `wasatch` (`+813 ft`), and `quebec` (`+98 ft`).
