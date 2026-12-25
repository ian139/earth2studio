# Stage 5: Handover Report (Snowfall Forecast Model v3)

This page compares the live site (`ski.immemorized.com` and `snow.immemorized.com`) against Stage 3 (`s3_eb_rel_k60`, NBM-only) and the frozen `v3` bundle (`frozen_model_v3.joblib`, SHA256 `a94a4dda87ed092df2a866bf39f8b54faeab802d995560b452be645e06abb756`). Nothing live was changed, deployed, or scheduled. Your running `v2` trial (`snowfall-frozen-v2`, `snow-trial` branch) is untouched.

## Corrections to Earlier Claims

1. **Not a "one-shot" sealed test.** Stage 3 evaluated `WY2023 + 49 unused stations` twice (re-scored after fixing the `CAN*` ECCC `+1d` reporting-day bug). Stage 4 then evaluated on that same set, and `quebec` was routed back to Stage 3 after inspecting Stage 4's tie on it. Treat these scores as strong retrospective evidence, not as a pristine single-look proof.
2. **Not "switch all 15" regions to `v3`.** Combining `WY2023` (an unseen winter) with new stations in `WY2024–WY2026` (where pooled models saw the same storm days at nearby training stations) inflated apparent skill. Separating the two slices below shows **8 regions clearly justify switching to `v3`**, **5 regions justify switching to the simpler Stage 3 NBM range** (`13:10 UTC`), and **2 regions (`wasatch`, `green_mountains`) need more unseen-winter data** (wait for the running trial).

## Bottom Line (Unseen Winter `WY2023` Drives Recommendations)

- **`switch (v3)` (8 regions):** `v3` clearly beats both the live site and Stage 3 on the unseen winter (`WY2023`) and on new stations (`WY2024–WY2026`): `bc_coast`, `canadian_rockies`, `colorado_rockies`, `mid_atlantic_appalachians`, `midwest_great_lakes`, `northern_rockies`, `ny_catskills_adirondacks`, `sierra_california`.
- **`switch (Stage 3 NBM range)` (5 regions):** Stage 3 beats the live site on `WY2023` (`13:10 UTC`, zero extra downloads), while `v3` does not clearly beat Stage 3 on `WY2023` (or is routed to Stage 3): `northern_new_england`, `ontario`, `pacific_northwest`, `quebec`, `southern_new_england`.
- **`needs more data / wait for trial` (2 regions):** `wasatch` (neither Stage 3 nor `v3` clears zero CI vs the live site on `WY2023`) and `green_mountains` (only `n = 88` pairs on `WY2023` unused stations; `v3` beats the live site there, neither Stage 3 nor `v3` clearly beats the other on `WY2023`). Wait for the running hidden trial in both pilot regions.

Note: `frozen_model_v3.joblib` itself was NOT altered (SHA256 unchanged). Callers apply the recommendation table below when choosing which regions to enable.

## Table 1: Unseen Winter (`WY2023`, All Unused Stations)

Generated directly from `snowfall/reports/sealed_unseen_winter_wy2023.csv` and `sealed_unseen_winter_wy2023_verdicts.csv` (1,000 7-day storm-block bootstraps).

| Region | Routed in `v3` | Min `n` | Stage 3 vs live | `v3` vs live (1d / 3d / 7d / 11d) | `v3` vs live | `v3` vs S3 (1d / 3d / 7d / 11d) | `v3` vs S3 | Recommendation |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- |
| `bc_coast` | `h4_nbm_hrrr_gfs_gefs` | 533 | better | `+25.0% / +21.4% / +20.2% / +18.4%` | better | `+8.9% / +11.6% / +13.1% / +10.1%` | better | **switch (v3)** |
| `canadian_rockies` | `h4_nbm_hrrr_gfs_gefs` | 376 | better | `+26.6% / +13.2% / +14.6% / +10.8%` | better | `+10.4% / +0.2% / +8.6% / +7.6%` | better | **switch (v3)** |
| `colorado_rockies` | `h4_nbm_hrrr_gfs_gefs` | 210 | better | `+27.8% / +31.5% / +29.6% / +16.2%` | better | `+9.8% / +14.7% / +20.0% / +7.8%` | better | **switch (v3)** |
| `green_mountains` | `h4_nbm_hrrr_gfs_gefs` | 88 | no clear difference | `+35.2% / +13.8% / +18.8% / +4.7%` | better | `+15.9% / +2.2% / +8.1% / +10.6%` | no clear difference | **needs more data (wait for trial)** |
| `mid_atlantic_appalachians` | `h4_nbm_hrrr_gfs_gefs` | 592 | better | `+31.4% / +27.3% / +19.8% / +5.8%` | better | `+10.7% / +14.1% / +11.8% / +12.9%` | better | **switch (v3)** |
| `midwest_great_lakes` | `h4_nbm_hrrr_gfs_gefs` | 427 | better | `+24.1% / +20.6% / +11.3% / +9.5%` | better | `+6.9% / +7.5% / +7.8% / +6.7%` | better | **switch (v3)** |
| `northern_new_england` | `h4_nbm_hrrr_gfs_gefs` | 593 | better | `+22.2% / +22.2% / +8.4% / -1.2%` | better | `+7.5% / +4.9% / +1.7% / +0.4%` | no clear difference | **switch (Stage 3 NBM range)** |
| `northern_rockies` | `h6_blend_tree_emos_s3` | 555 | better | `+17.6% / +15.5% / +14.0% / +10.2%` | better | `+8.6% / +4.3% / +0.5% / -0.6%` | better | **switch (v3)** |
| `ny_catskills_adirondacks` | `h4_nbm_hrrr_gfs_gefs` | 547 | no clear difference | `+36.0% / +23.2% / +6.8% / -5.4%` | better | `+11.5% / +10.0% / +6.1% / +10.1%` | better | **switch (v3)** |
| `ontario` | `h4_nbm_hrrr_gfs_gefs` | 362 | better | `+27.6% / +16.1% / +7.6% / -2.9%` | better | `-0.4% / +2.6% / -3.3% / +0.5%` | no clear difference | **switch (Stage 3 NBM range)** |
| `pacific_northwest` | `h4_nbm_hrrr_gfs_gefs` | 304 | better | `+22.7% / +15.4% / +7.2% / +2.4%` | better | `+6.4% / +5.1% / -0.1% / -4.0%` | no clear difference | **switch (Stage 3 NBM range)** |
| `quebec` | `s3_eb_rel_k60` | 394 | better | `+11.8% / +12.6% / +9.5% / +2.5%` | better | `+0.0% / +0.0% / +0.0% / +0.0%` | same_as_s3 | **switch (Stage 3 NBM range)** |
| `sierra_california` | `h4_nbm_hrrr_gfs_gefs` | 230 | better | `+25.3% / +19.7% / +13.7% / +4.4%` | better | `-3.6% / +6.2% / +6.9% / +5.5%` | better | **switch (v3)** |
| `southern_new_england` | `h4_nbm_hrrr_gfs_gefs` | 361 | better | `+51.4% / +23.0% / +15.0% / +3.0%` | better | `+14.7% / -1.7% / +1.2% / -4.1%` | no clear difference | **switch (Stage 3 NBM range)** |
| `wasatch` | `h4_nbm_hrrr_gfs_gefs` | 229 | no clear difference | `+15.8% / +8.3% / +5.1% / +0.2%` | no clear difference | `+1.2% / +3.8% / +2.7% / +5.8%` | better | **needs more data (wait for trial)** |

## Table 2: New Stations During Training Winters (`WY2024–WY2026`, 49 Sealed Stations)

These stations were never in training, but the storm days themselves appeared at neighboring stations in `dev`. Generated directly from `snowfall/reports/sealed_new_stations_wy24_26.csv` and `sealed_new_stations_wy24_26_verdicts.csv`.

| Region | Min `n` | Stage 3 vs live | `v3` vs live (1d / 3d / 7d / 11d) | `v3` vs live | `v3` vs S3 (1d / 3d / 7d / 11d) | `v3` vs S3 |
| --- | ---: | --- | --- | --- | --- | --- |
| `bc_coast` | 576 | no clear difference | `+27.7% / +21.1% / +14.9% / +12.3%` | better | `+18.1% / +14.4% / +14.9% / +16.4%` | better |
| `canadian_rockies` | 427 | better | `+28.6% / +24.3% / +18.1% / +14.9%` | better | `+7.4% / +6.2% / +10.6% / +12.2%` | better |
| `colorado_rockies` | 149 | no clear difference | `+28.8% / +15.3% / +14.1% / +8.0%` | better | `+13.5% / +8.9% / +10.5% / +6.1%` | better |
| `green_mountains` | 102 | better | `+25.4% / +45.6% / +38.9% / +36.0%` | better | `+16.6% / +19.0% / +19.2% / +16.3%` | better |
| `mid_atlantic_appalachians` | 304 | better | `+42.0% / +38.3% / +28.1% / +25.2%` | better | `+19.4% / +12.3% / +13.3% / +11.8%` | better |
| `midwest_great_lakes` | 387 | no clear difference | `+28.9% / +15.9% / +13.4% / +12.3%` | better | `+12.4% / +14.1% / +14.7% / +15.2%` | better |
| `northern_new_england` | 612 | better | `+39.6% / +38.0% / +27.7% / +20.3%` | better | `+12.5% / +19.2% / +17.2% / +12.4%` | better |
| `northern_rockies` | 437 | better | `+25.3% / +9.2% / +12.1% / +12.6%` | better | `+5.7% / +5.0% / +4.5% / +3.1%` | better |
| `ny_catskills_adirondacks` | 560 | better | `+33.2% / +36.5% / +26.4% / +23.6%` | better | `+13.0% / +15.6% / +15.1% / +15.7%` | better |
| `ontario` | 357 | better | `+28.1% / +36.3% / +29.5% / +28.7%` | better | `+8.5% / +18.6% / +18.5% / +15.8%` | better |
| `pacific_northwest` | 148 | better | `+29.3% / +25.0% / +13.7% / +13.6%` | better | `+13.6% / +14.1% / +13.0% / +12.4%` | better |
| `quebec` | 360 | better | `+35.1% / +22.9% / +9.4% / +6.5%` | better | `+0.0% / +0.0% / +0.0% / +0.0%` | same_as_s3 |
| `sierra_california` | 278 | better | `+32.0% / +37.0% / +33.8% / +32.1%` | better | `-3.3% / +6.1% / +13.2% / +10.3%` | better |
| `southern_new_england` | 217 | better | `+40.3% / +46.4% / +36.0% / +28.7%` | better | `+13.7% / +23.4% / +22.9% / +17.8%` | better |
| `wasatch` | 314 | better | `+27.4% / +15.4% / +23.3% / +22.5%` | better | `+9.5% / +3.6% / +8.2% / +5.9%` | better |

All 15 regions clearly transfer spatially to unseen stations during known winters (`v3` beats live in 15/15 and Stage 3 in 14/15). The gap between Table 1 and Table 2 explains why true unseen-winter (`WY2023`) scoring is the stricter bar.

## When Forecasts Are Ready (Timing Tradeoff)

| Tier | Ready time (UTC) | `dev_oof` pooled gain vs live site (1d / 3d / 7d / 11d) |
| --- | --- | --- |
| Stage 3 (`12Z NBM` only) | `13:10 UTC` | `+18.9% / +16.4% / +10.9% / +10.6%` |
| `h2` (`12Z NBM + HRRR`) | `13:50 UTC` | `+26.6% / +22.3% / +15.5% / +14.2%` |
| `h4` (`12Z NBM + HRRR + GFS + GEFS`) | `17:10 UTC` | `+28.2% / +26.3% / +19.7% / +16.4%` |
| `18Z NBM` + Stage 3 | `19:10 UTC` | `+19.4% / +18.0% / +13.0% / +11.9%` |

Adding `12Z ECMWF` at `20:30 UTC` is not worth delaying the main forecast: on 22,014 overlapping rows, `18Z NBM` (`19:10 UTC`) beat standalone `12Z IFS` at every lead (`0.699"` vs `0.780"` MAE at days 1–3). A 50/50 blend of `18Z NBM + 12Z IFS` trims MAE slightly further (`0.679"` days 1–3), so ECMWF only makes sense as an optional evening refresh.

## Frozen Artifact and Fixed Single-Function API

- **Bundle (unchanged):** `frozen_model_v3.joblib` (`10,022,868` bytes, `9.55 MiB`)
- **SHA256 (unchanged):** `a94a4dda87ed092df2a866bf39f8b54faeab802d995560b452be645e06abb756`
- **Off-Mac copy:** GitHub Release `snowfall-frozen-v3` on `ian139/earth2studio` (with `frozen_model_v3_manifest.json` and pinned `v3-requirements.txt`).
- **One function to call when ready to integrate (not integrated now):**
  ```python
  from snowfall.v3.inference_api import predict_resorts_v3

  df_out = predict_resorts_v3(
      nbm_daily_df,     # daily 24h NBM rows (lead_hours 24..264) for any 00, 06, 12, or 18 UTC run
      resorts_df,       # slug/station_id, region, mid_ft/elevation_ft, optional nbm/hrrr/gfs_elev_ft
      model_path="frozen_model_v3.joblib",
      extra_models={    # optional raw daily frames matching training schema
          "hrrr": hrrr_daily_df,  # f024, f048
          "gfs": gfs_daily_df,    # f024..f264
          "gefs": gefs_daily_df,  # f024..f264
      },
  )
  ```
- **Shared feature code:** Calls `features_v3.compute_daily_features` and `features_v3.aggregate_window_features`; verified exact parity against the training pipeline on real WY2025 cached data (`rtol=1e-6`, `atol=1e-6`).
- **UTC cycles:** Tested on `00`, `06`, `12`, and `18` UTC `init_time_utc` runs.
- **Output & failure behavior:**
  - Missing `model_path` raises **`FileNotFoundError`**.
  - Corrupt or invalid model file raises **`ValueError`**.
  - Missing required source or incomplete daily lead times on any row in an ML region routes **that row** to Stage 3 (`routed_model = "s3_eb_rel_k60_fallback"`) and names every gap in `fallback_reason` (for example, `"missing_sources:gefs"` or `"incomplete_leads:gfs(6/7)"`). Unaffected windows (such as `1d` when `gfs f168` or `hrrr f048` is missing) still run ML.
  - Always enforces `1d <= 3d <= 7d <= 11d` and `0 <= P10 <= P50 <= P90` (0 violations asserted).

## Honest Limits and Blocked Sources

- **GEFS 0.25° lead limit:** NOAA's `gefs` `pgrb2sp25` archive stops at `f240` (10 days), so `frozen_model_v3`'s 11-day window was trained and is served with GEFS days 1–10 (`min(window_days, 10)` required leads).
- **Canada HRDPS historical archive:** `dynamical-eccc-hrdps` on S3 starts `2026-07-09` (no multi-winter history for WY2022–WY2026); direct MSC Datamart history returned 404.
- **High-summit station gaps:** Median resort summits remain above the highest active GHCN `SNOW` station in `canadian_rockies` (`+2,093 ft`), `green_mountains` (`+1,391 ft`, Stamford VT `2,238 ft`), `wasatch` (`+813 ft`), and `quebec` (`+98 ft`).
- **Big single-day `6"+` storm under-prediction:** Tree models still read low on rare heavy 24-hour dumps (e.g., `-9.1"` in `wasatch`, `-6.5"` in `sierra_california` on combined sealed test), and applying a linear tail-shift fix (`h7`) cost CRPS overall (`-1.35%` on `dev_oof`).
