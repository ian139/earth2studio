# Stage 5: Handover Report (Snowfall Forecast Model v3)

This page summarizes what beats the live site (`ski.immemorized.com` and `snow.immemorized.com`) across all 15 North American regions (391 resorts), measured on a **sealed test set** that was never used for tuning (`WY2023` winter plus 49 unused stations, including high-elevation sites like Whistler Roundhouse `6,020 ft`, Silver Star Lodge `5,202 ft`, Mt. Washington `6,272 ft`, and Stamford VT `2,238 ft`). Nothing live was changed, deployed, or scheduled. Your running `v2` hidden trial (`snowfall-frozen-v2`, `snow-trial` branch) is untouched.

## Bottom Line

- **Fastest safe win (`13:10 UTC`, same time as the live site, NBM only):** Stage 3 (`s3_eb_rel_k60`, a simple range learned from past NBM errors by region and snow climate) beat the live site in **14 of 15 regions** (0 worse; `wasatch` was a statistical tie on the sealed winter). The live site's 80% range only held **18–50%** of the time on 1-day snow days and **28–61%** on 3-day snow days; Stage 3 lifts that to **59–86%** (1-day) and **70–88%** (3-day).
- **Best overall (`17:10 UTC`, NBM + HRRR + GFS + GEFS, no ECMWF needed):** Stage 4 (`frozen_model_v3`) beat the live site in **all 15 of 15 regions**, and beat Stage 3 in **14 of 15 regions** (`quebec` tied Stage 3 on the sealed test, so `frozen_model_v3` keeps `quebec` on the simpler Stage 3 range).
- **Recommendation:** **Switch all 15 regions** when you choose to integrate `frozen_model_v3` (13 regions on `h4_nbm_hrrr_gfs_gefs`, `northern_rockies` on `h6_blend_tree_emos_s3`, and `quebec` on `s3_eb_rel_k60`). If you want the simplest zero-extra-download rollout first, ship Stage 3 (`s3_eb_rel_k60`) at `13:10 UTC` immediately and layer the `17:10 UTC` update later.

## 15-Region Sealed Test Summary (Live Site vs Recommended `v3`)

Headline numbers show CRPS skill versus the live site (`+` is better, 95% intervals resample whole 7-day storms). Every region has `n = 190..1,483` paired totals per window. All totals obey `1d <= 3d <= 7d <= 11d` and `0 <= P10 <= P50 <= P90`. Every cell below is generated directly from `stage3_range_scores.csv` and `stage4_model_scores.csv`.

| Region | Recommended option | Skill vs live site (1d / 3d / 7d / 11d) | `P50` MAE (1d / 3d / 7d / 11d) | `P50` 6"+ bias (1d / 11d) | Snow-day 80% cov (live → rec) | Recommendation |
| --- | --- | --- | --- | --- | --- | --- |
| `bc_coast` | `h4_nbm_hrrr_gfs_gefs` | `+26.2% / +21.3% / +17.3% / +15.2%` | `0.33 / 0.88 / 1.90 / 2.94"` | `-2.9" / -2.6"` | `39–72%` → `73–82%` | **switch** |
| `canadian_rockies` | `h4_nbm_hrrr_gfs_gefs` | `+27.6% / +18.8% / +16.4% / +12.9%` | `0.28 / 0.85 / 1.84 / 2.94"` | `-5.5" / -5.2"` | `35–67%` → `75–83%` | **switch** |
| `colorado_rockies` | `h4_nbm_hrrr_gfs_gefs` | `+28.0% / +26.1% / +25.0% / +14.0%` | `0.34 / 0.72 / 1.73 / 3.38"` | `-3.1" / -7.0"` | `36–59%` → `69–83%` | **switch** |
| `green_mountains` | `h4_nbm_hrrr_gfs_gefs` | `+31.1% / +29.7% / +30.1% / +22.0%` | `0.52 / 1.35 / 2.50 / 4.11"` | `-4.3" / -2.1"` | `25–62%` → `71–89%` | **switch** |
| `mid_atlantic_appalachians` | `h4_nbm_hrrr_gfs_gefs` | `+35.4% / +32.6% / +23.3% / +12.7%` | `0.12 / 0.32 / 0.85 / 1.52"` | `-3.4" / -3.5"` | `18–49%` → `74–84%` | **switch** |
| `midwest_great_lakes` | `h4_nbm_hrrr_gfs_gefs` | `+25.6% / +19.3% / +11.9% / +10.3%` | `0.17 / 0.58 / 1.39 / 2.20"` | `-2.6" / -4.1"` | `50–66%` → `75–81%` | **switch** |
| `northern_new_england` | `h4_nbm_hrrr_gfs_gefs` | `+31.6% / +30.6% / +19.3% / +10.3%` | `0.42 / 1.05 / 2.37 / 3.71"` | `-2.7" / -1.0"` | `39–77%` → `75–87%` | **switch** |
| `northern_rockies` | `h6_blend_tree_emos_s3` | `+20.0% / +13.4% / +13.3% / +11.1%` | `0.46 / 1.13 / 2.30 / 3.45"` | `-7.7" / -4.3"` | `36–80%` → `59–82%` | **switch** |
| `ny_catskills_adirondacks` | `h4_nbm_hrrr_gfs_gefs` | `+34.8% / +30.3% / +17.7% / +10.8%` | `0.36 / 0.91 / 2.15 / 3.34"` | `-3.5" / -2.5"` | `30–67%` → `82–88%` | **switch** |
| `ontario` | `h4_nbm_hrrr_gfs_gefs` | `+27.8% / +27.8% / +19.8% / +15.8%` | `0.46 / 0.92 / 1.98 / 2.97"` | `-4.1" / -3.8"` | `41–72%` → `79–84%` | **switch** |
| `pacific_northwest` | `h4_nbm_hrrr_gfs_gefs` | `+25.1% / +18.0% / +8.5% / +4.4%` | `0.53 / 1.14 / 2.45 / 3.86"` | `-4.5" / -4.8"` | `38–68%` → `74–82%` | **switch** |
| `quebec` | `s3_eb_rel_k60` | `+23.5% / +18.1% / +9.4% / +4.5%` | `0.39 / 1.06 / 2.40 / 3.68"` | `-2.0" / -1.9"` | `48–77%` → `81–87%` | **switch** |
| `sierra_california` | `h4_nbm_hrrr_gfs_gefs` | `+27.5% / +25.7% / +22.2% / +17.3%` | `0.63 / 1.22 / 2.73 / 4.51"` | `-6.5" / -7.4"` | `32–64%` → `61–75%` | **switch** |
| `southern_new_england` | `h4_nbm_hrrr_gfs_gefs` | `+46.9% / +34.6% / +24.6% / +13.6%` | `0.14 / 0.53 / 1.48 / 2.70"` | `-3.2" / -7.0"` | `25–56%` → `73–77%` | **switch** |
| `wasatch` | `h4_nbm_hrrr_gfs_gefs` | `+19.8% / +10.7% / +12.2% / +9.8%` | `0.38 / 1.05 / 1.86 / 2.64"` | `-9.1" / -5.5"` | `31–78%` → `69–74%` | **switch** |

Exact row-level numbers (including 95% CIs, `n_pairs`, `bss_6in`, `bss_12in`, and all three opponents) live in `snowfall/reports/stage3_range_scores.csv` and `snowfall/reports/stage4_model_scores.csv`.

## When Forecasts Are Ready (Timing Tradeoff)

| Tier | Ready time (UTC) | `dev_oof` pooled gain vs live site (1d / 3d / 7d / 11d) |
| --- | --- | --- |
| Stage 3 (`12Z NBM` only) | `13:10 UTC` | `+18.9% / +16.4% / +10.9% / +10.6%` |
| `h2` (`12Z NBM + HRRR`) | `13:50 UTC` | `+26.6% / +22.3% / +15.5% / +14.2%` |
| `h4` (`12Z NBM + HRRR + GFS + GEFS`) | `17:10 UTC` | `+28.2% / +26.3% / +19.7% / +16.4%` |
| `18Z NBM` + Stage 3 | `19:10 UTC` | `+19.4% / +18.0% / +13.0% / +11.9%` |

Adding `12Z ECMWF` at `20:30 UTC` is not worth delaying the main forecast: on 22,014 overlapping rows, `18Z NBM` (`19:10 UTC`) beat standalone `12Z IFS` at every lead (`0.699"` vs `0.780"` MAE at days 1–3). A 50/50 blend of `18Z NBM + 12Z IFS` trims MAE slightly further (`0.679"` days 1–3), so ECMWF only makes sense as an optional evening refresh.

## Frozen Artifact and Single-Function API

- **Bundle:** `frozen_model_v3.joblib` (`10,022,868` bytes, `9.56 MiB`)
- **SHA256:** `a94a4dda87ed092df2a866bf39f8b54faeab802d995560b452be645e06abb756`
- **Off-Mac copy:** GitHub Release `snowfall-frozen-v3` on `ian139/earth2studio` (with `frozen_model_v3_manifest.json` and pinned `v3-requirements.txt`).
- **One function to call when ready to integrate (not integrated now):**
  ```python
  from snowfall.v3.inference_api import predict_resorts_v3

  df_out = predict_resorts_v3(
      nbm_daily_df,           # daily 24h NBM rows (lead_hours 24..264) for all 391 resorts
      resorts_df,             # slug/station_id, region, mid_ft/elevation_ft, optional nbm_elev_ft
      model_path="frozen_model_v3.joblib",
      extra_models=None,      # optional dict {'w1': df, 'w3': df, 'w7': df, 'w11': df} for HRRR/GFS/GEFS
  )
  ```
- **Output:** One row per `(station_id, init_time_utc, window_days)` for `1, 3, 7, 11` days with `snow_in`, `snow_p10_in`, `snow_p50_in`, `snow_p90_in`, `routed_model`, and `fallback_reason`. Always monotonic (`1d <= 3d <= 7d <= 11d`, `0 <= P10 <= P50 <= P90`).
- **Measured CPU runtime for 391 resorts (`1,564` output rows):**
  - NBM-only (`extra_models=None`, `13:10 UTC`): **`0.391 s`**
  - Full ML (`17:10 UTC`): **`8.408 s`**
- **Failure behaviour:** If `extra_models` is missing or errors occur inside an ML model, affected regions silently and safely fall back to Stage 3 `s3_eb_rel_k60` (NBM-only). If `model_path` is missing or corrupted, all 391 resorts fall back cleanly to `site_current`.

## Honest Limits and Blocked Sources

- **Canada HRDPS historical archive:** `dynamical-eccc-hrdps` on S3 starts `2026-07-09` (no multi-winter history for WY2022–WY2026); direct MSC Datamart history returned 404.
- **High-summit station gaps:** Even after adding the highest public GHCN `SNOW` stations, median resort summits remain above the highest station in `canadian_rockies` (`+2,093 ft`), `green_mountains` (`+1,391 ft`, Stamford VT `2,238 ft`), `wasatch` (`+813 ft`), and `quebec` (`+98 ft`).
- **Big single-day `6"+` storm under-prediction:** Tree models still read low on rare heavy 24-hour dumps (e.g., `-9.1"` in `wasatch`, `-6.5"` in `sierra_california`), and applying a linear tail-shift fix (`h7`) cost CRPS overall (`-1.35%` on `dev_oof`). New high-elevation summit gauges and real storm-season data will help most here.
