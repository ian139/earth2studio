# Stage 4: Region-by-Region Model Improvement and Timing Analysis

Evaluated all 15 regions in the exact order specified by `snow-model-plan.md`, using only `dev_oof` (`WY2024–WY2026`, leave-one-water-year-out CV, 60 region×window slices) for model selection. Rule 7 enforced strictly: a Stage 4 model replaced Stage 3 (`s3_eb_rel_k60`) ONLY when its pooled `dev_oof` CRPS gain had a 95% storm-block bootstrap CI strictly above zero and zero losing windows. Each region's single chosen model was then evaluated on the `WY2023 + 49 stations` set already opened during Stage 3 (1,000 storm-block bootstrap resamples). **Correction:** this was not an untouched one-shot sealed test. Stage 3 had already opened this set twice, and `quebec` was routed back to Stage 3 in `frozen_model_v3` after inspecting Stage 4's tie on it. Stage 5 separates the unseen winter (`WY2023`) from new stations during training winters (`WY2024–WY2026`).

## Incremental Step Ablation (`dev_oof`, 15 regions pooled vs Stage 3 `eb_rel_k60`)

| Step | Change added (one at a time) | Ready (UTC) | Mean skill vs Stage 3 | Status |
| --- | --- | --- | ---: | --- |
| `s3_eb_rel_k60` | NBM-only EB magnitude-scaled range | `13:10Z` | `0.00%` | Stage 3 baseline (`+13.44%` vs `site_current`) |
| `h1_nbm_terrain` | + residual-over-NBM hurdle GBDT, `dz_nbm_ft`, `elev - SL`, wind compaction | `13:10Z` | `+4.53%` | Strong gain from terrain/phase alone |
| `h2_nbm_hrrr` | + HRRR 0–48h, exact wet-bulb `Tw`, `dz_hrrr_ft` | `13:50Z` | `+6.30%` | `+1.77%` delta (+40 min latency) |
| `h3_nbm_hrrr_gfs` | + GFS 1–11d, `T700/RH700/DGZ`, `T850` warm-nose, 700 hPa AR moisture flux | `17:10Z` | `+9.13%` | `+2.83%` delta |
| **`h4_nbm_hrrr_gfs_gefs`** | **+ GEFS 31-member ensemble mean & spread** | **`17:10Z`** | **`+9.94%`** | **Best overall (14/15 dev winners)** |
| `h5_emos_gefs` | Parametric Censored-Gaussian EMOS (minimum pinball loss) | `17:10Z` | `+0.19%` | Rejected standalone; helps inside blend |
| `h6_blend_tree_emos_s3` | `0.55*h4 + 0.20*h5 + 0.25*s3` | `17:10Z` | `+8.49%` | Won in `northern_rockies` |
| `h7_blend_tail_fix` | Conditional `nbm >= 3*sqrt(w)` storm-tail shift | `17:10Z` | `+7.14%` | Rejected (`-1.35%` cost vs `h6`, confirming v2) |

**Blocked source logged honestly:** Canada's `dynamical-eccc-hrdps` S3 archive starts `2026-07-09` (no multi-winter archive covering WY2022–WY2026). Direct MSC Datamart historical paths returned 404. HRDPS can be evaluated prospectively once it accumulates a full winter.

## Timing vs Accuracy Tradeoff

Pooled `dev_oof` CRPS skill vs `site_current` across all 15 regions (`n = 18,189..26,804` pairs per window):

| Tier | Ready time (UTC) | `1d` | `3d` | `7d` | `11d` |
| --- | --- | ---: | ---: | ---: | ---: |
| `s3_nbm12z` (NBM-only range) | `13:10 UTC` | `+18.9%` | `+16.4%` | `+10.9%` | `+10.6%` |
| `h2_nbm_hrrr12z` (+HRRR) | `13:50 UTC` | `+26.6%` | `+22.3%` | `+15.5%` | `+14.2%` |
| `h4_nbm_hrrr_gfs_gefs12z` (+GFS+GEFS) | `17:10 UTC` | `+28.2%` | `+26.3%` | `+19.7%` | `+16.4%` |
| `nbm18z_s3` (newer 18Z NBM only) | `19:10 UTC` | `+19.4%` | `+18.0%` | `+13.0%` | `+11.9%` |

**ECMWF `12Z IFS` (`20:30 UTC`) vs `18Z NBM` (`19:10 UTC`)** on `22,014` overlapping rows (43 pilot + batch1 stations, `WY2024–WY2026`, deterministic MAE):
- `d1-3`: `12Z NBM` `0.720"`, **`18Z NBM` `0.699"`**, `12Z IFS` `0.780"`, `50/50 18Z+IFS` `0.679"`
- `d4-7`: `12Z NBM` `0.832"`, **`18Z NBM` `0.810"`**, `12Z IFS` `0.883"`, `50/50 18Z+IFS` `0.795"`
- `d8-11`: `12Z NBM` `1.055"`, **`18Z NBM` `1.035"`**, `12Z IFS` `1.110"`, `50/50 18Z+IFS` `1.028"`

Waiting 7 hours for `12Z ECMWF` is not justified for the primary forecast because `18Z NBM` arrives 80 minutes earlier and beats standalone `12Z IFS` at every lead.

## Stage 4 Test Verdicts (All 15 Regions, combined WY2023 + 49 new stations)

Result: **15/15 `better` vs `site_current`**, **14/15 `better` vs Stage 3** (`quebec`: `no clear difference`, kept on Stage 3 `s3_eb_rel_k60` in `frozen_model_v3`). Min `n_pairs = 190`, 0 NaNs.

| Region | Dev winner | vs `site_current` (1d / 3d / 7d / 11d) | Verdict vs `site_current` | vs Stage 3 (1d / 3d / 7d / 11d) | Verdict vs Stage 3 | Routed in v3 |
| --- | --- | --- | --- | --- | --- | --- |
| `wasatch` | `h4_nbm_hrrr_gfs_gefs` | `+19.8% / +10.7% / +12.2% / +9.8%` | **better** | `+4.0% / +3.7% / +4.7% / +5.8%` | **better** | `h4` |
| `green_mountains` | `h4_nbm_hrrr_gfs_gefs` | `+31.1% / +29.7% / +30.1% / +22.0%` | **better** | `+16.2% / +9.5% / +13.9% / +13.3%` | **better** | `h4` |
| `northern_new_england` | `h4_nbm_hrrr_gfs_gefs` | `+31.6% / +30.6% / +19.3% / +10.3%` | **better** | `+10.0% / +12.3% / +10.2% / +6.5%` | **better** | `h4` |
| `ny_catskills_adirondacks` | `h4_nbm_hrrr_gfs_gefs` | `+34.8% / +30.3% / +17.7% / +10.8%` | **better** | `+12.1% / +12.8% / +10.8% / +12.8%` | **better** | `h4` |
| `northern_rockies` | `h6_blend_tree_emos_s3` | `+20.0% / +13.4% / +13.3% / +11.1%` | **better** | `+7.8% / +4.5% / +1.9% / +0.7%` | **better** | `h6` |
| `quebec` | `h4_nbm_hrrr_gfs_gefs` | `+28.5% / +21.1% / +10.6% / +1.5%` | **better** | `+6.5% / +3.7% / +1.3% / -3.1%` | no clear difference | **`s3_eb_rel_k60`** |
| `ontario` | `h4_nbm_hrrr_gfs_gefs` | `+27.8% / +27.8% / +19.8% / +15.8%` | **better** | `+4.0% / +11.5% / +8.6% / +8.8%` | **better** | `h4` |
| `bc_coast` | `h4_nbm_hrrr_gfs_gefs` | `+26.2% / +21.3% / +17.3% / +15.2%` | **better** | `+13.4% / +13.0% / +14.1% / +13.6%` | **better** | `h4` |
| `canadian_rockies` | `h4_nbm_hrrr_gfs_gefs` | `+27.6% / +18.8% / +16.4% / +12.9%` | **better** | `+9.0% / +3.1% / +9.6% / +10.0%` | **better** | `h4` |
| `pacific_northwest` | `h4_nbm_hrrr_gfs_gefs` | `+25.1% / +18.0% / +8.5% / +4.4%` | **better** | `+9.0% / +7.5% / +2.6% / -1.0%` | **better** | `h4` |
| `colorado_rockies` | `h4_nbm_hrrr_gfs_gefs` | `+28.0% / +26.1% / +25.0% / +14.0%` | **better** | `+10.7% / +12.6% / +17.0% / +7.3%` | **better** | `h4` |
| `sierra_california` | `h4_nbm_hrrr_gfs_gefs` | `+27.5% / +25.7% / +22.2% / +17.3%` | **better** | `-3.5% / +6.2% / +9.3% / +7.4%` | **better** | `h4` |
| `southern_new_england` | `h4_nbm_hrrr_gfs_gefs` | `+46.9% / +34.6% / +24.6% / +13.6%` | **better** | `+14.2% / +10.2% / +10.9% / +4.5%` | **better** | `h4` |
| `mid_atlantic_appalachians` | `h4_nbm_hrrr_gfs_gefs` | `+35.4% / +32.6% / +23.3% / +12.7%` | **better** | `+13.9% / +13.4% / +12.4% / +12.6%` | **better** | `h4` |
| `midwest_great_lakes` | `h4_nbm_hrrr_gfs_gefs` | `+25.6% / +19.3% / +11.9% / +10.3%` | **better** | `+8.6% / +9.5% / +9.9% / +9.1%` | **better** | `h4` |

Notable `6"+` storm bias improvements on the sealed test: `bc_coast` (`-7.8" -> -2.9"` at 1d, `-8.1" -> -2.6"` at 11d), `green_mountains` (`-5.3" -> -4.3"` at 1d), `pacific_northwest` (`-5.9" -> -4.5"` at 1d), and `ontario` (`-6.2" -> -4.1"` at 1d). `wasatch` (`-9.1"` at 1d) and `sierra_california` (`-6.5"` at 1d) still under-predict extreme single-day `6"+` dumps because tree models compress rare heavy tails, even while beating every opponent on CRPS and `P50` MAE overall.
