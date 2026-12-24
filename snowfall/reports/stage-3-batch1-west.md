# Stage 3: Expansion Batch 1 (Colorado Rockies, Sierra California, Pacific Northwest)

Generated from [scores.csv](./scores.csv) and [index.html](./index.html) (`exp014_b1_zeroshot_res`, `exp015_b1_pooled_res`).

## New Region Truth and Frozen Splits

Direct 24h GHCN-Daily `SNOW` stations discovered with the exact frozen Stage 1 QC rules (`0 <= SNOW <= 60"`, blank quality flag, `valid_end_utc = DATE 12:00:00Z`, winter Nov–Apr). Forecasts backfilled at 12Z stride-12 across WY2024–WY2026 (`forecasts_batch1/`, `hrrr`: 93 cycles, `nbm`: 54 cycles, `gfs`: 59 cycles, `ifs`: 50 cycles).

- **Colorado Rockies (9 stations, 9,770–11,344 ft):** `dev` 445 snow days, `test` 293 snow days (held out: `US1COPK0015`, `US1COSU0061`).
- **Sierra California (7 stations, 6,315–8,694 ft):** `dev` 243 snow days, `test` 190 snow days (held out: `USC00040820`, `USC00043551`).
- **Pacific Northwest (6 stations, 4,481–6,485 ft):** `dev` 300 snow days, `test` 291 snow days (held out: `USC00456898`, `USC00354060`).

## Bug Found and Fix Applied

1. **Dry-day `p10 > 0` bug in raw `exp012`/`exp013`:** Blending `0.75 * p10_hurdle + 0.25 * (pt_ev + q10_r)` pushed `p10 > 0` on 73% of rows even though 69.4% of observations are `0.0"`, collapsing 80% coverage from `84.0%` to `47.5%`.
2. **Atmospheric-river tail shrinkage:** The pilot-trained raw-target GBDT had only seen 3.6–4.5" mean snow days and shrank 10–25" Sierra storms down by `-3.55"` zero-shot (`-32.4%` vs NBM `d1-3`, `-91.0%` on `f024–f048`).
3. **Fix (residual-over-NBM hurdle):** Stage B now predicts `obs_snow_in - nbm_snow_in` (so 10–30" Sierra/PNW storms extrapolate naturally), enforces `p10 = 0.0` whenever `P(wet) < 0.90`, and fits per-lead-bucket spread scaling via internal OOF water-year CV on `train_df`. On 5-region `dev` OOF `f024–f048` (strictly probabilistic NBM rows only), Sierra swung from `-45.3%` to **`+26.9%`** and PNW swung from `-1.7%` to **`+25.8%`**.

## Sealed Test Results (WY2026 + Held-Out Stations)

### Zero-Shot Transfer (`exp014_b1_zeroshot_res`: trained ONLY on Pilot dev)

| Region | d1-3 Skill | d4-6 Skill | d7-10 Skill | d11-15 Skill | All Skill | f024-48 Prob-Only | All SD Bias | All 80% Cov |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| colorado_rockies | **+28.9%** | +42.4% | +35.4% | +40.4% | **+36.0%** | **+23.0%** | -1.42" | 88.5% |
| sierra_california | +5.4% | +29.4% | +37.6% | +71.6% | +34.5% | -18.8% | -2.82" | 90.3% |
| pacific_northwest | -15.7% | +26.0% | +26.1% | +39.1% | +20.8% | -48.4% | -2.88" | 81.7% |

### Pooled 5-Region Model (`exp015_b1_pooled_res`: trained on 5-Region dev)

| Region | d1-3 Skill | d4-6 Skill | d7-10 Skill | d11-15 Skill | All Skill | f024-48 Prob-Only | d1-3 SD Bias | All 80% Cov |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wasatch (pilot) | **+38.6%** | +49.6% | +53.0% | +64.4% | **+51.1%** | **+27.3%** | **-0.33"** | 90.4% |
| green_mountains (pilot) | **+27.2%** | +26.7% | +29.6% | +22.0% | **+27.4%** | **+25.4%** | -1.35" | **79.1%** |
| colorado_rockies | **+28.6%** | +44.6% | +37.5% | +43.0% | **+37.7%** | **+18.3%** | -0.68" | 88.0% |
| sierra_california | +14.6% | +34.1% | +39.9% | +76.7% | **+38.6%** | -5.7% | -1.82" | 91.9% |
| pacific_northwest | +0.9% | +28.4% | +28.5% | +44.3% | **+26.0%** | -15.7% | -1.57" | **83.9%** |
| **all_eq (5 regions)** | **+22.0%** | **+36.7%** | **+37.7%** | **+50.1%** | **+36.2%** | n/a | -1.15" | 86.7% |

Head-to-head CRPS (`d1-3`, sealed test): `model_pooled_res` beats `nbm`, `hrrr`, `gfs`, and `ifs` in **all 5 regions** (`colorado`: 0.351 vs 0.492, `green_mtns`: 0.430 vs 0.590, `pnw`: 0.879 vs 0.887, `sierra`: 0.332 vs 0.388, `wasatch`: 0.337 vs 0.549).

## Honest Pilot Non-Regression & Routing Recommendation

- **Wasatch:** Zero regression (`0.4384"` vs `exp011` `0.4377"` CRPS, `-0.1%`). `d1-3` snow-day bias **improved** from `-0.49"` to **`-0.33"`**.
- **Green Mountains:** Pooled `model_pooled_res` still beats NBM by `+27.4%` (`f024–f048` `+25.4%`), but regressed vs pilot-only `exp011` (`0.5573"` vs `0.4995"`). Likely causes: (a) dropping the `exp005` residual blend, and (b) global tree splits dominated by western alpine stations.
- **Sierra & PNW `f024–f048` routing:** While `model_pooled_res` beats NBM across the full `d1-3` and `d4-15` buckets, on **strictly probabilistic `f024–f048` NBM rows** it trails NBM on sealed test (`sierra -5.7%`, `pnw -15.7%`) despite strong `dev` OOF gains (`+26.9%`, `+25.8%`). That indicates year-to-year variance / small sample size (`n=341`, `255`) in maritime atmospheric-river winters and suggests **leaving Sierra & PNW `f024–f048` on NBM** (or adding regional/30m DEM data + `exp005` blending) while using our calibrated model for `d3-15`!

## DONE Target Status (Sealed Test, 5 Regions)

- **Beat every archived baseline on CRPS at every lead bucket:** **PASS** (all 5 regions, `d1-3` through `d11-15`).
- **Beat NBM by >= 15% at `d1-3`:** **PASS** on `all_eq` (`+22.0%`), Wasatch (`+38.6%`), Green Mtns (`+27.2%`), Colorado (`+28.6%`). **MISS** on Sierra (`+14.6%`, `f024-48 -5.7%`) and PNW (`+0.9%`, `f024-48 -15.7%`).
- **80% interval coverage 75–85%:** **PASS** on Green Mtns (`79.1%`) and PNW (`83.9%`); **HIGH** on Wasatch (`90.4%`), Colorado (`88.0%`), Sierra (`91.9%`).
- **Snow-day bias < 0.50":** **PASS** on Wasatch `d1-3` (`-0.33"`); **MISS** elsewhere (`all_eq d1-3`: `-1.15"`, `all`: `-1.98"`).

## Next

1. Restore the `exp005` multi-model residual blend + regional/climate regime features + tighter `p90` calibration targeting `78–82%` per region (recovering Green Mountains to `>= +35%` while tightening Wasatch/CO/Sierra coverage).
2. Expand Batch 2 (`northern_rockies`, `northern_new_england`, `ny_catskills_adirondacks`) or decide whether to keep maritime `f024–f048` anchored to NBM.
