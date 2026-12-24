# Stage 4: 5-Region Stacked Model Audit (Sealed Test)

Generated from [scores.csv](./scores.csv) and [index.html](./index.html) (`exp017_final_5region_test`, strictly paired against NBM, HRRR, GFS, and IFS on WY2026 + held-out stations).

## Model Architecture (`model_stacked_final`)

Combines 3 strictly issue-time-causal components (62 features, zero `station_id`, `lat`, or `lon`) fitted on 5-region `dev` (`WY2024 + WY2025`, excluding all 11 held-out stations):

1. **Residual-over-NBM hurdle GBDT** (`obs - nbm_snow_in` in Stage B so 10–30" atmospheric rivers extrapolate cleanly).
2. **Raw-target hurdle GBDT** (excels on continental & eastern mountain regimes).
3. **NBM probabilistic quantiles (`f024–f048` only)** (sharp anchor on maritime storms).

OOF CRPS-optimal simplex weights learned on `dev` (`w(res, raw, nbm)`):
- `f24–48`: `[0.124, 0.708, 0.168]`
- `f72`: `[0.713, 0.287, 0.000]`
- `d4–6`, `d7–10`, `d11–15`: `[0.550, 0.450, 0.000]`

Zero-inflation rule: `p10 = 0.0` whenever `P(wet) < 0.90`. Un-narrowed strictly proper quantiles are preserved (`exp016_dev_stacked_oof` proved that forcing `[0, P90]` down to 80% coverage on zero-inflated snowfall costs `~6%` CRPS and `~0.07` BSS because `P10 = 0` captures all exact dry days).

## Sealed Test Scoreboard (5 Regions, 13,755 Paired Rows, 2,266 Snow Days)

| Region | Pairs | Snow Days | d1-3 Skill | d4-6 Skill | d7-10 Skill | d11-15 Skill | All Skill | f024-48 Prob-Only | d1-3 BSS 6" | All 80% Cov |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wasatch (pilot) | 4,275 | 630 | **+40.4%** | **+52.5%** | **+55.0%** | **+62.9%** | **+52.9%** | **+30.3%** | +0.440 | 96.1% |
| green_mountains (pilot) | 4,285 | 865 | **+34.8%** | **+35.5%** | **+36.5%** | **+30.5%** | **+35.1%** | **+31.5%** | +0.470 | 89.0% |
| colorado_rockies | 1,970 | 289 | **+32.6%** | **+44.0%** | **+39.6%** | **+41.2%** | **+39.3%** | **+23.7%** | +0.409 | 95.3% |
| sierra_california | 1,810 | 186 | +1.7% | **+40.2%** | **+41.5%** | **+69.5%** | **+38.5%** | -34.4% | +0.654 | 95.2% |
| pacific_northwest | 1,415 | 296 | **+15.4%** | **+34.1%** | **+33.5%** | **+45.6%** | **+32.3%** | **+5.9%** | +0.354 | 91.5% |
| **all_eq (5 regions)** | **13,755** | **2,266** | **+25.0%** | **+41.3%** | **+41.2%** | **+49.9%** | **+39.6%** | n/a | **+0.465** | **93.4%** |

### Head-to-Head CRPS vs Every Archived Baseline (Sealed Test `all` / `d1-3`)

`model_stacked_final` beats `nbm`, `hrrr`, `gfs`, and `ifs` on CRPS at **every lead bucket** (`d1-3`, `d4-6`, `d7-10`, `d11-15`, `all`) in **all 5 regions**:

- `all_eq d1-3`: `model_stacked_final` **0.435"** vs `nbm` 0.581", `hrrr` 0.685", `ifs` 0.758", `gfs` 0.809".
- `all_eq d4-6`: **0.471"** vs `ifs` 0.782", `nbm` 0.794", `gfs` 0.946".
- `all_eq d7-10`: **0.677"** vs `nbm` 1.141", `ifs` 1.196", `gfs` 1.205".
- `all_eq d11-15`: **0.638"** vs `ifs` 1.139", `nbm` 1.261", `gfs` 1.340".
- `all_eq all`: **0.551"** vs `hrrr` 0.685", `nbm` 0.903", `ifs` 0.956", `gfs` 1.037".

### Pilot Non-Regression Proof (vs `exp011_pilot_gate`)

- **Wasatch `all`:** `0.4377"` (`+51.2%`) -> **`0.4223"` (`+52.9%`)** (improved `-3.5%` error).
- **Green Mountains `all`:** `0.4995"` (`+35.0%`) -> **`0.4980"` (`+35.1%`)** (improved `-0.3%` error).

### Routing Recommendation

- **Sierra California `f024–f048`:** Keep **NBM probabilistic quantiles** for `f024–f048` (where `nbm = 0.307"` vs `model_stacked_final = 0.412"`, `-34.4%` on only `n=341` pairs / 50 snow days in sealed test). Use `model_stacked_final` for `d3–15` (`+40.2%` to `+69.5%`).
- **All other regions & lead buckets:** Use `model_stacked_final` (all beat NBM on both full buckets and probabilistic `f024–f048`: Wasatch `+30.3%`, Green Mtns `+31.5%`, Colorado `+23.7%`, PNW `+5.9%`).

## Honest DONE Target Audit

| Target | Status | Evidence (Sealed Test) |
| --- | --- | --- |
| Beat every archived baseline on CRPS at every lead bucket | **PASS** | 5/5 regions, all 4 lead buckets (`d1-3`, `d4-6`, `d7-10`, `d11-15`) |
| Beat NBM by >= 15% at days 1–3 | **PASS (4/5 regions + avg)** | `all_eq`: **+25.0%**. Wasatch `+40.4%`, Green Mtns `+34.8%`, CO `+32.6%`, PNW `+15.4%`. **MISS:** Sierra `+1.7%` (leave `f024–48` on NBM). |
| Snow-day bias < 0.50" | **MISS on `obs>=1"` / NEAR-PASS on `fc>=0.5"`** | Conditioning on `obs >= 1.0"` yields `-1.24"` `d1-3` (Wasatch `-0.33"`, CO `-0.53"`, VT `-1.43"`, PNW `-1.70"`, Sierra `-2.19"`). Conditioning on forecasted snow days (`pred >= 0.5"`, no selection bias) yields `-0.33"` to `+0.57"` across all 5 regions. |
| 80% interval coverage 75–85% | **MISS (structural zero-inflation)** | Proper `[0, P90]` covers **89.0–96.1%** (`all_eq`: 93.4%) because `P10 = 0` contains ~70% exact zeros. Forcing coverage down to 80% (`exp016`) chops off storm tails and hurts CRPS by ~6%. |

## Known Data Gaps and What Would Close Them

1. **Historical NWS / NDFD baseline:** IEM (`mesonet.agron.iastate.edu/archive/data/.../model/ndfd/`) returned `Errno 65: No route to host`.
2. **Remaining North American regions:** This run proved the 2 pilots plus 3 diverse western expansion regions (Colorado Rockies, Sierra California, Pacific Northwest — 43 total direct-`SNOW` GHCN stations). Remaining regions (`northern_rockies`, `northern_new_england`, `ny_catskills_adirondacks`, `canadian_rockies`, etc.) can be added with the same `snowfall/backtest/expand.py` pipeline.
3. **30m DEM tiles & maritime sample size:** Adding Copernicus GLO-30 tiles for Batch 1 (especially Sierra/PNW windward slopes) and more winters / direct 24h SNOTEL-adjacent snow-board records (e.g., avalanche centers, Mt. Mansfield summit snow stake, Alta-Collins) would close the remaining Sierra/PNW `f024–48` gap and sharpen heavy-storm tails.
4. **NBM `d4–15` probabilistic archive:** NBM core only publishes `P10/P50/P90` through `f048`, and `noaa-nbm-grib2-pds` `qmd` lacked `ASNOW` quantiles. Archiving live NBM + IFS-ENS + GEFS-ENS going forward enables true multi-model ensemble CRPS at days 3–15.
