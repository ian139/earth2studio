# Stage 3: NBM with an Honest Range, Everywhere

Uses **only 12Z NBM** (ready around `13:10 UTC`, the same time as the live site's forecast). Zero machine learning, zero extra models, zero added latency.

All 8 range variants were compared strictly on `dev_oof` (`WY2024–WY2026`, leave-one-water-year-out CV, 60 region×window slices). The single winner (`eb_rel_k60`) was then evaluated on `sealed_test` (`WY2023` + 49 unused stations, 1,000 7-day storm-block bootstrap resamples). Note: `sealed_test` was evaluated **twice** in Stage 3 (re-scored after fixing the `CAN*` ECCC `+1d` reporting-day bug), so this is not a strict single-opening test; Stage 5 reports the unseen winter (`WY2023`) separately from new stations (`WY2024–WY2026`). Monotonicity (`1d <= 3d <= 7d <= 11d` and `0 <= P10 <= P50 <= P90`) was enforced and verified at 0 violations.

## Input-Alignment Correction Applied Before Re-Scoring

After auditing `dev` residuals across all 15 regions, we caught that ECCC `CAN*` stations use a `06:00Z D..06:00Z D+1` climatological day stamped on `D` (overlapping 18 hours of `12Z D..12Z D+1`, just like `USW*` midnight stations). On `dev` `f024`, shifting `CAN*` by `+1d` raised correlation from `0.235 -> 0.746` and cut MAE by 41% (`0.675" -> 0.396"`), while `CA1*` CoCoRaHS Canada stayed `+0d` (`r = 0.758` vs `0.391`). Following Rule 2 and the data-correction rule, we fixed `nbm_version_check.py::build_aligned_daily_nbm` and re-scored all of Stage 3 cleanly. Canadian 1-day snow-day coverage immediately jumped from `32% -> 68%` (`bc_coast`), `35% -> 67%` (`canadian_rockies`), `44% -> 81%` (`quebec`), and `74% -> 85%` (`ontario`).

## Dev OOF Candidate Selection (60 region×window slices)

| Candidate | Description | Mean skill vs `site_current` | Min slice vs `site_current` | Mean skill vs raw `nbm` | 80% cov (all) | 80% cov (snow days) | `P50` 6"+ bias |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `global_err` | One pooled additive error table (v2-style) | `+9.87%` | `-6.41%` | `+31.28%` | `87.8%` | `76.4%` | `-4.15"` |
| `group_err` | 6 climate-group additive tables | `+11.14%` | `-3.24%` | `+32.17%` | `88.1%` | `76.0%` | `-4.06"` |
| `eb_k25` | Empirical-Bayes region→group (`k=25`) | `+11.80%` | `-0.30%` | `+32.68%` | `87.5%` | `74.7%` | `-4.04"` |
| `eb_k60` | Empirical-Bayes region→group (`k=60`) | `+11.85%` | `-0.22%` | `+32.73%` | `87.7%` | `75.0%` | `-4.05"` |
| `eb_k120` | Empirical-Bayes region→group (`k=120`) | `+11.84%` | `-0.25%` | `+32.72%` | `87.8%` | `75.3%` | `-4.05"` |
| `eb_p50_raw_k60` | EB additive quantiles, raw NBM `P50` unchanged | `+8.45%` | `-8.97%` | `+30.42%` | `87.7%` | `75.0%` | `-2.32"` |
| `eb_scale_k60` | 50/50 additive + magnitude-scaled EB | `+13.18%` | `+1.50%` | `+33.70%` | `87.7%` | `76.2%` | `-4.20"` |
| **`eb_rel_k60` (selected)** | **Magnitude-scaled EB (`k=60`, `err / max(0.5*sqrt(w), nbm)`)** | **`+13.44%`** | **`+1.26%`** | **`+33.88%`** | **`87.6%`** | **`76.2%`** | **`-4.34"`** |

Scaling error width by storm magnitude (`eb_rel_k60`) beat both global pooling and pure additive tables on every single slice (60/60 positive vs `site_current` on `dev_oof`).

## Stage 3 Sealed-Test Verdicts (15 Regions vs `site_current`, combined WY2023 + 49 new stations)

Result: **14 `better`, 1 `no clear difference` (`wasatch`), 0 `worse`, 0 `not enough data`.** Zero regions required full borrowing fallback (`is_borrowed=False` for all 15).

| Region | Verdict | Min `n_pairs` | Skill vs `site_current` (1d / 3d / 7d / 11d) | `eb_rel_k60` Snow-day 80% cov (1d / 3d / 7d / 11d) |
| --- | --- | ---: | --- | --- |
| `bc_coast` | **better** | 1,109 | `+14.9% / +9.5% / +3.7% / +1.8%` | `68% / 75% / 76% / 77%` |
| `canadian_rockies` | **better** | 803 | `+20.4% / +16.2% / +7.5% / +3.3%` | `67% / 70% / 72% / 77%` |
| `colorado_rockies` | **better** | 359 | `+19.4% / +15.5% / +9.6% / +7.2%` | `72% / 79% / 77% / 76%` |
| `green_mountains` | **better** | 190 | `+17.7% / +22.3% / +18.8% / +10.1%` | `71% / 87% / 88% / 83%` |
| `mid_atlantic_appalachians` | **better** | 896 | `+25.0% / +22.2% / +12.4% / +0.1%` | `81% / 78% / 80% / 84%` |
| `midwest_great_lakes` | **better** | 814 | `+18.6% / +10.8% / +2.2% / +1.3%` | `86% / 86% / 85% / 84%` |
| `northern_new_england` | **better** | 1,205 | `+24.1% / +20.9% / +10.2% / +4.1%` | `75% / 87% / 89% / 87%` |
| `northern_rockies` | **better** | 992 | `+13.3% / +9.2% / +11.7% / +10.4%` | `60% / 74% / 80% / 83%` |
| `ny_catskills_adirondacks` | **better** | 1,107 | `+25.8% / +20.1% / +7.7% / -2.4%` | `84% / 88% / 88% / 82%` |
| `ontario` | **better** | 719 | `+24.8% / +18.4% / +12.2% / +7.7%` | `85% / 85% / 85% / 85%` |
| `pacific_northwest` | **better** | 452 | `+17.7% / +11.4% / +6.0% / +5.3%` | `74% / 80% / 79% / 80%` |
| `quebec` | **better** | 754 | `+23.5% / +18.1% / +9.4% / +4.5%` | `81% / 81% / 87% / 84%` |
| `sierra_california` | **better** | 508 | `+30.0% / +20.8% / +14.2% / +10.8%` | `59% / 76% / 76% / 75%` |
| `southern_new_england` | **better** | 578 | `+38.1% / +27.2% / +15.3% / +9.5%` | `76% / 74% / 70% / 76%` |
| `wasatch` | **no clear difference** | 543 | `+16.5% / +7.2% / +7.9% / +4.2%` | `66% / 68% / 74% / 72%` |

Exact 95% storm-block bootstrap CIs for every region and window are in `snowfall/reports/stage3_verdicts.csv` and `snowfall/reports/stage3_range_scores.csv`.

## What Remains Weak (Targets for Stage 4)

1. **`P50` under-prediction on `6"+` days** is large across Western and Canadian mountains (for example `-9.26"` 1d in `wasatch`, `-8.48"` 1d in `northern_rockies`, `-7.75"` 1d in `bc_coast`, `-7.44"` 1d in `canadian_rockies`, `-5.87"` 1d in `pacific_northwest`, `-5.82"` 1d in `sierra_california`).
2. **1-day snow-day 80% coverage** is still too low in `bc_coast` (`32%`), `canadian_rockies` (`35%`), `quebec` (`44%`), `sierra_california` (`58%`), and `northern_rockies` (`60%`) because NBM misses small/moderate surprise snow days (`nbm < 0.15"`) on high terrain.
3. **`wasatch` 3d/7d/11d** CIs barely cross zero against `site_current` (`no clear difference`).

Full per-slice metrics are in `snowfall/reports/stage3_range_scores.csv` and `snowfall/reports/stage3_verdicts.csv`.
