# Stage 3: NBM with an Honest Range, Everywhere

Uses **only 12Z NBM** (ready around `13:10 UTC`, the same time as the live site's forecast). Zero machine learning, zero extra models, zero added latency.

All 8 range variants were compared strictly on `dev_oof` (`WY2024–WY2026`, leave-one-water-year-out CV, 60 region×window slices). The single winner (`eb_rel_k60`) was then opened **once** on the sealed test set (`WY2023` + 49 unused stations, 1,000 7-day storm-block bootstrap resamples). Monotonicity (`1d <= 3d <= 7d <= 11d` and `0 <= P10 <= P50 <= P90`) was enforced and verified at 0 violations.

## Dev OOF Candidate Selection (60 region×window slices)

| Candidate | Description | Mean skill vs `site_current` | Min slice vs `site_current` | Mean skill vs raw `nbm` | 80% cov (all) | 80% cov (snow days) | `P50` 6"+ bias |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `global_err` | One pooled additive error table (v2-style) | `+9.64%` | `-7.45%` | `+31.30%` | `87.6%` | `75.0%` | `-4.52"` |
| `group_err` | 6 climate-group additive tables | `+11.10%` | `-2.80%` | `+32.34%` | `87.8%` | `74.4%` | `-4.42"` |
| `eb_k25` | Empirical-Bayes region→group (`k=25`) | `+11.88%` | `-0.26%` | `+32.96%` | `87.5%` | `73.1%` | `-4.38"` |
| `eb_k60` | Empirical-Bayes region→group (`k=60`) | `+11.92%` | `-0.10%` | `+33.00%` | `87.7%` | `73.5%` | `-4.39"` |
| `eb_k120` | Empirical-Bayes region→group (`k=120`) | `+11.87%` | `-0.03%` | `+32.96%` | `87.7%` | `73.8%` | `-4.40"` |
| `eb_p50_raw_k60` | EB additive quantiles, raw NBM `P50` unchanged | `+7.96%` | `-9.21%` | `+30.28%` | `87.7%` | `73.5%` | `-2.62"` |
| `eb_scale_k60` | 50/50 additive + magnitude-scaled EB | `+13.21%` | `+1.50%` | `+33.92%` | `87.7%` | `74.7%` | `-4.56"` |
| **`eb_rel_k60` (selected)** | **Magnitude-scaled EB (`k=60`, `err / max(0.5*sqrt(w), nbm)`)** | **`+13.42%`** | **`+1.27%`** | **`+34.06%`** | **`87.6%`** | **`74.7%`** | **`-4.72"`** |

Scaling error width by storm magnitude (`eb_rel_k60`) beat both global pooling and pure additive tables on every single slice (60/60 positive vs `site_current` on `dev_oof`).

## One-Shot Sealed Test Verdicts (15 Regions vs `site_current`)

Result: **14 `better`, 1 `no clear difference` (`wasatch`), 0 `worse`, 0 `not enough data`.** Zero regions required full borrowing fallback (`is_borrowed=False` for all 15).

| Region | Verdict | Min `n_pairs` | Skill vs `site_current` (1d / 3d / 7d / 11d) | 95% CI (1d / 3d / 7d / 11d) | Snow-day 80% cov (site → `eb_rel_k60`) |
| --- | --- | ---: | --- | --- | --- |
| `bc_coast` | **better** | 1,110 | `+21.1% / +10.3% / +5.2% / +2.3%` | `[+15.0,+27.4] / [+5.4,+14.9] / [-1.0,+11.0] / [-7.6,+10.6]` | `15/43/63/71%` → `32/68/73/78%` |
| `canadian_rockies` | **better** | 803 | `+14.8% / +16.0% / +6.3% / +3.4%` | `[+7.3,+22.0] / [+12.4,+19.5] / [+1.4,+11.2] / [-1.4,+8.5]` | `25/38/60/68%` → `35/63/72/75%` |
| `colorado_rockies` | **better** | 359 | `+19.5% / +15.5% / +9.6% / +7.2%` | `[+9.6,+27.2] / [+5.7,+24.5] / [+5.1,+13.6] / [+2.3,+12.0]` | `36/45/52/59%` → `72/79/77/76%` |
| `green_mountains` | **better** | 190 | `+18.3% / +22.4% / +18.8% / +10.0%` | `[+3.4,+29.1] / [+9.2,+36.1] / [+5.0,+30.7] / [-11.9,+24.3]` | `25/32/46/62%` → `71/87/88/83%` |
| `mid_atlantic_appalachians` | **better** | 896 | `+25.5% / +22.2% / +12.5% / +0.1%` | `[+17.1,+31.8] / [+14.2,+29.5] / [+7.7,+17.2] / [-8.8,+7.5]` | `18/36/41/49%` → `81/78/80/84%` |
| `midwest_great_lakes` | **better** | 814 | `+18.3% / +11.1% / +2.3% / +1.3%` | `[+11.3,+24.8] / [+6.4,+15.0] / [-2.3,+6.9] / [-4.0,+6.4]` | `50/58/66/66%` → `86/88/86/84%` |
| `northern_new_england` | **better** | 1,205 | `+24.7% / +20.9% / +10.2% / +4.1%` | `[+17.3,+32.0] / [+13.0,+28.6] / [+5.0,+14.9] / [-1.2,+9.4]` | `39/49/70/77%` → `76/87/89/87%` |
| `northern_rockies` | **better** | 992 | `+13.3% / +9.2% / +11.7% / +10.4%` | `[+5.6,+20.2] / [+4.5,+13.5] / [+6.9,+16.1] / [+5.5,+14.8]` | `36/61/74/80%` → `60/74/80/83%` |
| `ny_catskills_adirondacks` | **better** | 1,107 | `+26.2% / +20.1% / +7.8% / -2.4%` | `[+17.3,+33.8] / [+10.3,+28.4] / [-3.3,+17.5] / [-14.9,+9.3]` | `30/42/58/67%` → `85/88/88/82%` |
| `ontario` | **better** | 720 | `+19.7% / +14.6% / +10.8% / +6.2%` | `[+12.4,+25.7] / [+10.3,+18.7] / [+7.2,+14.3] / [-0.1,+11.3]` | `34/48/60/70%` → `74/79/86/84%` |
| `pacific_northwest` | **better** | 452 | `+16.9% / +11.3% / +6.0% / +5.4%` | `[+6.9,+25.4] / [+2.7,+20.0] / [+0.2,+10.8] / [-2.3,+12.8]` | `38/55/62/68%` → `73/81/80/80%` |
| `quebec` | **better** | 750 | `+17.3% / +17.5% / +9.3% / +3.6%` | `[+8.8,+25.9] / [+12.2,+23.0] / [+4.1,+13.7] / [-2.5,+9.1]` | `27/50/69/77%` → `44/77/87/84%` |
| `sierra_california` | **better** | 508 | `+29.9% / +20.8% / +14.2% / +10.8%` | `[+15.8,+39.5] / [+11.1,+30.9] / [+7.3,+22.4] / [+3.9,+18.3]` | `32/48/62/64%` → `58/76/76/75%` |
| `southern_new_england` | **better** | 578 | `+35.6% / +26.7% / +15.3% / +9.5%` | `[+22.6,+44.1] / [+14.8,+38.6] / [+6.7,+23.6] / [+2.9,+17.3]` | `25/28/40/56%` → `74/74/70/76%` |
| `wasatch` | **no clear difference** | 543 | `+16.6% / +7.2% / +7.9% / +4.2%` | `[+8.9,+26.1] / [-0.4,+14.6] / [-2.2,+19.0] / [-5.2,+14.7]` | `31/55/72/78%` → `66/68/74/72%` |

## What Remains Weak (Targets for Stage 4)

1. **`P50` under-prediction on `6"+` days** is large across Western and Canadian mountains (for example `-9.26"` 1d in `wasatch`, `-8.48"` 1d in `northern_rockies`, `-7.75"` 1d in `bc_coast`, `-7.44"` 1d in `canadian_rockies`, `-5.87"` 1d in `pacific_northwest`, `-5.82"` 1d in `sierra_california`).
2. **1-day snow-day 80% coverage** is still too low in `bc_coast` (`32%`), `canadian_rockies` (`35%`), `quebec` (`44%`), `sierra_california` (`58%`), and `northern_rockies` (`60%`) because NBM misses small/moderate surprise snow days (`nbm < 0.15"`) on high terrain.
3. **`wasatch` 3d/7d/11d** CIs barely cross zero against `site_current` (`no clear difference`).

Full per-slice metrics are in `snowfall/reports/stage3_range_scores.csv` and `snowfall/reports/stage3_verdicts.csv`.
