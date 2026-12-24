# Stage 2: Pilot Gate Evaluated (PASSED)

Generated from [scores.csv](./scores.csv) and [index.html](./index.html) (`exp011_pilot_gate`, single dev winner `model_exp010` evaluated once on sealed `test`).

## What Changed From Stage 1

All modeling used strictly issue-time-causal features (62 features, zero `station_id`, `lat`, or `lon`) and out-of-fold leave-one-water-year-out CV on `dev` (WY2024–WY2025, excluding 5 held-out stations).

- **Winning architecture (`model_exp010` / `model_pilot_gate`):**
  - 75% two-stage zero-inflated hurdle GBDT (`HistGradientBoostingClassifier` for `P(snow >= 0.1")` + conditional quantile `HistGradientBoostingRegressor` across `[0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95]`) using NBM, HRRR, GFS, IFS, grid-cell `dz`, wet-bulb `Tw`, 700 hPa soundings (`t700/rh700/u700/v700/w700/dgz`), physics snowfall (`QPF * p_snow(Tw) * SLR`), wind/compaction, and 30m Copernicus GLO-30 DEM terrain features (`slope`, `aspect`, `shelter_m`, `upslope_700`).
  - 25% `exp005` empirical-residual quantile ensemble built on an OOF lead-dependent simplex blend of NBM + physics + HRRR + IFS + GFS.
  - OOF per-lead-bucket spread calibration targeting 80% empirical coverage, plus log-smearing conditional expectation point forecast blended with `exp005`.
- **What did not beat the winner / was discarded:**
  - `exp001_grid_elev_scale` alone was neutral (`-0.9%` `d1-3`, `+0.8%` `all`).
  - `exp004_multimodel_blend` deterministic improved MAE (`0.623"` vs `0.640"` `d1-3`) but lost on CRPS without spread calibration (`-6.5%` `d1-3`).
  - `exp006_ml_quantile_gbdt` (single-stage) trailed the hurdle architecture (`+16.6%` vs `+28.2%` `d1-3` dev) and was over-wide (`90.0%` coverage).
  - `exp009_calibrated_spread` alone fixed coverage (`78.5%`) but cost CRPS (`+24.6%` vs `+29.7%` `d1-3` dev); blending with `exp005` in `exp010` recovered full CRPS and hit `82.1%` dev coverage.

## Sealed Test Pilot Gate Results (WY2026 + 5 Held-Out Stations)

Every cell below is strictly paired against `nbm` on identical `(station_id, init_time_utc, valid_end_utc)` rows (`n_pairs` verified equal and non-zero).

| Region | Lead | Pairs | Snow Days | Model CRPS (") | NBM CRPS (") | Skill vs NBM | 95% CI | MAE (") | Bias (") | SD Bias (") | BSS 6" | 80% Cov |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| wasatch | d1-3 | 1,191 | 183 | 0.328 | 0.549 | **+40.2%** | [+31.2%, +48.3%] | 0.539 | +0.156 | -0.487 | +0.468 | 90.3% |
| green_mountains | d1-3 | 1,201 | 241 | 0.380 | 0.590 | **+35.6%** | [+27.4%, +41.7%] | 0.544 | -0.152 | -1.458 | +0.447 | 82.3% |
| **pilot_eq** | **d1-3** | **2,392** | **424** | **0.354** | **0.570** | **+37.9%** | **[+29.3%, +45.0%]** | **0.541** | **+0.002** | **-0.973** | **+0.458** | **86.3%** |
| pilot_eq | d4-6 | 2,336 | 400 | 0.425 | 0.763 | +43.4% | [+38.0%, +48.2%] | 0.659 | +0.012 | -1.450 | +0.293 | 83.5% |
| pilot_eq | d7-10 | 3,082 | 541 | 0.544 | 0.993 | +44.3% | [+39.4%, +49.4%] | 0.844 | -0.014 | -2.172 | +0.146 | 82.8% |
| pilot_eq | d11-15 | 750 | 130 | 0.661 | 1.224 | +44.9% | [+39.1%, +51.7%] | 1.031 | +0.040 | -2.556 | +0.082 | 83.6% |
| **pilot_eq** | **all** | **8,560** | **1,495** | **0.469** | **0.832** | **+43.1%** | **[+39.9%, +46.2%]** | **0.725** | **+0.002** | **-1.671** | **+0.266** | **84.0%** |

Head-to-head CRPS (`pilot_eq`, sealed test) vs every archived baseline:

| Lead | `model_pilot_gate` | `prod_current` | `nbm` | `hrrr` | `ifs` | `gfs` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| d1-3 | **0.354** | 0.566 | 0.570 | 0.566 | 0.696 | 0.732 |
| d4-6 | **0.425** | 0.730 | 0.763 | n/a | 0.751 | 0.861 |
| d7-10 | **0.544** | 0.938 | 0.993 | n/a | 0.984 | 1.091 |
| d11-15 | **0.661** | 1.170 | 1.224 | n/a | 1.194 | 1.278 |
| all | **0.469** | 0.798 | 0.832 | 0.566 | 0.858 | 0.944 |

## Non-Vacuous Checks and Leakage Audit

1. **Strictly probabilistic NBM rows only (`f024–f048`, sealed test, `n=1,596`):**
   - Wasatch: NBM `0.415"` -> `model_pilot_gate` **`0.291"` (+30.0%)**.
   - Green Mountains: NBM `0.510"` -> `model_pilot_gate` **`0.332"` (+34.8%)**.
   - Combined: NBM `0.463"` -> `model_pilot_gate` **`0.312"` (+32.7%)**.
2. **Temporal vs spatial generalization (`d1-3`, sealed test):**
   - `WY2026` future winter only: Wasatch **`+33.7%`** (`f024-48 +14.2%`, MAE `+8.0%`), Green Mountains **`+33.5%`** (`f024-48 +37.7%`, MAE `+5.8%`).
   - Held-out stations (WY2024–2025): Wasatch **`+46.3%`** (`f024-48 +41.5%`, MAE `+27.9%`), Green Mountains **`+39.0%`** (`f024-48 +30.7%`, MAE `+20.9%`).
3. **Feature audit:** 62 issue-time features; zero forbidden columns (`obs_*`, `split`, `station_id`, `lat`, `lon`, `water_year`, timestamps).
4. **NDFD note:** Historical NDFD on IEM remained unreachable (`Errno 65: No route to host`), so the Pilot Gate is proven against NBM, HRRR, GFS, IFS, and `prod_current`.

## Pilot Gate and DONE Target Status

- **Pilot Gate (both pilots separately beat NBM on sealed test):** **PASS** (Wasatch `+40.2%` `d1-3` / `+51.2%` `all`; Green Mountains `+35.6%` `d1-3` / `+35.0%` `all`).
- **Beat every archived baseline on CRPS at every lead bucket:** **PASS**.
- **Beat NBM by >= 15% at days 1–3:** **PASS** (`+37.9%` overall, `+32.7%` on probabilistic-only `f024–f048`).
- **80% interval coverage 75–85%:** **PASS overall** (`84.0%` `all`, `83.5%` `d4-6`, `82.8%` `d7-10`, `83.6%` `d11-15`), **MARGINAL on `d1-3`** (`86.3%`, driven by Wasatch `90.3%` zero-inflation).
- **Snow-day bias < 0.50":** **MISS (open gap)** (`-0.97"` `d1-3`, `-1.67"` `all`; Wasatch `d1-3` passes at `-0.49"`, Green Mountains `d1-3` is `-1.46"`). Overall unconditional bias is `+0.002"`.

## Next (Step 3: Expansion)

1. Expand in small North American batches (starting with **Batch 1: Colorado Rockies + Pacific Northwest** or **Sierra + Northern Rockies**), pulling GHCN-Daily direct `SNOW` stations and freezing each region's own sealed test.
2. Score each new region **zero-shot** with `model_pilot_gate` (trained only on pilots) before tuning on it, so we measure true geographic transfer.
3. Also target cutting Green Mountains snow-day bias (`-1.46"` -> `< 0.50"`) and tightening Wasatch `d1-3` coverage (`90.3%` -> `75–85%`) without regressing either pilot.
