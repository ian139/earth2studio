# Stage 2: Better Data (15-Region Coverage, Audits, and New Sealed Split)

Completed in branch `snowfall-v3`. All code lives in `snowfall/v3/` with zero machine-specific paths. No `v2` files, live-site modules, or `git stash` entries were modified.

## Summary

- **NBM CONUS grid coverage:** Verified on a real `blend.t12z.core.f024.co.grib2` file (`1597x2345`, lat `19.23..57.09`, lon `-138.37..-59.04`): **391/391 resorts** across all 15 regions (including `bc_coast` up to `55.37N` and `canadian_rockies`) lie inside the grid.
- **Station audit (`data_audit.py`):** Probed 826 GHCN-Daily stations (NOAA NCEI public domain, including ECCC `CA*` stations) and selected **240 DEM-verified, state-balanced stations** (16 per region, **335,086 daily `SNOW` rows** across WY2022–WY2026). All 43 previously scored stations from v1/v2 are preserved and restricted to `dev`.
- **Metadata QC caught:** Two CoCoRaHS feet-vs-meters elevation bugs were corrected against AWS Terrarium DEM (`US1MNWR0025` Saint Michael MN: `2,833 ft -> 948 ft`; `US1MAHD0057` East Longmeadow MA: `2,332 ft -> 246 ft`). Round-robin state selection ensured multi-state balance across `mid_atlantic_appalachians`, `midwest_great_lakes`, `northern_new_england`, `northern_rockies`, and `canadian_rockies`.
- **High-elevation stations found in GHCN-Daily:** `CAN01108906` Whistler Roundhouse (`6,020 ft`, 1.5 mi), `CAN01105658` Grouse Mtn Resort (`3,619 ft`, 0.2 mi), `CAN01128584` Vernon Silver Star Lodge (`5,202 ft`, 0.5 mi), `USW00014755` Mt. Washington NH (`6,272 ft`), `USC00273535` Gray Knob NH (`4,373 ft`), `USC00273860` Hermit Lake NH (`3,749 ft`), `USC00273856` Harvard Cabin NH (`3,484 ft`), `US1VTBN0012` Stamford VT (`2,238 ft`, highest active VT GHCN `SNOW` station), `USC00310645` Beech Mtn NC (`5,060 ft`), `USC00468308` Snowshoe WV (`4,802 ft`). Remaining median-summit gaps exist in `canadian_rockies` (`+2,093 ft`), `green_mountains` (`+1,391 ft`), `wasatch` (`+813 ft`), and `quebec` (`+98 ft`).
- **Source terms checked:** NOAA GHCN-Daily is public domain; NBM/HRRR/GFS/GEFS on AWS Open Data are public domain. No OpenSnow or Snow-Forecast scraping was used.

## 15-Region Coverage Table

| Region | Resorts | Med summit (ft) | Stations (prev/new) | Stn elev (ft) | Summit gap (ft) | Snow days | 6"+ days | Median offset vs 12Z (h) | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `bc_coast` | 12 | 5,280 | 16 (0/16) | 1,130–6,020 | -740 | 1,507 | 177 | +2.0 | `model+range` |
| `canadian_rockies` | 17 | 7,295 | 16 (0/16) | 2,214–5,202 | +2,093 | 1,274 | 109 | +1.0 | `model+range` |
| `colorado_rockies` | 39 | 11,258 | 16 (9/7) | 7,890–11,344 | -86 | 1,793 | 324 | +2.0 | `model+range` |
| `green_mountains` | 15 | 3,629 | 16 (12/4) | 1,341–2,238 | +1,391 | 1,981 | 289 | 0.0 | `model+range` |
| `mid_atlantic_appalachians` | 38 | 2,714 | 16 (0/16) | 1,214–6,493 | -3,779 | 1,055 | 127 | 0.0 | `model+range` |
| `midwest_great_lakes` | 75 | 1,169 | 16 (0/16) | 883–1,827 | -658 | 1,091 | 136 | +1.0 | `model+range` |
| `northern_new_england` | 28 | 2,080 | 16 (0/16) | 598–6,272 | -4,192 | 2,211 | 308 | 0.0 | `model+range` |
| `northern_rockies` | 34 | 7,920 | 16 (0/16) | 5,112–8,192 | -272 | 1,574 | 204 | +2.2 | `model+range` |
| `ny_catskills_adirondacks` | 33 | 1,865 | 16 (0/16) | 1,610–2,220 | -355 | 2,380 | 337 | 0.0 | `model+range` |
| `ontario` | 10 | 1,244 | 16 (0/16) | 699–1,436 | -192 | 2,127 | 247 | -1.0 | `model+range` |
| `pacific_northwest` | 20 | 5,806 | 16 (6/10) | 2,549–6,485 | -679 | 2,140 | 556 | +3.0 | `model+range` |
| `quebec` | 15 | 1,948 | 16 (0/16) | 251–1,850 | +98 | 1,845 | 194 | -1.0 | `model+range` |
| `sierra_california` | 27 | 8,483 | 16 (7/9) | 6,230–8,694 | -211 | 1,221 | 428 | +3.5 | `model+range` |
| `southern_new_england` | 17 | 1,056 | 16 (0/16) | 246–1,647 | -591 | 733 | 102 | 0.0 | `model+range` |
| `wasatch` | 11 | 9,553 | 16 (9/7) | 5,240–8,740 | +813 | 1,936 | 419 | +2.5 | `model+range` |

All 15 regions have sufficient direct `SNOW` observations across 5 winters (15–16 stations active in WY2023 and 102–556 `6"+` days per region) to fit both a regional range and test a model.

## Dense NBM Backfill and Version Comparability

Backfilled 12Z NBM every 3 days across WY2022–WY2026 (`2021-11-15..2026-04-30`, **280 cycles**, **726,240 rows**). Row-count auditing showed **274/280 cycles complete** and **6 partial cycles** (`2023-01-17` to `2023-02-01`, right after the NBM v4.1 operational cutover on Jan 17, 2023, containing only `f024` and `f048`).

| NBM version | Lead | `n_pairs` | MAE (in) | Bias (obs - NBM) | SD bias (in) | q10 / q90 err | `SNOWLVL` frac | Native `P50` frac |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `v4.0` (< 2023-01-17) | d1-3 | 46,938 | 0.563 | -0.024 | +1.180 | -0.827 / +0.591 | 0.277 | 0.000 |
| `v4.0` | d8-11 | 62,438 | 0.887 | -0.099 | +2.466 | -1.339 / +0.866 | 0.277 | 0.000 |
| `v4.1` (2023-01-17..2024-05-14) | d1-3 | 54,905 | 0.527 | +0.041 | +1.362 | -0.630 / +0.630 | 1.000 | 0.683 |
| `v4.1` | d8-11 | 69,417 | 0.770 | +0.045 | +2.810 | -1.024 / +0.866 | 1.000 | 0.000 |
| `v4.2` (2024-05-15..2025-05-18) | d1-3 | 34,371 | 0.564 | +0.016 | +1.162 | -0.630 / +0.787 | 1.000 | 0.668 |
| `v4.2` | d8-11 | 45,759 | 0.735 | +0.003 | +2.304 | -1.024 / +0.984 | 1.000 | 0.000 |
| `v4.3` (>= 2025-05-19) | d1-3 | 32,734 | 0.470 | -0.013 | +0.952 | -0.551 / +0.551 | 1.000 | 0.667 |
| `v4.3` | d8-11 | 43,470 | 0.730 | +0.002 | +2.611 | -1.024 / +0.906 | 1.000 | 0.000 |

**Decision:** `v4.0` (WY2022) lacks `SNOWLVL` (72% missing) and native f024–f048 quantiles (`0.000`) and has a distinct `d8-11` bias (`-0.099"` with `q10 = -1.339"` vs `+0.002"` to `+0.045"` and `q10 = -1.024"` in `v4.1–v4.3`). Therefore, **WY2022 is excluded from `dev`**, keeping `dev` homogeneous on NBM `v4.1–v4.3` (`WY2024–WY2026`).

## Reporting-Hour Alignment

Parsed exact observation times from `SNOW_ATTRIBUTES` (4th field). Most morning observers report `06:00–09:00` local (within `±4h` of `12Z`). Midnight-to-midnight `USW*` stations (`obs_hour_local >= 22.0`, stamped on `D` covering `05Z/06Z D .. 05Z/06Z D+1`) overlap 18–19 hours of `12Z D .. 12Z D+1` (`D+1 12Z`). Shifting `valid_end_utc` by `+1 day` for `obs_hour_local >= 22.0` is purely physical (zero peeking) and jumped f024 correlation from `0.112 -> 0.992` (Kansas City) and `0.221 -> 0.764` (Mt. Washington). Evening COOP observers (`16:00–19:00` local) straddle the 12h/12h split and are kept unshifted with `offset_vs_12z_h` recorded.

## New Sealed Test Split (`splits_v3.json`)

- **SHA256:** `316f34b600ed6528...`
- **Dev winters:** `WY2024, WY2025, WY2026` (all 43 previously used stations strictly dev-only).
- **Sealed winter:** `WY2023` (unused in v1/v2; rows where `WY2023 AND previously_used` are excluded from both splits so zero WY2023 weather enters `dev` and zero used stations enter `sealed_test`).
- **Sealed stations:** **49 unused stations** across all 15 regions (including Whistler Roundhouse `6,020 ft`, Vernon Silver Star Lodge `5,202 ft`, Mt. Washington `6,272 ft`, Stamford VT `2,238 ft`, Fairplay SW `10,220 ft`, Mt. LeConte `6,493 ft`, St. Malo QC `1,850 ft`).
