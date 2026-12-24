# Stage 1: Pilot Scoreboard Built

Generated from [scores.csv](./scores.csv) and [index.html](./index.html) (`exp000_baseline`, commit recorded in `scores.csv`).

## Truth Audit and Frozen Definition

- **Truth element:** Direct 24h measured new snow (`SNOW`) from NOAA GHCN-Daily (`/access/{sid}.csv`), converted from mm to inches (`/ 25.4`).
- **QC rules (frozen):** Keep rows where `SNOW` is finite, `0 <= SNOW <= 60.0"`, and GHCN `SNOW_ATTRIBUTES` quality flag is blank. Valid interval end is `DATE 12:00:00Z`. Snow day is `obs_snow_in >= 1.0"`.
- **Pilot station catalog (21 stations, 15,899 QC-passed rows, 1,762 snow days):**
  - **Wasatch (9 stations, 5,940 to 8,740 ft):** `USC00427846`, `USC00420072`, `US1UTWS0008`, `USC00426644`, `US1UTSM0012`, `USC00427942`, `USC00424467`, `US1UTSM0011`, `USC00429165`.
  - **Green Mountains (12 stations, 1,341 to 2,036 ft):** `US1VTOL0012`, `US1VTWS0023`, `US1VTWR0017`, `US1VTWS0041`, `US1VTBN0003`, `US1VTWR0006`, `US1VTWH0019`, `USC00436335`, `US1VTWS0022`, `US1VTRT0028`, `USC00434748`, `USC00437612`.
- **Audited exclusions (zero direct `SNOW` observations):**
  - Wasatch SNOTEL (`766/366/814/820/332:UT:SNTL`): only `SNWD` (net depth change affected by settling/melt) and `WTEQ` (SWE).
  - Mt. Mansfield (`GHCN:USC00435416`, 3,950 ft): zero `SNOW` observations in 2020 to 2026; only `SNWD` and partial `PRCP`.
  - VT SCAN (`2041:VT:SCAN`, `2042:VT:SCAN`): zero `SNOW` and zero SWE observations.

## Frozen Dev / Sealed Test Splits

Defined in `snowfall/data/backtest/splits.json` (winter months Nov 1 to Apr 30):

- **Held-out stations (sealed across all winters):** `USC00427846`, `USC00426644` (Wasatch); `US1VTWS0041`, `US1VTWR0006`, `USC00437612` (Green Mountains).
- **Dev:** WY2024 and WY2025, excluding held-out stations (Wasatch: 7 stations, 2,292 rows, 464 snow days; Green Mountains: 9 stations, 2,598 rows, 458 snow days).
- **Sealed Test:** WY2026 (all stations) plus the 5 held-out stations across all winters (Wasatch: 9 stations, 2,225 rows, 318 snow days; Green Mountains: 11 stations, 2,189 rows, 446 snow days).

## Archived Baselines and Gaps

All forecasts are 12Z issue-time-causal cycles cached in `snowfall/data/backtest/forecasts/`:

- **NBM** (`noaa-nbm-grib2-pds`, 2.5 km): 105 cycles, 24,255 rows (`f024..f264`, P10/P50/P90 through `f048`, deterministic `f072..f264`).
- **HRRR** (`noaa-hrrr-bdp-pds`, 3 km): 183 cycles, 7,686 rows (`f024`, `f048`).
- **GFS** (`noaa-gfs-bdp-pds`, 0.25°): 105 cycles, 33,075 rows (`f024..f360` with `t850/t700/rh700/u700/v700/w700`).
- **IFS** (`storage.googleapis.com/ecmwf-open-data`, 0.25°): 75 post-2024-02-29 cycles, 17,913 rows (`oper f024..f240`, `enfo cf f264`).
- **prod_current:** Faithful replay of `snowfall/conus/resorts.py::_elevation_scale` applied to NBM.
- **NWS / NDFD gap:** AWS `ecmwf-forecasts` returned frequent 503s (worked around via GCS mirror). Historical NDFD on IEM (`mesonet.agron.iastate.edu/archive/data/.../model/ndfd/`) returned `Errno 65: No route to host`. No historical NDFD baseline is currently archived.

## Stage 1 Baseline Scores (`pilot_eq`: equal weight Wasatch and Green Mountains)

| Split | Lead | Model | Pairs | Snow Days | CRPS (") | Skill vs NBM | MAE (") | Bias (") | Snow-Day Bias (") | 80% Cov |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | d1-3 | nbm | 2,956 | 522 | 0.580 | 0.0% | 0.640 | -0.076 | -1.282 | 79.9% |
| dev | d1-3 | prod_current | 2,956 | 522 | 0.578 | -1.0% | 0.629 | -0.150 | -1.559 | 78.7% |
| dev | d1-3 | hrrr | 1,973 | 337 | 0.591 | -17.5% | 0.591 | +0.044 | -0.392 | n/a |
| dev | d1-3 | gfs | 2,956 | 522 | 0.743 | -31.2% | 0.743 | -0.170 | -1.736 | n/a |
| dev | d1-3 | ifs | 1,600 | 299 | 0.683 | -21.9% | 0.683 | +0.014 | -1.242 | n/a |
| dev | d4-6 | nbm | 2,922 | 571 | 0.884 | 0.0% | 0.884 | -0.040 | -1.652 | n/a |
| dev | d4-6 | ifs | 1,567 | 292 | 0.860 | +1.1% | 0.860 | -0.104 | -2.112 | n/a |
| dev | all | nbm | 10,667 | 1,984 | 0.855 | 0.0% | 0.872 | -0.020 | -1.852 | 79.9% |
| dev | all | prod_current | 10,667 | 1,984 | 0.825 | +3.0% | 0.839 | -0.114 | -2.088 | 78.7% |
| test | d1-3 | nbm | 2,392 | 424 | 0.570 | 0.0% | 0.637 | +0.016 | -0.683 | 79.0% |
| test | d1-3 | prod_current | 2,392 | 424 | 0.566 | +0.9% | 0.619 | -0.067 | -1.002 | 78.3% |
| test | d1-3 | hrrr | 1,596 | 260 | 0.566 | -23.4% | 0.566 | +0.136 | -0.088 | n/a |
| test | all | nbm | 8,560 | 1,495 | 0.832 | 0.0% | 0.851 | +0.055 | -1.505 | 79.0% |
| test | all | prod_current | 8,560 | 1,495 | 0.798 | +4.0% | 0.813 | -0.041 | -1.748 | 78.3% |

Pair alignment check: `prod_current` matches `nbm` `n_pairs` identically in every `(split, region, lead_bucket)` cell.

## Error Diagnosis (dev d1-3)

1. **Green Mountains SLR / phase collapse:** Observed snow-day mean is `3.68"` on `0.40"` liquid (`9.2:1`), while NBM predicts `1.82"` on `0.32"` liquid (`5.7:1`). Only 20% of the shortfall is QPF; the bulk is rain/snow phase and SLR under-prediction (snow-day bias `-1.85"` at `d1-3`, `-2.60"` at `d4-6`, `-4.02"` at `d11-15`).
2. **Wasatch dry-day false alarms vs Alta snow-day shortfall:** NBM averages `+0.25"` on zero-snow days (`13.7%` false-alarm rate `> 0.5"`), masking its `-0.71"` snow-day bias (`-1.35"` at Alta, where the NBM/HRRR cell sits 899 ft higher than the COOP gauge). `prod_current` hurts Green Mountains on `d1-3` (`-6.5%` dev, `-3.5%` test) and only accidentally helps Wasatch by scaling down below resort `mid_ft`.
3. **HRRR and IFS carry complementary signal:** HRRR achieves `-0.39"` snow-day bias on dev (`-0.09"` test) and beats NBM on `d1-3` MAE (`0.591"` vs `0.640"`), losing on CRPS only because it is deterministic. IFS already beats NBM at `d4-6` dev (`+1.1%`).

## Next (Step 2)

1. Build the Step 2 experiment harness under `snowfall/backtest/experiments.py` scoring strictly on `dev` with paired bootstrap CIs vs `nbm` and `prod_current`.
2. Test in order:
   - Fix `Δz` reference from resort `mid_ft` to source grid-cell elevation + wet-bulb rain/snow phase & SLR physics (targets Green Mountains `5.7:1` vs `9.2:1` collapse).
   - Add probabilistic spread calibration for `d4-15` (currently deterministic NBM has no P10/P50/P90 past `f048`, leaving huge CRPS upside against fair-CRPS!).
   - Blend HRRR (`d1-2`) + IFS (`d1-10`) + GFS (`d1-15`) into NBM inside a calibrated multi-model ensemble.
   - Train a leakage-free observation-anchored residual model (`Δz`, QPF, T2m, SLR, snow level, wind, sounding features, region, lead bucket) evaluated on dev CV before running the sealed test gate.
