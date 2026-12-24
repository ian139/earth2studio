# Stage 6: Frozen Model v2 (Pre-Trial Fixes)

Frozen at `2026-12-24T21:38Z` before starting the prospective live trial. Nothing in production (`snowfall/conus/resorts.py`, `snowfall/serve/`, or `../ski-tracker`) was modified. The `v1` live forecast from `2026-12-24 12Z` (`snowfall/data/backtest/live_forward/forecasts/20261224T12Z.parquet`, 29,979 bytes) remains untouched and separate from `v2`.

## What changed from v1 to v2

1. **Cumulative monotonicity (`1d <= 3d <= 7d <= 11d` and `0 <= P10 <= P50 <= P90`).** Added `enforce_window_monotonicity` in `snowfall/backtest/windows.py` and applied it in both evaluation and live issuance across `snow_in`, `P10`, `P50`, and `P90` (including `nbm_err_range` and `routed_*` columns). Unit-tested in `snowfall/backtest/test_v2.py` and verified at 0 violations on `forecasts_v2/20261224T12Z.parquet` (172 rows across 43 stations).
2. **Distributional big-storm fix.** When `nbm_total_in >= 3.0"`, the storm anchor (`storm_weight = 0.50`, selected on `dev_oof`) now shifts `P50`, `P90`, and wet `P10` (`prob_wet >= 0.90`) upward together with `snow_in`. Days with `nbm_total_in < 3.0"` remain untouched, and exact zero-inflation (`P10 = 0` when `prob_wet < 0.90`) is preserved.
3. **Pacific Northwest routed to NBM.** `MODEL_REGIONS` is now `("wasatch", "green_mountains")`. `pacific_northwest`, `colorado_rockies`, and `sierra_california` route to `nbm` (+ empirical error range).
4. **Added `site_current` to every comparison.** `snowfall/backtest/site_current.py` replays the live site formula from `snowfall/conus/nbm_ingest.py:664-722` and `snowfall/conus/resorts.py:139-160` (native `f024-f048` quantiles, synthetic `sigma_rel_base * sqrt(lead_hours / 54.0)` beyond `f048`, `rho=0.75` accumulation, and `below_sl` scaling at station elevation). Included in `reports/window_scores.csv`, `forecasts_v2/*.parquet`, and `reports/prospective_scores_v2.csv`.
5. **Version isolation and off-Mac backup.** `v2` forecasts write to `snowfall/data/backtest/live_forward/forecasts_v2/` and prospective scores write to `snowfall/reports/prospective_scores_v2.csv`. `frozen_model_v2.joblib` (`8,704,282` bytes, SHA256 `b69d3d0edcba61df284217363496a85020cfc699a3359a0a0bd6d838e0fc397f`) is backed up on GitHub Release `snowfall-frozen-v2`.

## Dev OOF selection (Wasatch + Green Mountains, strictly before checking used test)

| Training scope | `storm_weight` | Skill vs `nbm_err_range` (1d / 3d / 7d / 11d) | Mean skill | Min region-window | Mean `P50` 6"+ bias |
| --- | ---: | --- | ---: | ---: | ---: |
| `all_5` | `0.35` | `+9.6% / +4.1% / +8.1% / +8.8%` | `+7.64%` | `+1.78%` | `-3.89"` |
| **`all_5` (selected)** | **`0.50`** | **`+9.6% / +4.4% / +7.9% / +8.8%`** | **`+7.69%`** | **`+2.38%`** | **`-3.61"`** |
| `model_regions_only` | `0.35` | `+7.8% / +3.5% / +5.6% / +6.1%` | `+5.76%` | `+2.04%` | `-3.79"` |
| `model_regions_only` | `0.50` | `+7.8% / +3.8% / +5.5% / +6.0%` | `+5.75%` | `+2.37%` | `-3.53"` |

## Scores: `model_regions_eq` (Wasatch + Green Mountains equal-weighted)

All models scored on identical pairs (0 mismatched pair counts across all regions and windows).

### Dev OOF (`WY2024-WY2025`, leave-one-water-year-out CV)

| Window | `n_pairs` (`6"+`) | `direct_total_v2` vs `nbm` | vs `site_current` | vs `nbm_err_range` | `P50` 6"+ bias (`base` -> `v2`) | `v2` 80% cov | `site_current` 80% cov |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1d | 988 (35) | `+31.5%` | `+20.7%` | `+9.6%` | `-6.06"` -> `-5.37"` | `89.5%` | `78.0%` |
| 3d | 876 (116) | `+32.3%` | `+24.7%` | `+4.4%` | `-4.52"` -> `-3.65"` | `84.6%` | `64.1%` |
| 7d | 750 (273) | `+37.1%` | `+23.3%` | `+7.9%` | `-3.74"` -> `-2.86"` | `76.7%` | `53.6%` |
| 11d | 661 (350) | `+37.2%` | `+19.6%` | `+8.8%` | `-3.81"` -> `-2.57"` | `75.6%` | `60.1%` |

### Used historical test reference (`WY2026` + held-out stations, NOT prospective)

| Window | `n_pairs` (`6"+`) | `direct_total_v2` vs `nbm` | vs `site_current` | vs `nbm_err_range` | `P50` 6"+ bias (`base` -> `v2`) | `v2` 80% cov | `site_current` 80% cov |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1d | 807 (17) | `+41.9%` | `+32.4%` | `+19.9%` | `-2.91"` -> `-2.19"` | `94.3%` | `77.6%` |
| 3d | 696 (92) | `+41.4%` | `+26.5%` | `+9.6%` | `-1.49"` -> `-0.86"` | `85.8%` | `67.5%` |
| 7d | 566 (183) | `+43.2%` | `+23.6%` | `+9.1%` | `+0.45"` -> `+1.21"` | `80.5%` | `61.3%` |
| 11d | 479 (217) | `+45.3%` | `+24.8%` | `+12.2%` | `+0.53"` -> `+1.36"` | `77.3%` | `54.7%` |

Note on the dry used test winter (`WY2026`): shifting `P50` upward with `storm_weight=0.50` reduced CRPS skill slightly relative to `direct_total_base` (`+9.6%` vs `+14.0%` at 3d, `+12.2%` vs `+18.8%` at 11d) and flipped 7d/11d `6"+` `P50` bias slightly positive (`+1.21"`, `+1.36"`). Selection stays strictly on `dev_oof`; new prospective storms will settle the tradeoff.

## Simple range (`nbm_err_range`) vs `site_current` across all 5 regions

| Region | `dev_oof` (1d / 3d / 7d / 11d) | `used_hist_test` (1d / 3d / 7d / 11d) | `site_current` dev cov80 (1d..11d) |
| --- | --- | --- | --- |
| Wasatch | `+12.1% / +8.8% / +6.4% / -0.4%` | `+14.3% / +7.2% / +7.1% / +4.9%` | `81.2% / 79.9% / 69.8% / 79.1%` |
| Green Mountains | `+12.6% / +33.0% / +27.1% / +24.7%` | `+16.9% / +32.3% / +26.8% / +26.4%` | `74.7% / 48.3% / 37.5% / 41.1%` |
| Colorado Rockies | `+12.1% / +6.3% / -5.1% / -0.4%` | `+24.0% / +11.7% / +0.6% / +1.1%` | `83.2% / 82.3% / 72.9% / 75.5%` |
| Sierra California | `+16.9% / +8.3% / +6.4% / +9.6%` | `-10.7% / +1.3% / +8.8% / -0.3%` | `86.4% / 80.4% / 70.6% / 62.0%` |
| Pacific Northwest | `+17.7% / +4.5% / +3.7% / -16.4%` | `+1.6% / -32.1% / -14.8% / -11.6%` | `68.8% / 71.6% / 74.4% / 72.9%` |

The pooled `nbm_err_range` table beats `site_current` decisively in Green Mountains (where `site_current` 80% coverage drops to 37.5% to 48.3% at 3 to 11 days) and at 1-day totals on dev in all 5 regions, but trails `site_current` on multi-day Pacific Northwest storms because a single global error table does not scale to PNW storm variance.

## Next step

Schedule a hidden daily cloud job (for example, a GitHub Actions cron workflow around 15:30Z after 12Z NBM/HRRR/GFS/IFS cycles publish) that downloads `frozen_model_v2.joblib` from Release `snowfall-frozen-v2`, runs `live_forward issue --version v2` and `live_forward score --version v2`, and stores `forecasts_v2/*.parquet` and `reports/prospective_scores_v2.csv` without modifying either live site. Wait for several real storms per region (late January at the earliest) before deciding on integration.
