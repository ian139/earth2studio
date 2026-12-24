# Snowfall Forecast Experiments Log

Headline metric: **CRPS skill vs NBM** (`pilot_eq` = equal weight on Wasatch and Green Mountains; deterministic forecasts scored as MAE). All tuning decisions use `dev` (WY2024–WY2025, excluding 5 held-out stations) with leave-one-water-year-out CV and storm-block bootstrap 95% CIs. Sealed `test` (WY2026 + held-out stations) is checked only at milestones/gates.

| ID | Commit | Change / Hypothesis | Dev d1-3 Skill | Dev All Skill | Wasatch All | Green Mtns All | Dev d1-3 SD Bias | Dev All SD Bias | Dev 80% Cov | Kept? |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `exp000_baseline` | `9152025c` | Frozen scoreboard baseline: `prod_current` replay (`conus/resorts.py::_elevation_scale`) vs `nbm`, `hrrr`, `gfs`, `ifs` | -1.0% | +3.0% | +5.7% | +0.3% | -1.56" | -2.09" | 78.7% | BASELINE |
| `exp001_grid_elev_scale` | pending | Replace resort `mid_ft` reference with NBM grid-cell `dz` + wet-bulb phase adjustment | -0.9% | +0.8% | +1.6% | +0.1% | -1.41" | -1.94" | 79.3% | NO (neutral vs NBM) |
| `exp002_physics_slr_phase` | pending | Blend NBM (55%) with physics `QPF * p_snow(Tw) * SLR(T/T700/DGZ)` (45%) | +2.3% | +1.1% | +5.9% | -3.7% | -1.17" | -1.92" | 80.9% | YES (fixes VT d1-3) |
| `exp003_wind_compaction` | pending | Add wind-shattering SLR penalty (gust>18 mph) + 24h warm self-weight settling | +3.0% | +1.4% | +6.2% | -3.4% | -1.28" | -1.98" | 80.9% | YES (d1-3 + bss) |
| `exp004_multimodel_blend` | pending | OOF lead-dependent simplex blend of NBM + physics + HRRR + IFS + GFS (deterministic) | -6.5% | +1.9% | +6.7% | -3.0% | -1.25" | -2.02" | n/a | INTERMEDIATE (better MAE: 0.623" d1-3, 0.830" all) |
| `exp005_prob_calibration` | pending | OOF empirical residual quantile calibration (P10/P50/P90) across all leads d1-15 on `exp004` | +22.7% | +28.8% | +35.4% | +22.3% | -1.25" | -2.02" | 80.6% | YES (calibrated d1-15) |
| `exp006_ml_quantile_gbdt` | pending | OOF HistGradientBoosting quantile+mean GBDT (no `station_id`/`lat`/`lon`) | +16.6% | +28.9% | +37.2% | +20.6% | -1.18" | -1.92" | 90.0% | NO (beaten by exp005/007 on d1-3 & cov) |
| `exp007_hurdle_quantile_gbdt` | `f8612340` | Two-stage hurdle `P(snow>=0.1")` + conditional quantile GBDT (kills dry false alarms) | +28.2% | +33.3% | +42.0% | +24.6% | -1.32" | -2.03" | 90.0% | YES (best CRPS & BSS, needs cov & SD bias fix) |
| `exp008_hurdle_physics_terrain` | pending | Hurdle GBDT + physics snowfall + 30m DEM terrain (`slope/aspect/shelter/upslope_700`) + finer quantiles | +29.7% | +33.6% | +41.9% | +25.2% | -1.27" | -1.98" | 90.0% | YES (+1.5% d1-3, +2.2% VT) |
| `exp009_calibrated_spread` | pending | OOF per-lead-bucket spread calibration on `exp008` targeting 80% coverage | +24.6% | +31.3% | +39.5% | +23.1% | -1.27" | -1.98" | 78.5% | NO (CRPS drop vs exp008) |
| `exp010_snowday_tail_and_blend` | pending | Blend calibrated hurdle GBDT (75%) + `exp005` residual ensemble (25%) + log-smearing point forecast | +29.9% | +33.7% | +41.5% | +25.8% | -1.39" | -2.12" | 82.1% | YES (BEST DEV: CRPS + MAE + BSS + cov) |
| `exp011_pilot_gate` | pending | **SEALED TEST** (WY2026 + 5 held-out stations) on single dev winner `model_exp010` | **+37.9%** (test) | **+43.1%** (test) | **+51.2%** (test) | **+35.0%** (test) | -0.97" (test) | -1.67" (test) | 84.0% (test) | **PILOT GATE PASSED** |
