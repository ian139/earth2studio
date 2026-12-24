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
| `exp007_hurdle_quantile_gbdt` | pending | Two-stage hurdle `P(snow>=0.1")` + conditional quantile GBDT (kills dry false alarms) | +28.2% | +33.3% | +42.0% | +24.6% | -1.32" | -2.03" | 90.0% | YES (best CRPS & BSS, needs cov & SD bias fix) |
