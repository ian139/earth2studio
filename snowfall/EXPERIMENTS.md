# Snowfall Forecast Experiments Log

Headline metric: **CRPS skill vs NBM** (`pilot_eq` = equal weight on Wasatch and Green Mountains; deterministic forecasts scored as MAE). All tuning decisions use `dev` (WY2024–WY2025, excluding 5 held-out stations) with storm-block bootstrap 95% CIs. Sealed `test` (WY2026 + held-out stations) is checked only at milestones/gates.

| ID | Commit | Change / Hypothesis | Dev d1-3 Skill | Dev All Skill | Wasatch All | Green Mtns All | Dev SD Bias | Kept? |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `exp000_baseline` | pending | Frozen scoreboard baseline: `prod_current` replay (`conus/resorts.py::_elevation_scale`) vs `nbm`, `hrrr`, `gfs`, `ifs` | -1.0% | +3.0% | +5.7% | +0.3% | -2.09" | BASELINE |
