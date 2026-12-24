# Stage 5: Pre-Integration Requirements, Frozen v1, and Prospective Live-Forward

Integration into production (`conus/resorts.py`, `serve/`, `../ski-tracker`) is intentionally **held** until prospective scoring from `2026-12-24` onward proves skill. All historical WY2024–WY2026 test splits are treated as **used**.

## 1. New Baseline: `nbm_err_range` (NBM + Past Error Range)

Implemented in [baselines_err.py](../backtest/baselines_err.py). Fits empirical `(q10, q50, q90)` of `(obs - nbm)` binned by `sqrt(window_days)`-scaled NBM magnitude strictly on past `dev` data (WY24↔WY25 OOF inside `dev`), flooring `p10 = 0.0` when `P(obs == 0) >= 0.10`.

Adding a range from NBM's own past errors explains **+27% to +33%** of the CRPS skill previously measured against raw deterministic NBM. Every number below is reported against **both** raw `nbm` and `nbm_err_range`.

## 2. Direct 1, 3, 7, and 11-Day Cumulative Totals (`window_scores.csv`)

Implemented in [windows.py](../backtest/windows.py) on strictly complete windows (all `W` days present). Trained with `w_res = 0.55` (residual-over-NBM + raw hurdle GBDT), `bigstorm_alpha = 0.0`, zero `station_id`/`lat`/`lon`. Equal-weight mean across the 3 model regions (`wasatch`, `green_mountains`, `pacific_northwest`):

### Dev OOF (`WY24↔WY25`, strictly out-of-fold)

| Window | Model | Pairs | 6"+ n | CRPS (") | Skill vs NBM | Skill vs `nbm_err_range` | MAE (") | Bias (") | 6"+ Bias (") | BSS 6" | 80% Cov |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1d | nbm | 1,113 | 47 | 0.790 | 0.0% | -37.9% | 0.790 | -0.072 | -3.33" | -0.089 | n/a |
| 1d | `nbm_err_range` | 1,113 | 47 | 0.564 | +27.0% | 0.0% | 0.790 | -0.072 | -3.33" | +0.145 | 87.4% |
| 1d | `sum_daily_medians` | 1,113 | 47 | 0.674 | +12.3% | -19.9% | 0.674 | -0.189 | -4.29" | +0.079 | n/a |
| 1d | `direct_total_base` | 1,113 | 47 | 0.567 | +27.6% | +0.7% | 0.807 | -0.275 | -4.62" | +0.287 | 86.4% |
| 1d | **`direct_total_6in_fix`** | 1,113 | 47 | **0.567** | **+27.6%** | **+0.7%** | 0.778 | **-0.106** | **-3.56"** | **+0.287** | 86.4% |
| 3d | `nbm_err_range` | 985 | 152 | 1.266 | +29.9% | 0.0% | 1.815 | -0.049 | -1.81" | +0.477 | 85.4% |
| 3d | `sum_daily_medians` | 985 | 152 | 1.628 | +9.1% | -29.5% | 1.628 | -0.848 | -4.36" | +0.356 | n/a |
| 3d | **`direct_total_6in_fix`** | 985 | 152 | **1.268** | **+30.1%** | **+0.4%** | **1.725** | **-0.324** | **-2.94"** | +0.471 | 81.5% |
| 7d | `nbm_err_range` | 832 | 312 | 2.646 | +33.2% | 0.0% | 3.987 | -0.301 | -1.91" | +0.478 | 83.0% |
| 7d | `sum_daily_medians` | 832 | 312 | 3.638 | +8.1% | -37.6% | 3.638 | -2.615 | -6.19" | +0.324 | n/a |
| 7d | **`direct_total_6in_fix`** | 832 | 312 | **2.593** | **+35.2%** | **+2.8%** | **3.753** | **-0.236** | **-2.16"** | **+0.504** | 75.0% |
| 11d | `nbm_err_range` | 731 | 392 | 4.511 | +29.7% | 0.0% | 6.389 | +0.075 | -1.85" | +0.361 | 80.5% |
| 11d | `sum_daily_medians` | 731 | 392 | 6.727 | -5.0% | -49.4% | 6.727 | -5.483 | -9.41" | +0.136 | n/a |
| 11d | **`direct_total_6in_fix`** | 731 | 392 | **4.441** | **+31.8%** | **+3.0%** | **6.241** | **+0.126** | **-1.94"** | **+0.419** | 74.6% |

*(Adding daily medians loses 20% to 49% CRPS against `nbm_err_range` and under-predicts 11-day totals by `-5.48"` overall and `-9.41"` on 6"+ windows; direct cumulative modeling eliminates that collapse.)*

### Used Historical Test Reference (NOT Prospective; CO & Sierra kept on NBM)

| Window | `crps_in` (`direct_total_6in_fix`) | `crps_in` (`nbm_err_range`) | Skill vs NBM | Skill vs `nbm_err_range` | Bias (") | 6"+ Bias (") | 80% Cov |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1d | 0.320 | 0.381 | +43.3% | **+15.8%** | +0.279 | -1.08" | 93.7% |
| 3d | 0.811 | 1.020 | +47.6% | **+19.0%** | +0.816 | +1.59" | 86.3% |
| 7d | 1.776 | 2.029 | +45.2% | **+12.8%** | +2.175 | +3.59" | 83.0% |
| 11d | 3.252 | 3.778 | +45.5% | **+15.4%** | +3.169 | +3.56" | 77.3% |

*(WY2026 was drier overall, so both raw NBM (`+1.03"`/`+1.81"`) and the model ran wet on 7d/11d.)*

## 3. Fixing the Low Bias on 6"+ Days

- Tested magnitude-aware sample weighting (`bigstorm_alpha` in `{0.0, 0.75, 1.5, 2.5}`) on `W=1 dev` OOF; `alpha=1.0–1.5` barely moved `dev` `6"+` bias (`-4.78"` → `-4.58"`) while causing dry-winter overshoot on `used_hist_test` (`7d` lost to `nbm_err_range` at `-1.7%`). Discarded.
- Kept `bigstorm_alpha = 0.0` and added the principled storm anchor `if nbm >= 3.0": snow_in = max(snow_in, 0.5 * snow_in + 0.5 * nbm)` (leaving dry days and CRPS quantiles untouched):
  - Cuts `dev` OOF `6"+` bias across every window (`1d`: `-4.62"` → `-3.56"`, `3d`: `-4.76"` → `-2.94"`, `7d`: `-3.88"` → `-2.16"`, `11d`: `-4.01"` → `-1.94"`).
  - Improves `dev` OOF MAE across every window (`1d`: `0.81"` → `0.78"`, `3d`: `1.91"` → `1.73"`, `7d`: `3.85"` → `3.75"`, `11d`: `6.52"` → `6.24"`).
  - Keeps overall `dev` bias within `±0.32"` across all 4 windows.
- **Honest limit:** Raw NBM itself is `-3.33"` low on `W=1d dev` `obs >= 6.0"` days (and `-1.81"` to `-1.91"` on 3d/7d/11d), reflecting inherent regression-to-the-mean when conditioning on `obs >= 6.0"`.

## 4. Frozen Artifact and Prospective Live-Forward Scoring

- **Frozen model:** `snowfall/data/backtest/frozen_model_v1.joblib` (`sha256: d7d53f7684be241874804e5564ec772411acf17cff136f293903ce5ac834c517`), manifest at `frozen_model_v1_manifest.json`. Historical training cutoff: `2026-05-31T23:59:59Z`.
- **Frozen routing:**
  - `wasatch`, `green_mountains`, `pacific_northwest` → `frozen_model_v1` (direct 1d/3d/7d/11d).
  - `colorado_rockies`, `sierra_california` → `nbm` (+ empirical error range).
- **First prospective live cycle issued and archived:** `2026-12-24 12Z` (`live_forward/forecasts/20261224T12Z.parquet`, 172 rows = 43 stations × 4 windows; fetched live from AWS/GCS: `nbm=473`, `hrrr=86`, `gfs=645`, `ifs=430`).
- **Prospective scoring CLI:** `uv run python -m snowfall.backtest.live_forward score` reads only `valid_end_utc >= 2026-12-25T12:00:00Z` and writes [prospective_scores.csv](./prospective_scores.csv) (currently `0` mature windows; earliest maturity `2026-12-25 12:00Z`).
- **Next steps:** Run `live_forward.py issue` daily (12Z) and `live_forward.py score` once windows mature through the 2026–2027 winter before considering production integration.
