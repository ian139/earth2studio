# Snowfall Forecasting Architecture and Findings

Living design document for building a probabilistic mountain snowfall forecasting pipeline inside this fork of `earth2studio` (`ian139/earth2studio`, cloned at `92fc6a54`, identical to `NVIDIA/earth2studio` as of 2026-12-21). Companion deployment target is `../ski-tracker`.

## 1. Problem Definition and Goal

Despite casual "climate model" framing, competing against OpenSnow (PEAKS) and NWS (NBM/NDFD) is a **probabilistic weather forecasting** task covering lead times from 0 hours to 15 days, initialized from current atmospheric states. Training a global weather foundation model from scratch would burn enormous GPU budgets and still leave coarse ~9 to 28 km grids that smooth mountains flat. The competitive edge lives in the last 10 km:

1. **Stitched horizon curve (0 to 15 days).** Blend convection-allowing regional models (0 to 48 h, ~2.5 to 3 km terrain) seamlessly into calibrated multi-model global physics and AI ensembles (days 2 to 15), preserving full ensemble member distributions instead of collapsing to a mean early.
2. **High-resolution terrain forcing.** Move beyond scalar summit elevation using 30 m DEM attributes (elevation, slope, aspect, topographic shelter, and 8-to-16-sector directional upslope exposure for `v_700 . grad(z)`) plus stationary orographic priors (PRISM for CONUS, Daymet/CanDCS for Canada).
3. **Thermodynamic rain/snow phase and wet-bulb snow level.** Account for evaporative cooling (wet-bulb temperature `T_w`), melting-layer depth, and warm noses aloft rather than dry-bulb 0°C surface height.
4. **ML Snow-to-Liquid Ratio (SLR) and compaction.** Replace Kuchera, Cobb, and older Roebber rules with sounding-driven tree ensembles (dendritic growth zone overlap with lift, `RH_ice`, low-level wind fracturing, riming proxies, surface `T_w`, solar angle, shelter class) paired with multi-hour fresh-snow settling.
5. **Observation semantics and calibration.** Train and verify on clean snow study plots and quality-flagged stations, keeping resort marketing snow reports separated because they vary in measurement time, elevation, and cleared-board versus drifted-sensor methodology.

## 2. Two-Region Pilot Design

Running two sharply contrasting regions in parallel stress-tests every stage of the pipeline before scaling across all 391 resorts in `ski-tracker`:

| Dimension | Wasatch (Utah) | Green Mountains (Vermont) |
| --- | --- | --- |
| Primary physics regime | High-elevation continental/intermountain, Great Salt Lake lake-effect (NW flow), frequent 15:1 to 25:1+ cold powder | Maritime-continental hybrid, low elevation, sharp rain/snow lines, warm noses/mixed phase/sleet, riming, NW/W upslope ("Jay Cloud") |
| Core resorts (`ski-tracker/scraper/registry.json`) | Alta (8538-10553 ft), Snowbird (7759-10957), Brighton (8747-10449), Solitude (8002-10010), Deer Valley (6443-9553), Park City (6894-9977), Sundance (6097-8247), Snowbasin (6360-9302), Powder Mtn (6636-9005). (UT registry also has southern/northern outliers: Brian Head, Eagle Point, Beaver Mtn, Wolf Creek, Woodward PC.) | 15 resorts spanning 732 to 4139 ft: Jay Peak (1838-3824), Stowe (1311-3647), Smugglers' Notch (1117-3649), Bolton Valley (1560-3116), Mad River Glen (1646-3629), Sugarbush (1511-4063), Killington (1163-4139), Pico (2001-3933), Okemo (1157-3321), Stratton (1990-3883), Mount Snow (1938-3586), Bromley (1980-3270), Magic (1377-2851), Burke (1216-3206), Suicide Six (732-1350). |
| Existing linked stations (`ski-tracker/scraper/state/snow-stations.json`) | Dense SNOTEL on-mountain coverage: Snowbird `766:UT:SNTL` (9170 ft), Brighton `366:UT:SNTL` (8790 ft), Thaynes Canyon `814:UT:SNTL` (9260 ft), Timpanogos Divide `820:UT:SNTL` (8180 ft), Ben Lomond Peak `332:UT:SNTL` (7690 ft, 9-13 mi from Snowbasin/Powder Mtn). | Sparse high-elevation coverage: only Stowe (1.4 mi) and Smugglers' Notch (4.0 mi) reach Mt. Mansfield `GHCN:USC00435416` (3950 ft). Other links fall back to valley stations at 425-1809 ft (Jay Peak -> Enosburg Falls 425 ft, 14.6 mi away; Bolton -> 755 ft; Mount Snow -> `null`). |
| Snow-stake webcams already tracked | Alta, Snowbird, Solitude, Deer Valley (3 stakes), Park City (2), Powder Mtn (explicitly cleared 4:00 PM daily). | Stowe, Sugarbush (Summit + Mid Mtn), Okemo, Mount Snow. |
| Primary test for the model | High-SLR tail accuracy, wind compaction, lake-effect mesoscale QPF | Base-to-summit wet-bulb phase splits, warm-nose mixed precip, spatial transferability under sparse gauges |

**Note on `ski-tracker` SNOTEL ingestion:** `scraper/stations/snotel.ts` currently pulls only daily `SNWD` (snow depth). The USDA AWDB REST API (`wcc.sc.egov.usda.gov/awdbRestApi/services/v1`) also serves `WTEQ` (SWE), `PREC` (accumulated precipitation), and `TOBS`/`TAVG`/`TMIN`/`TMAX` at daily and hourly resolution, which should be fetched in our training-data builder rather than mutating `ski-tracker`'s display feed. For Vermont, supplement `USC00435416` with the Mt. Mansfield NEPP/SCAN automated station and nearby CoCoRaHS/ASOS/HADS gauges, plus Alta-Collins and avalanche center study plots (UAC) on the Utah side.

## 3. Audit of `clamalo/gefs-eps` Reference Repo

Checked `clamalo/gefs-eps` (last pushed 2026-02-10).

**Patterns worth keeping:**
- `.idx`-driven async HTTP byte-range GRIB fetching (`src/ingest/ingest.py`), downloading only required variables and levels instead of full files.
- Pooling multi-source ensemble members (`eps` + `gefs` + `aifs-e`) with per-threshold exceedance probabilities for snow totals and SLR.

**Bugs and physics limits to fix:**
- `median_across_radius` in `src/processing/points.py` actually returns `np.mean`, and `_RADIUS_OFFSET = 0.12` is unused inside `process_frame` (nearest gridpoint only).
- `slr()` documents Kelvin while comparing Fahrenheit thresholds, using a surface-temperature-only piecewise lookup with no humidity, vertical profile, omega/lift, or wind speed.
- `find_zero_c_elevation()` solves dry-bulb freezing height using `274.26` K (~1.1°C) and a single closest pressure level with an unguarded `(level_elevation - point_elevation)` denominator, ignoring evaporative cooling and failing near inversions.

## 4. `earth2studio` Repository Map and Input Semantics

Key top-level modules in this checkout:

- `earth2studio/data/` (61 files): Data sources returning `xr.DataArray`. Relevant classes: `HRRR` / `HRRR_FX`, `GEFS_FX` / `GEFS_FX_721x1440`, `IFS` / `IFS_FX` / `IFS_ENS` / `IFS_ENS_FX` / `AIFS_FX` / `AIFS_ENS_FX`, `MRMS`, `GHCNDaily` / `GHCNHourly`, `IEM_ASOS`, `ARCO` (ERA5), and `dynamical.py` (`DynamicalHRRR_FX`, `DynamicalGEFS_FX`, `DynamicalIFS_ENS_FX`, `DynamicalAIFSENS_FX`, `DynamicalMRMS`, `DynamicalHRRR`).
- `earth2studio/lexicon/`: Variable mapping and unit conversions per source.
- `earth2studio/models/px/`: Prognostic models (`atlas`, `atlas_crps`, `aifs2`, `aifs2ens`, `stormcastconus`, `stormscope`, `weathernext2_cyclones`, `gencast_mini`, `aurora1p5`, `fcn3`, `sfno`, `dlwp`, etc.).
- `earth2studio/models/dx/`: Diagnostic models implementing `DiagnosticModel` protocol (`__call__`, `input_coords`, `output_coords`, `default_sources`). Our physics/ML snowfall diagnostics plug in here cleanly.
- `earth2studio/models/da/`: Data assimilation (`healda`, `healda_v2`, `sda_corrdiff_cosmo_era5`).
- `earth2studio/models/nn/`: Pure PyTorch network definitions (`atlas.py`, `atlas_crps.py`, `corrdiff.py`, `stormscope_flash.py`, `weathernext2_fast.py`, `afno_precip*.py`).
- `earth2studio/statistics/`: Verification metrics already present (`crps.py`, `brier.py`, `energy_score.py`, `rank.py`, `fss.py`, `rmse.py`, `acc.py`, `weights.py`).
- `earth2studio/run/` & `earth2studio/coupling/`: Pipeline orchestration (`pipeline.py`, `runner.py`, `reduce.py`, `work.py`, `output.py`).
- `earth2studio/utils/cupy.py`: Backend abstraction already honoring `EARTH2STUDIO_ARRAY_BACKEND=auto|numpy|torch|cupy` (`auto` falls back to NumPy off CUDA).

### Verified input-semantics traps

| Source / Model | Trap found in source code | Action required |
| --- | --- | --- |
| `HRRR` vs `HRRR_FX` (`data/hrrr.py:91`) | `tp` in `HRRR` analysis is the lead-0 record, not an hourly accumulation. | Always use `HRRR_FX` for precipitation totals. |
| `HRRRLexicon` (`lexicon/hrrr.py`) | Provides 39 pressure levels (50 to 1000 hPa every 25 hPa), `csnow`/`cicep`/`cfrzr`/`crain`, `refc`, `fg10m`, `d2m`, `r2m`, `q2m`, `rsds`, surface `z`, **but omits `VVEL` (omega)**. | Add `w<level>` (`wrfprs::VVEL::<level> mb`) for DGZ lift-overlap features. |
| `DynamicalLexicon` (`lexicon/dynamical.py`) | Only maps `500`, `850`, `925` hPa for named `z<lvl>`/`t<lvl>`. | Check STAC `cube:variables` per collection; use native pass-through names or direct GRIB byte-range pulls for full vertical soundings. |
| `CorrDiff` ERA5-HRRR (`models/dx/corrdiff_era5_hrrr.py`) | `OUTPUT_VARIABLES` are `u10m`, `v10m`, `t2m`, `mslp`, hybrid-level `u/v/t/q/Z/p`, and `refc`. **No direct QPF or snowfall output.** | Treat as an optional upstream feature generator (tested via ablation), not a direct snow forecast. |
| `GEFSLexicon` (`lexicon/gefs.py`) | `pgrb2s` `tp` is 3-h accumulation; `csnow`/`cicep`/`cfrzr`/`crain` are 3-h averages. | Align accumulation windows carefully against `HRRR_FX` (1 h) and `IFS`/`AIFS` (6 h) when stitching. |
| `crps.py` (`statistics/crps.py`) | Imports `kcrps` from `physicsnemo.metrics.general.crps`. | Reimplement fair-CRPS in plain NumPy/PyTorch (~15 lines) to drop the `physicsnemo` dependency locally. |

## 5. Compute Split and Metal Porting Surface (M5 Ultra)

**Available hardware:**
- **Primary workstation:** Apple M5 Ultra, 96 GB unified memory, 266 GiB free disk (toolchains: `uv`, `python3`, `swiftc`, `clang`, `make`).
- **Secondary burst GPUs:** Google Colab and Unity cluster (mostly older GPUs, occasional A100s) for CUDA-only reference runs, parity checks against native CUDA outputs, and heavy batch inference/ablation.

**Exact CUDA dependency audit of `earth2studio/`:**
There are **zero** hardcoded `.cuda()` calls and zero `import nvtx` statements in `earth2studio/`. Zero files currently reference `mps`. The entire CUDA surface reduces to five narrow seams:

| Dependency | Files affected | Local Metal / MPS / MLX porting path |
| --- | --- | --- |
| `earth2studio.utils.cupy` | 69 files import wrapper; only 12 directly `import cupy` (`data/utils.py`, `utils/rmm.py`, `utils/coords.py`, `utils/obs.py`, `grids/_regrid.py`, `models/da/*`, `models/dx/tc_tracking.py`, `models/px/stormscope*.py`). | Set `EARTH2STUDIO_ARRAY_BACKEND=torch` or `numpy`. Only port the 12 direct-import files if we use `da/` or `stormscope`. |
| `natten` (`NeighborhoodAttention2D`) | `models/nn/atlas.py` (with circular E/W padding), `models/dx/corrdiff_era5_hrrr.py`, `models/dx/corrdiff_cosmo_era5.py`, `models/px/stormscope.py`, `models/nn/stormscope_flash.py` (+ `models/nn/corrdiff.py` RoPE table helper). | Highest-value custom Metal kernel. First validate exact numerical parity with a pure PyTorch windowed `unfold` + SDPA reference on MPS; then write a fused 2D neighborhood attention Metal kernel (with circular longitude wraparound and optional 2D RoPE) via MLX or PyTorch Metal extension. Unlocks `Atlas`, `Atlas-CRPS`, `CorrDiff-ERA5-HRRR`, and `StormScope` on 96 GB unified memory. |
| `flash_attn` | `aifs.py`, `aifs2.py`, `aifsens.py`, `aifs2ens.py` (4 files). | Swap `flash_attn` for PyTorch `F.scaled_dot_product_attention` on MPS (or MLX fast SDPA). Check `anemoi-models` backend flags before modifying weights or graph layers. |
| `jax[cuda13]` | `weathernext2_fast.py`, `weathernext2_cyclones.py`, `graphcast_small.py`, `graphcast_operational.py`, `gencast_mini.py` (5 files). | Lowest immediate priority; run on Colab/Unity A100 for reference outputs first, or test JAX-Metal / weight port to MLX later if ablations justify it. |
| `onnxruntime-gpu` | `pangu.py`, `fuxi.py`, `fengwu.py`, `fuxi_s2s.py`, `models/utils.py` (5 files). | Use CoreML / CPU execution provider if ever needed; superseded by `AIFS2-ENS`, `Atlas-CRPS`, and `WeatherNext 2`. |
| `torch.cuda` guards | 15 files (`run/*`, `data/composite.py`, `models/utils.py`, `models/conformance.py`, `utils/coords.py`, `utils/rmm.py`, several `px/` and `corrdiff_cmip6.py`). | Audit device checks to recognize `mps` alongside `cuda` where `device.type` branching assumes CUDA-only accelerators. |

**Porting discipline:** Always generate a golden numerical reference tensor on Colab or Unity CUDA for one initialization timestamp before writing a Metal kernel, and assert tight `max_abs_err` / `rel_err` parity so subtle RoPE, circular-padding, or fp16/bf16 rounding bugs never masquerade as meteorological signal.

## 6. Phased Plan

1. **Phase 0: Clean ground truth and verification harness.** Build a Parquet/DuckDB store for Wasatch (SNOTEL `WTEQ`/`SNWD`/`PREC`/`TOBS`, Alta-Collins/UAC study plots) and Green Mountains (Mt. Mansfield `USC00435416`, NEPP/SCAN, CoCoRaHS/ASOS, plus archived `ski-tracker` baselines: NWS, NBM, HRDPS). Freeze scoring metrics: fair CRPS, MAE/RMSE/bias for QPF/SLR/QSF, Brier Skill Score (6"/12"/24" thresholds), and strict holdouts (leave-one-resort-out and leave-one-water-year-out).
2. **Phase 1: Physics + terrain baseline (no ML).** Extend `HRRRLexicon` with `VVEL`, build static 30 m DEM features (USGS 3DEP / Copernicus GLO-30) + PRISM/Daymet priors for both pilot regions, and implement vectorized `DiagnosticModel` modules in `snowfall/` for wet-bulb snow level, layer-by-layer DGZ overlap, Kuchera, and Cobb. Establish baseline scores against NWS/NBM/HRDPS.
3. **Phase 2: ML SLR, phase, and compaction.** Train LightGBM/CatBoost (quantile/uncertainty heads plus monotonic constraints where physics holds) on clean sounding-to-SWE/HN pairs. Test cross-region transfer (train on Wasatch -> test on VT and vice versa, plus pooled). Require beating Phase 1 and NBM out-of-sample before moving on.
4. **Phase 3: Stitched multi-model ensemble calibration (0 to 15 d).** Stitch `HRRR_FX`/`RRFS` (and `HRDPS` for northern VT/Jay Peak) into `GEFS` + `IFS-ENS` + `AIFS-ENS` (and optionally Metal-ported or Colab/Unity-run `Atlas-CRPS` / `CorrDiff-ERA5-HRRR`). Apply terrain-wind-conditioned EMOS / CRPS-minimizing calibration to enforce smooth transitions across the 48 h handoff and honest spread at all lead times.
5. **Phase 4: Export to `ski-tracker`.** Publish compact per-resort JSON (base/mid/summit curves, quantiles, exceedance probabilities, snow level) into `ski-tracker`'s Worker + D1/R2 once shadow verification beats NBM/NWS across real storms.

## 7. Intentional Exclusions

- No training a global atmospheric model from scratch.
- No scraping OpenSnow or Snow-Forecast (consistent with `ski-tracker/ROADMAP.md`).
- No scaling to all 391 resorts before Wasatch and Green Mountains beat NBM/NWS out-of-sample.
- No Metal port of JAX/ONNX legacy models (`Pangu`, `FuXi`, `FengWu`, `GraphCast`) until modern PyTorch models (`Atlas-CRPS`, `AIFS2-ENS`, `CorrDiff`) are evaluated first.
- No UI or alert work inside `ski-tracker` until Phase 3 verification proves skill.

## 8. Learning Sequence (Next)

1. Mountain snow physics and exact equations: saturation vapor pressure, wet-bulb temperature solver (Stull vs. exact Newton-Raphson psychrometric), DGZ `-12°C to -18°C` weighting, `RH_ice`, riming and wind-compaction indices, fresh-snow densification/settling.
2. Orographic downscaling math: directional upslope dot product, Froude number (blocked vs. unblocked flow around the Green Mountains and Wasatch crests), PRISM ratio priors, and what `CorrDiff` learns on top.
3. Verification and calibration math: exact fair CRPS, Brier Skill Score, PIT/rank histograms (diagnosing underdispersion), EMOS, and leakage-free time/space cross-validation.
4. Metal kernel design spec: exact `NattenAttention` tensor shapes, circular padding, and 2D RoPE contract in `earth2studio/models/nn/atlas.py` and `corrdiff.py`.
