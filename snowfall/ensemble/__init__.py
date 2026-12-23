"""Phase 3 stitched 0-15d multi-model ensemble calibration and elevation downscaling."""

from snowfall.ensemble.calibrate import EMOSCalibrator
from snowfall.ensemble.elevation import downscale_elevation_profile
from snowfall.ensemble.stitch import (
    align_accumulation_to_6h,
    fetch_live_multimodel_point,
    handoff_weight,
    parse_open_meteo_hourly,
    stitch_ensembles,
)

__all__ = [
    "EMOSCalibrator",
    "align_accumulation_to_6h",
    "downscale_elevation_profile",
    "fetch_live_multimodel_point",
    "handoff_weight",
    "parse_open_meteo_hourly",
    "stitch_ensembles",
]
