"""Phase 1 physics modules: thermodynamics, SLR/compaction, and DiagnosticModel wrapper."""

from snowfall.physics.diagnostic import SnowfallPhysicsDiagnostic
from snowfall.physics.slr import (
    dgz_overlap_index,
    fresh_snow_settling_factor,
    riming_penalty,
    slr_cobb,
    slr_kuchera,
    slr_physics_composite,
    wind_compaction_factor,
)
from snowfall.physics.thermodynamics import (
    precip_phase_probability,
    rh_wrt_ice,
    saturation_vapor_pressure_ice,
    saturation_vapor_pressure_water,
    wet_bulb_snow_level,
    wet_bulb_stull,
    wet_bulb_temperature,
)

__all__ = [
    "SnowfallPhysicsDiagnostic",
    "dgz_overlap_index",
    "fresh_snow_settling_factor",
    "precip_phase_probability",
    "rh_wrt_ice",
    "riming_penalty",
    "saturation_vapor_pressure_ice",
    "saturation_vapor_pressure_water",
    "slr_cobb",
    "slr_kuchera",
    "slr_physics_composite",
    "wet_bulb_snow_level",
    "wet_bulb_stull",
    "wet_bulb_temperature",
    "wind_compaction_factor",
]
