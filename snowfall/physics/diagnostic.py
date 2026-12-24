"""Earth2Studio DiagnosticModel wrapper for Phase 1 snowfall physics baseline."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import xarray as xr

from earth2studio.utils.coords import handshake_dim
from earth2studio.utils.type import CoordinateSystem
from snowfall.physics.slr import (
    dgz_overlap_index,
    slr_cobb,
    slr_kuchera,
    slr_physics_composite,
)
from snowfall.physics.thermodynamics import (
    KELVIN_OFFSET,
    precip_phase_probability,
    wet_bulb_snow_level,
    wet_bulb_temperature,
)

DEFAULT_PRESSURE_LEVELS_HPA: tuple[int, ...] = (
    1000,
    925,
    850,
    700,
    600,
    500,
)

OUTPUT_VARIABLES: tuple[str, ...] = (
    "tw2m",
    "snow_level_m",
    "warm_nose_tw_c",
    "p_snow",
    "dgz_overlap",
    "slr_kuchera",
    "slr_cobb",
    "slr_physics",
    "qsf_kuchera_mm",
    "qsf_cobb_mm",
    "qsf_physics_mm",
)


class SnowfallPhysicsDiagnostic:
    """Vectorized Phase 1 mountain snowfall physics model conforming to `DiagnosticModel`.

    Expects a single `xr.DataArray` with a `variable` dimension containing:
    - Surface: `tp` (m liquid precip), `t2m` (K), `r2m` (% or fraction), `u10m` (m/s),
      `v10m` (m/s), `sp` (Pa)
    - Pressure levels `p` in `pressure_levels_hpa`: `t<p>` (K), `r<p>` (% or fraction),
      `z<p>` (geopotential m^2 s^-2), `w<p>` (vertical velocity Pa/s)

    Returns an `xr.DataArray` with identical leading/spatial dims and `variable` replaced
    by `OUTPUT_VARIABLES`.
    """

    def __init__(
        self,
        pressure_levels_hpa: Sequence[int] = DEFAULT_PRESSURE_LEVELS_HPA,
        *,
        shelter_m: float = 0.0,
        settling_hours: float = 0.0,
    ) -> None:
        self.pressure_levels_hpa = tuple(sorted((int(p) for p in pressure_levels_hpa), reverse=True))
        self.shelter_m = float(shelter_m)
        self.settling_hours = float(settling_hours)
        self._device: Any = "cpu"

        in_vars: list[str] = ["tp", "t2m", "r2m", "u10m", "v10m", "sp"]
        for prefix in ("t", "r", "z", "w"):
            in_vars.extend(f"{prefix}{lvl}" for lvl in self.pressure_levels_hpa)
        self.in_variables = np.array(in_vars)
        self.out_variables = np.array(OUTPUT_VARIABLES)

    def input_coords(self) -> CoordinateSystem:
        return xr.DataArray(
            np.empty((0, len(self.in_variables)), dtype=np.float32),
            dims=("batch", "variable"),
            coords={"variable": self.in_variables.copy()},
        )

    def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
        handshake_dim(input_coords, "variable")
        out_coords = {
            dim: (
                self.out_variables.copy()
                if dim == "variable"
                else input_coords.coords[dim].values
            )
            for dim in input_coords.dims
            if dim in input_coords.coords
        }
        shape = tuple(
            len(self.out_variables) if dim == "variable" else input_coords.sizes[dim]
            for dim in input_coords.dims
        )
        return xr.DataArray(
            np.empty(shape, dtype=np.float32),
            dims=input_coords.dims,
            coords=out_coords,
        )

    def default_sources(self) -> None:
        return None

    def to(self, device: Any) -> SnowfallPhysicsDiagnostic:
        self._device = device
        return self

    def __call__(self, x: xr.DataArray) -> xr.DataArray:
        if "variable" not in x.dims:
            raise ValueError("Input DataArray must contain a 'variable' dimension")

        var_axis = x.dims.index("variable")
        var_names = list(x.coords["variable"].values)
        idx_map = {str(v): i for i, v in enumerate(var_names)}
        missing = [v for v in self.in_variables if v not in idx_map]
        if missing:
            raise ValueError(f"Missing required input variables: {missing[:8]}")

        raw = np.asarray(x.values, dtype=np.float64)
        # Move variable axis to front for clean indexing
        arr = np.moveaxis(raw, var_axis, 0)
        batch_shape = arr.shape[1:]

        tp_mm = np.maximum(arr[idx_map["tp"]], 0.0) * 1000.0  # m -> mm
        t2m = arr[idx_map["t2m"]]
        r2m = arr[idx_map["r2m"]]
        u10 = arr[idx_map["u10m"]]
        v10 = arr[idx_map["v10m"]]
        sp = arr[idx_map["sp"]]
        wind_10m = np.hypot(u10, v10)

        t_prof = np.stack([arr[idx_map[f"t{lvl}"]] for lvl in self.pressure_levels_hpa], axis=-1)
        r_prof = np.stack([arr[idx_map[f"r{lvl}"]] for lvl in self.pressure_levels_hpa], axis=-1)
        z_prof = np.stack([arr[idx_map[f"z{lvl}"]] for lvl in self.pressure_levels_hpa], axis=-1) / 9.80665
        w_prof = np.stack([arr[idx_map[f"w{lvl}"]] for lvl in self.pressure_levels_hpa], axis=-1)
        p_prof = np.broadcast_to(
            np.array(self.pressure_levels_hpa, dtype=np.float64) * 100.0,
            (*batch_shape, len(self.pressure_levels_hpa)),
        )

        tw2m_k = wet_bulb_temperature(t2m, sp, r2m)
        tw2m_c = tw2m_k - KELVIN_OFFSET
        snow_lvl_out = wet_bulb_snow_level(
            t_prof, p_prof, r_prof, z_prof, surface_p_pa=sp, axis=-1
        )
        phase = precip_phase_probability(
            tw2m_c,
            snow_lvl_out["max_warm_nose_tw_c"],
            snow_lvl_out["warm_nose_depth_m"],
        )
        p_snow = phase["p_snow"]

        dgz = dgz_overlap_index(
            t_prof, r_prof, w_prof, p_prof, surface_p_pa=sp, axis=-1
        )["dgz_omega_overlap"]
        kuchera = slr_kuchera(t_prof, p_prof, sfc_p_pa=sp, axis=-1)
        cobb = slr_cobb(t_prof, r_prof, w_prof, p_prof, sfc_p_pa=sp, axis=-1)
        phys_slr = slr_physics_composite(
            t_prof,
            r_prof,
            w_prof,
            p_prof,
            tw_sfc_c=tw2m_c,
            wind_10m_mps=wind_10m,
            rh_low_level=r2m,
            shelter_m=self.shelter_m,
            settling_hours=self.settling_hours,
            sfc_p_pa=sp,
            axis=-1,
        )

        qsf_kuchera = tp_mm * p_snow * kuchera
        qsf_cobb = tp_mm * p_snow * cobb
        qsf_phys = tp_mm * p_snow * phys_slr

        stacked = np.stack(
            [
                tw2m_k,
                snow_lvl_out["snow_level_m"],
                snow_lvl_out["max_warm_nose_tw_c"],
                p_snow,
                dgz,
                kuchera,
                cobb,
                phys_slr,
                qsf_kuchera,
                qsf_cobb,
                qsf_phys,
            ],
            axis=0,
        ).astype(np.float32)

        out_data = np.moveaxis(stacked, 0, var_axis)
        out_coords = {
            k: (self.out_variables.copy() if k == "variable" else v)
            for k, v in x.coords.items()
        }
        return xr.DataArray(out_data, dims=x.dims, coords=out_coords)
