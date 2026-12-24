"""Static precomputed 4-tap bilinear LCC -> LatLon reprojection LUT."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import Proj


@dataclass
class ReprojectionLUT:
    """Precomputed 4-tap bilinear gather indices and weights."""

    src_shape: tuple[int, int]
    dst_shape: tuple[int, ...]
    idx: np.ndarray
    weights: np.ndarray
    valid: np.ndarray

    def apply(self, field_2d: np.ndarray, fill: float = 0.0) -> np.ndarray:
        """Apply the 4-tap bilinear gather to a 2D source field.

        Returns a ``float32`` array of shape ``dst_shape``.
        """
        if np.ma.isMaskedArray(field_2d):
            src = np.ma.filled(field_2d, np.nan).astype(np.float32, copy=False)
        else:
            src = np.asarray(field_2d, dtype=np.float32)

        expected = self.src_shape[0] * self.src_shape[1]
        flat = src.ravel()
        if flat.size != expected:
            raise ValueError(
                f"Expected source field with {expected} elements "
                f"(shape {self.src_shape}), got {flat.size}"
            )

        out = (
            flat[self.idx[0]] * self.weights[0]
            + flat[self.idx[1]] * self.weights[1]
            + flat[self.idx[2]] * self.weights[2]
            + flat[self.idx[3]] * self.weights[3]
        )
        out = out.astype(np.float32, copy=False)
        if not np.all(self.valid) or not np.all(np.isfinite(out)):
            out = np.where(self.valid & np.isfinite(out), out, np.float32(fill))
        return out

    def save(self, path: str | Path) -> Path:
        """Persist LUT arrays to a ``.npz`` file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out_path,
            src_shape=np.asarray(self.src_shape, dtype=np.int32),
            dst_shape=np.asarray(self.dst_shape, dtype=np.int32),
            idx=self.idx.astype(np.int32, copy=False),
            weights=self.weights.astype(np.float32, copy=False),
            valid=self.valid.astype(np.bool_, copy=False),
        )
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> ReprojectionLUT:
        """Load a previously saved ``ReprojectionLUT`` from a ``.npz`` file."""
        with np.load(path) as data:
            src_shape_arr = data["src_shape"]
            dst_shape_arr = data["dst_shape"]
            return cls(
                src_shape=(int(src_shape_arr[0]), int(src_shape_arr[1])),
                dst_shape=tuple(int(v) for v in dst_shape_arr.tolist()),
                idx=np.asarray(data["idx"], dtype=np.int32),
                weights=np.asarray(data["weights"], dtype=np.float32),
                valid=np.asarray(data["valid"], dtype=np.bool_),
            )


def build_lcc_lut(
    projparams: dict[str, Any] | str,
    grid_x0: float,
    grid_y0: float,
    dx: float,
    dy: float,
    src_shape: tuple[int, int],
    dst_lats: np.ndarray,
    dst_lons: np.ndarray,
) -> ReprojectionLUT:
    """Build a 4-tap bilinear LUT from a projected (e.g. LCC) grid to target lat/lon.

    ``dx`` and ``dy`` may be signed to reflect grid scan direction relative to
    projected ``(x, y)`` coordinates.
    """
    ny, nx = int(src_shape[0]), int(src_shape[1])
    if ny < 2 or nx < 2:
        raise ValueError(f"src_shape must be at least (2, 2), got {src_shape}")

    lats = np.asarray(dst_lats, dtype=np.float64)
    lons = np.asarray(dst_lons, dtype=np.float64)
    if lats.shape != lons.shape:
        raise ValueError(
            f"dst_lats shape {lats.shape} does not match dst_lons shape {lons.shape}"
        )
    dst_shape = lats.shape

    proj = Proj(projparams)
    x, y = proj(lons, lats)

    fx = (x - float(grid_x0)) / float(dx)
    fy = (y - float(grid_y0)) / float(dy)

    valid = (
        np.isfinite(fx)
        & np.isfinite(fy)
        & (fx >= 0.0)
        & (fx <= float(nx - 1))
        & (fy >= 0.0)
        & (fy <= float(ny - 1))
    )

    fx_safe = np.where(valid, fx, 0.0)
    fy_safe = np.where(valid, fy, 0.0)

    ix0 = np.clip(np.floor(fx_safe).astype(np.int32), 0, nx - 2)
    iy0 = np.clip(np.floor(fy_safe).astype(np.int32), 0, ny - 2)
    ix1 = ix0 + 1
    iy1 = iy0 + 1

    tx = np.clip(fx_safe - ix0, 0.0, 1.0)
    ty = np.clip(fy_safe - iy0, 0.0, 1.0)

    idx = np.empty((4, *dst_shape), dtype=np.int32)
    idx[0] = iy0 * nx + ix0
    idx[1] = iy0 * nx + ix1
    idx[2] = iy1 * nx + ix0
    idx[3] = iy1 * nx + ix1

    w00 = ((1.0 - tx) * (1.0 - ty)).astype(np.float32)
    w01 = (tx * (1.0 - ty)).astype(np.float32)
    w10 = ((1.0 - tx) * ty).astype(np.float32)
    w11 = (tx * ty).astype(np.float32)

    weights = np.empty((4, *dst_shape), dtype=np.float32)
    valid_f = valid.astype(np.float32)
    weights[0] = w00 * valid_f
    weights[1] = w01 * valid_f
    weights[2] = w10 * valid_f
    weights[3] = w11 * valid_f

    return ReprojectionLUT(
        src_shape=(ny, nx),
        dst_shape=dst_shape,
        idx=idx,
        weights=weights,
        valid=valid,
    )


def _grib_has_key(grb: Any, key: str) -> bool:
    if hasattr(grb, "has_key"):
        return bool(grb.has_key(key))
    if hasattr(grb, "keys"):
        return key in grb.keys()
    return False


def build_lut_from_grib_message(
    grb: Any,
    dst_lats: np.ndarray,
    dst_lons: np.ndarray,
) -> ReprojectionLUT:
    """Build a ``ReprojectionLUT`` directly from a ``pygrib`` message."""
    projparams = grb.projparams
    dx_key = "DxInMetres" if _grib_has_key(grb, "DxInMetres") else "DxInMeters"
    dy_key = "DyInMetres" if _grib_has_key(grb, "DyInMetres") else "DyInMeters"
    dx = float(grb[dx_key])
    dy = float(grb[dy_key])
    lat0 = float(grb["latitudeOfFirstGridPointInDegrees"])
    lon0 = float(grb["longitudeOfFirstGridPointInDegrees"])
    src_shape = (int(grb["Nj"]), int(grb["Ni"]))

    if _grib_has_key(grb, "iScansNegatively") and int(grb["iScansNegatively"]) == 1:
        dx = -abs(dx)
    elif _grib_has_key(grb, "iScansPositively") and int(grb["iScansPositively"]) == 0:
        dx = -abs(dx)
    if _grib_has_key(grb, "jScansPositively") and int(grb["jScansPositively"]) == 0:
        dy = -abs(dy)

    proj = Proj(projparams)
    grid_x0, grid_y0 = proj(lon0, lat0)

    # Verify projected origin and opposite corner against grb.latlons() when available.
    if hasattr(grb, "latlons"):
        lats_src, lons_src = grb.latlons()
        ny, nx = src_shape
        if lats_src.shape == src_shape and lons_src.shape == src_shape:
            x_end, y_end = proj(float(lons_src[-1, -1]), float(lats_src[-1, -1]))
            if abs(dx) > 0 and (x_end - grid_x0) * dx < 0:
                dx = -dx
            if abs(dy) > 0 and (y_end - grid_y0) * dy < 0:
                dy = -dy

    return build_lcc_lut(
        projparams=projparams,
        grid_x0=grid_x0,
        grid_y0=grid_y0,
        dx=dx,
        dy=dy,
        src_shape=src_shape,
        dst_lats=dst_lats,
        dst_lons=dst_lons,
    )
