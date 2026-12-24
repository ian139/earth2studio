"""CONUS overview and sparse mountain-corridor grid definitions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

DEFAULT_LAYERS: tuple[str, ...] = ("snow_qpf", "phase_env")


@dataclass(frozen=True)
class GridSpec:
    """Regular lat/lon grid specification matching the WebGL2 binary layout.

    ``bounds`` is ``((south_lat, west_lon), (north_lat, east_lon))``.
    Row ``y = 0`` corresponds to the NORTH edge (``bounds[1][0]``) and
    ``y = height - 1`` to the SOUTH edge (``bounds[0][0]``).
    Column ``x = 0`` corresponds to the WEST edge (``bounds[0][1]``) and
    ``x = width - 1`` to the EAST edge (``bounds[1][1]``).
    """

    grid_id: str
    name: str
    width: int
    height: int
    bounds: tuple[tuple[float, float], tuple[float, float]]
    center: tuple[float, float]
    zoom: float

    @property
    def south(self) -> float:
        return self.bounds[0][0]

    @property
    def west(self) -> float:
        return self.bounds[0][1]

    @property
    def north(self) -> float:
        return self.bounds[1][0]

    @property
    def east(self) -> float:
        return self.bounds[1][1]

    def lats(self) -> np.ndarray:
        """1D latitude coordinates ordered NORTH -> SOUTH (``y=0`` is north)."""
        return np.linspace(self.north, self.south, self.height, dtype=np.float64)

    def lons(self) -> np.ndarray:
        """1D longitude coordinates ordered WEST -> EAST (``x=0`` is west)."""
        return np.linspace(self.west, self.east, self.width, dtype=np.float64)

    def latlon_mesh(self) -> tuple[np.ndarray, np.ndarray]:
        """2D ``(lats, lons)`` arrays of shape ``(height, width)``."""
        lat_1d = self.lats()
        lon_1d = self.lons()
        lon_2d, lat_2d = np.meshgrid(lon_1d, lat_1d)
        return lat_2d, lon_2d

    def to_manifest_entry(
        self,
        frames: int,
        layers: Sequence[str] = DEFAULT_LAYERS,
    ) -> dict[str, object]:
        """Serialize this grid's metadata for ``manifest.json``."""
        return {
            "width": int(self.width),
            "height": int(self.height),
            "frames": int(frames),
            "bounds": [
                [float(self.south), float(self.west)],
                [float(self.north), float(self.east)],
            ],
            "layers": list(layers),
        }


CONUS_GRIDS: dict[str, GridSpec] = {
    "conus": GridSpec(
        grid_id="conus",
        name="CONUS & Southern Canada Overview",
        width=512,
        height=256,
        bounds=((24.0, -128.0), (55.6, -66.5)),
        center=(39.5, -98.5),
        zoom=4.2,
    ),
    "pnw": GridSpec(
        grid_id="pnw",
        name="Pacific Northwest",
        width=384,
        height=384,
        bounds=((42.0, -124.5), (49.2, -116.5)),
        center=(45.6, -120.5),
        zoom=6.8,
    ),
    "sierra": GridSpec(
        grid_id="sierra",
        name="Sierra Nevada",
        width=384,
        height=384,
        bounds=((36.2, -122.0), (41.8, -117.5)),
        center=(39.0, -119.75),
        zoom=7.0,
    ),
    "wasatch_tetons": GridSpec(
        grid_id="wasatch_tetons",
        name="Wasatch & Tetons",
        width=384,
        height=384,
        bounds=((39.5, -112.8), (44.8, -108.8)),
        center=(42.15, -110.8),
        zoom=7.0,
    ),
    "colorado_rockies": GridSpec(
        grid_id="colorado_rockies",
        name="Colorado Rockies",
        width=384,
        height=384,
        bounds=((36.8, -109.2), (41.5, -104.5)),
        center=(39.15, -106.85),
        zoom=7.0,
    ),
    "northern_rockies": GridSpec(
        grid_id="northern_rockies",
        name="Northern Rockies",
        width=384,
        height=384,
        bounds=((43.5, -117.2), (49.0, -109.5)),
        center=(46.25, -113.35),
        zoom=6.8,
    ),
    "northeast": GridSpec(
        grid_id="northeast",
        name="Northeast",
        width=384,
        height=384,
        bounds=((41.2, -76.0), (46.8, -68.0)),
        center=(44.0, -72.0),
        zoom=6.8,
    ),
    "canadian_rockies": GridSpec(
        grid_id="canadian_rockies",
        name="Canadian Rockies & BC",
        width=384,
        height=384,
        bounds=((48.8, -124.5), (54.0, -113.5)),
        center=(51.4, -119.0),
        zoom=6.4,
    ),
}

CORRIDOR_IDS: tuple[str, ...] = tuple(
    gid for gid in CONUS_GRIDS if gid != "conus"
)
