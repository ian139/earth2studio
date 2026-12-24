"""Compute 30m Copernicus GLO-30 DEM terrain features for pilot backtest stations."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from snowfall.backtest.truth import BACKTEST_DATA_DIR, load_truth
from snowfall.terrain import EARTH_RADIUS_M, horn_gradient

DEM_DIR = Path("/Users/ian/Projects/earth2studio/snowfall/data/dem_tiles")
TERRAIN_PARQUET = BACKTEST_DATA_DIR / "pilot_terrain.parquet"


def _tile_path(lat: float, lon: float) -> Path:
    lat_i = math.floor(lat)
    lon_i = math.floor(lon)
    ns = "N" if lat_i >= 0 else "S"
    ew = "E" if lon_i >= 0 else "W"
    name = f"Copernicus_DSM_COG_10_{ns}{abs(lat_i):02d}_00_{ew}{abs(lon_i):03d}_00_DEM.tif"
    return DEM_DIR / name


def compute_pilot_terrain(*, force: bool = False) -> pd.DataFrame:
    """Extract static 30m DEM slope, aspect, gradient, and shelter for all 21 pilot stations."""
    BACKTEST_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if TERRAIN_PARQUET.exists() and not force:
        return pd.read_parquet(TERRAIN_PARQUET)

    from PIL import Image

    stations_df, _ = load_truth()
    rows: list[dict[str, object]] = []
    tile_cache: dict[Path, np.ndarray] = {}

    for st in stations_df.itertuples(index=False):
        lat, lon = float(st.lat), float(st.lon)
        lat_i = math.floor(lat)
        lon_i = math.floor(lon)
        path = _tile_path(lat, lon)
        if not path.exists():
            rows.append(
                {
                    "station_id": st.station_id,
                    "dem_elev_m": np.nan,
                    "slope_deg": np.nan,
                    "aspect_sin": np.nan,
                    "aspect_cos": np.nan,
                    "grad_z_x": np.nan,
                    "grad_z_y": np.nan,
                    "shelter_m": np.nan,
                }
            )
            continue

        if path not in tile_cache:
            with Image.open(path) as img:
                tile_cache[path] = np.asarray(img, dtype=np.float32)
        arr = tile_cache[path]
        h, w = arr.shape
        # Copernicus GLO-30 tile spans [lat_i, lat_i+1] north-to-south, [lon_i, lon_i+1] west-to-east.
        r = int(np.clip(round((lat_i + 1.0 - lat) * (h - 1)), 0, h - 1))
        c = int(np.clip(round((lon - lon_i) * (w - 1)), 0, w - 1))

        rad_sh = 33
        r0 = max(0, r - rad_sh)
        r1 = min(h, r + rad_sh + 1)
        c0 = max(0, c - rad_sh)
        c1 = min(w, c + rad_sh + 1)
        z = arr[r0:r1, c0:c1].astype(np.float64)
        z_north = z[::-1, :]
        cr = (r1 - r0 - 1) - (r - r0)
        cc = c - c0

        dlat = 1.0 / max(h - 1, 1)
        dlon = 1.0 / max(w - 1, 1)
        dy_m = math.radians(dlat) * EARTH_RADIUS_M
        dx_m = math.radians(dlon) * EARTH_RADIUS_M * math.cos(math.radians(lat))

        z_center = float(z_north[cr, cc])
        shelter_m = float(np.nanmean(z_north) - z_center)

        s0, s1 = max(0, cr - 10), min(z_north.shape[0], cr + 11)
        t0, t1 = max(0, cc - 10), min(z_north.shape[1], cc + 11)
        dz_dx_g, dz_dy_g = horn_gradient(z_north[s0:s1, t0:t1], dx_m, dy_m)
        gx = float(np.nanmean(dz_dx_g))
        gy = float(np.nanmean(dz_dy_g))
        slope_deg = math.degrees(math.atan(math.hypot(gx, gy)))
        aspect_rad = math.atan2(-gx, -gy)
        rows.append(
            {
                "station_id": st.station_id,
                "dem_elev_m": round(z_center, 1),
                "slope_deg": round(slope_deg, 2),
                "aspect_sin": round(math.sin(aspect_rad), 4),
                "aspect_cos": round(math.cos(aspect_rad), 4),
                "grad_z_x": round(gx, 5),
                "grad_z_y": round(gy, 5),
                "shelter_m": round(shelter_m, 1),
            }
        )

    out = pd.DataFrame(rows)
    out.to_parquet(TERRAIN_PARQUET, index=False)
    return out


if __name__ == "__main__":
    df = compute_pilot_terrain(force=True)
    print(df.to_string(index=False))
