"""High-resolution DEM terrain features and orographic forcing math for Phase 1."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import httpx
import numpy as np
import pandas as pd

from snowfall.catalog import PilotCatalog, PilotResort

GRAVITY_MPS2 = 9.80665
EARTH_RADIUS_M = 6_371_000.0
USGS_3DEP_IMAGESERVER = (
    "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
)
COPERNICUS_GLO30_S3 = "https://copernicus-dem-30m.s3.amazonaws.com"


@dataclass(frozen=True)
class TerrainFeatures:
    """Static high-resolution terrain attributes at a point (resort or station)."""

    elevation_m: float
    slope_deg: float
    aspect_deg: float  # meteorological azimuth: 0=N, 90=E, 180=S, 270=W
    grad_z_x: float  # dz/dx (eastward, m/m)
    grad_z_y: float  # dz/dy (northward, m/m)
    shelter_m: float  # neighborhood_mean_z - z_center (+ sheltered bowl, - exposed ridge)
    sector_upslope: np.ndarray  # shape (n_sectors,), positive when wind FROM sector forces upslope


def horn_gradient(
    z_m: np.ndarray, dx_m: float, dy_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(dz_dx, dz_dy)` on a 2D elevation grid using Horn's 3x3 kernel.

    Grid convention: axis 0 increases northward (`+y`), axis 1 increases eastward (`+x`).
    """
    z = np.asarray(z_m, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] < 3 or z.shape[1] < 3:
        raise ValueError(f"Expected 2D DEM grid with shape >= (3, 3), got {z.shape}")

    zp = np.pad(z, 1, mode="edge")
    # Row 0 is south (y-1), row 2 is north (y+1); col 0 is west (x-1), col 2 is east (x+1).
    dz_dx = (
        (zp[2:, 2:] + 2.0 * zp[1:-1, 2:] + zp[:-2, 2:])
        - (zp[2:, :-2] + 2.0 * zp[1:-1, :-2] + zp[:-2, :-2])
    ) / (8.0 * float(dx_m))
    dz_dy = (
        (zp[2:, :-2] + 2.0 * zp[2:, 1:-1] + zp[2:, 2:])
        - (zp[:-2, :-2] + 2.0 * zp[:-2, 1:-1] + zp[:-2, 2:])
    ) / (8.0 * float(dy_m))
    return dz_dx, dz_dy


def slope_and_aspect(
    z_m: np.ndarray, dx_m: float, dy_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(slope_deg, aspect_deg)` where aspect is downhill azimuth (0=N, 90=E)."""
    dz_dx, dz_dy = horn_gradient(z_m, dx_m, dy_m)
    slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
    # Downhill vector is (-dz_dx, -dz_dy); azimuth clockwise from North = atan2(east, north)
    aspect_deg = np.degrees(np.arctan2(-dz_dx, -dz_dy)) % 360.0
    return slope_deg, aspect_deg


def topographic_shelter(
    z_m: np.ndarray, dx_m: float, dy_m: float, radius_m: float = 500.0
) -> np.ndarray:
    """Compute topographic shelter index (`mean_within_radius - z_center`, in meters).

    Positive values indicate a sheltered bowl/valley; negative values indicate an
    exposed ridge or summit crest.
    """
    z = np.asarray(z_m, dtype=np.float64)
    ny, nx = z.shape
    rx = max(1, int(round(radius_m / float(dx_m))))
    ry = max(1, int(round(radius_m / float(dy_m))))
    yy, xx = np.ogrid[-ry : ry + 1, -rx : rx + 1]
    kernel_mask = ((xx * dx_m) ** 2 + (yy * dy_m) ** 2) <= radius_m**2
    kernel_mask[ry, rx] = False
    offsets = np.argwhere(kernel_mask) - np.array([ry, rx])
    if len(offsets) == 0:
        return np.zeros_like(z)

    zp = np.pad(z, ((ry, ry), (rx, rx)), mode="edge")
    acc = np.zeros_like(z)
    for dy_i, dx_i in offsets:
        y0 = ry + int(dy_i)
        x0 = rx + int(dx_i)
        acc += zp[y0 : y0 + ny, x0 : x0 + nx]
    mean_nbr = acc / float(len(offsets))
    return mean_nbr - z


def directional_upslope_exposure(
    z_m: np.ndarray,
    dx_m: float,
    dy_m: float,
    *,
    n_sectors: int = 16,
    fetch_m: float = 1500.0,
    center_yx: tuple[int, int] | None = None,
) -> np.ndarray:
    """Compute directional upslope exposure across `n_sectors` wind-from azimuths.

    Sector `k` corresponds to wind blowing *from* azimuth `theta_k = 2*pi*k / n_sectors`
    (0=N, 90°=E, 180°=S, 270°=W). The flow unit vector is `(-sin(theta_k), -cos(theta_k))`.
    Along the upwind fetch toward the center point, positive values mean wind from
    sector `k` climbs terrain into the site (`z_center - z_upwind > 0`).
    """
    z = np.asarray(z_m, dtype=np.float64)
    ny, nx = z.shape
    cy, cx = center_yx if center_yx is not None else (ny // 2, nx // 2)
    z0 = z[cy, cx]

    # Sample at 33%, 66%, 100% of fetch_m along each upwind ray
    step_fracs = np.array([1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float64)
    exposure = np.zeros(n_sectors, dtype=np.float64)
    for k in range(n_sectors):
        theta = 2.0 * np.pi * k / float(n_sectors)
        # Upwind direction points *toward* where wind comes from: (+sin(theta), +cos(theta))
        ux = np.sin(theta)
        uy = np.cos(theta)
        slopes: list[float] = []
        for frac in step_fracs:
            dist = fetch_m * frac
            if dist <= 0.0:
                continue
            ix = int(np.clip(round(cx + (ux * dist) / float(dx_m)), 0, nx - 1))
            iy = int(np.clip(round(cy + (uy * dist) / float(dy_m)), 0, ny - 1))
            actual_dist = np.hypot((ix - cx) * dx_m, (iy - cy) * dy_m)
            if actual_dist > 0.0:
                slopes.append((z0 - z[iy, ix]) / actual_dist)
        exposure[k] = float(np.mean(slopes)) if slopes else 0.0
    return exposure


def extract_center_terrain_features(
    z_m: np.ndarray,
    dx_m: float,
    dy_m: float,
    *,
    n_sectors: int = 16,
    shelter_radius_m: float = 500.0,
    fetch_m: float = 1500.0,
) -> TerrainFeatures:
    """Extract all static Phase 1 terrain features at the center cell of a DEM patch."""
    z = np.asarray(z_m, dtype=np.float64)
    cy, cx = z.shape[0] // 2, z.shape[1] // 2
    dz_dx, dz_dy = horn_gradient(z, dx_m, dy_m)
    slope_deg, aspect_deg = slope_and_aspect(z, dx_m, dy_m)
    shelter = topographic_shelter(z, dx_m, dy_m, radius_m=shelter_radius_m)
    sectors = directional_upslope_exposure(
        z, dx_m, dy_m, n_sectors=n_sectors, fetch_m=fetch_m, center_yx=(cy, cx)
    )
    return TerrainFeatures(
        elevation_m=float(z[cy, cx]),
        slope_deg=float(slope_deg[cy, cx]),
        aspect_deg=float(aspect_deg[cy, cx]),
        grad_z_x=float(dz_dx[cy, cx]),
        grad_z_y=float(dz_dy[cy, cx]),
        shelter_m=float(shelter[cy, cx]),
        sector_upslope=sectors,
    )


def wind_from_azimuth_deg(
    u_mps: np.ndarray | float,
    v_mps: np.ndarray | float,
) -> np.ndarray:
    """Meteorological wind-from azimuth in degrees [0, 360) (0=N, 90=E, 180=S, 270=W)."""
    u = np.asarray(u_mps, dtype=np.float64)
    v = np.asarray(v_mps, dtype=np.float64)
    return np.degrees(np.arctan2(-u, -v)) % 360.0


def interpolate_sector_exposure(
    sector_upslope: np.ndarray,
    wind_from_deg: np.ndarray | float,
) -> np.ndarray:
    """Circularly interpolate directional upslope exposure at `wind_from_deg`.

    Accepts `sector_upslope` with shape `(n_sectors,)` or `(n_rows, n_sectors)`.
    """
    sectors = np.asarray(sector_upslope, dtype=np.float64)
    az = np.asarray(wind_from_deg, dtype=np.float64) % 360.0
    n_sectors = sectors.shape[-1]
    if n_sectors == 0:
        return np.zeros_like(az, dtype=np.float64)

    pos = (az / 360.0) * float(n_sectors)
    idx0 = np.floor(pos).astype(np.int64) % n_sectors
    idx1 = (idx0 + 1) % n_sectors
    frac = pos - np.floor(pos)

    if sectors.ndim == 1:
        v0 = sectors[idx0]
        v1 = sectors[idx1]
    else:
        rows = np.arange(sectors.shape[0])
        v0 = sectors[rows, idx0]
        v1 = sectors[rows, idx1]
    return (1.0 - frac) * v0 + frac * v1


def upslope_forcing(
    u_mps: np.ndarray | float,
    v_mps: np.ndarray | float,
    grad_z_x: np.ndarray | float,
    grad_z_y: np.ndarray | float,
) -> np.ndarray:
    """Orographic vertical velocity `w_oro = v . grad(z)` in m/s."""
    return np.asarray(u_mps, dtype=np.float64) * np.asarray(grad_z_x, dtype=np.float64) + (
        np.asarray(v_mps, dtype=np.float64) * np.asarray(grad_z_y, dtype=np.float64)
    )


def brunt_vaisala_frequency(
    t_k_low: np.ndarray | float,
    t_k_high: np.ndarray | float,
    p_pa_low: np.ndarray | float,
    p_pa_high: np.ndarray | float,
    dz_m: np.ndarray | float,
) -> np.ndarray:
    """Dry Brunt-Vaisala frequency `N = sqrt((g / theta_bar) * dtheta/dz)` in s^-1.

    Returns 0.0 for statically neutral or unstable layers (`dtheta/dz <= 0`).
    """
    kappa = 287.05 / 1004.67
    theta_low = np.asarray(t_k_low, dtype=np.float64) * (100_000.0 / np.asarray(p_pa_low, dtype=np.float64)) ** kappa
    theta_high = np.asarray(t_k_high, dtype=np.float64) * (100_000.0 / np.asarray(p_pa_high, dtype=np.float64)) ** kappa
    theta_bar = 0.5 * (theta_low + theta_high)
    dtheta_dz = (theta_high - theta_low) / np.asarray(dz_m, dtype=np.float64)
    n_sq = (GRAVITY_MPS2 / theta_bar) * dtheta_dz
    return np.sqrt(np.maximum(n_sq, 0.0))


def froude_number(
    wind_speed_mps: np.ndarray | float,
    brunt_vaisala_n: np.ndarray | float,
    barrier_height_m: np.ndarray | float,
    *,
    min_n: float = 1e-4,
) -> np.ndarray:
    """Orographic Froude number `Fr = U / (N * H)`.

    `Fr < 1`: blocked flow / upstream pooling (common in Green Mountains cold-air damming
    and Wasatch bench inversions). `Fr >= 1`: unblocked flow cresting the barrier.
    """
    u = np.maximum(np.asarray(wind_speed_mps, dtype=np.float64), 0.0)
    n_eff = np.maximum(np.asarray(brunt_vaisala_n, dtype=np.float64), min_n)
    h = np.maximum(np.asarray(barrier_height_m, dtype=np.float64), 1.0)
    return u / (n_eff * h)


def fetch_usgs_3dep_patch(
    lat: float,
    lon: float,
    *,
    half_width_m: float = 2000.0,
    resolution_m: float = 30.0,
    timeout: float = 30.0,
    client: httpx.Client | None = None,
) -> tuple[np.ndarray, float, float]:
    """Fetch a 30 m elevation patch (meters, south-to-north axis 0) from USGS 3DEP ImageServer."""
    dlat = np.degrees(half_width_m / EARTH_RADIUS_M)
    dlon = np.degrees(half_width_m / (EARTH_RADIUS_M * np.cos(np.radians(lat))))
    n_pix = max(5, int(round((2.0 * half_width_m) / resolution_m)) | 1)

    params = {
        "bbox": f"{lon - dlon:.6f},{lat - dlat:.6f},{lon + dlon:.6f},{lat + dlat:.6f}",
        "bboxSR": "4326",
        "imageSR": "4326",
        "size": f"{n_pix},{n_pix}",
        "format": "tiff",
        "pixelType": "F32",
        "interpolation": "RSP_BilinearInterpolation",
        "f": "image",
    }
    owns_client = client is None
    http = client or httpx.Client(timeout=timeout, follow_redirects=True)
    try:
        last_exc: Exception | None = None
        resp: httpx.Response | None = None
        for attempt in range(4):
            try:
                resp = http.get(USGS_3DEP_IMAGESERVER, params=params)
                if resp.status_code >= 500 and attempt < 3:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                resp.raise_for_status()
                break
            except (httpx.TimeoutException, httpx.HTTPStatusError) as exc:
                last_exc = exc
                if attempt < 3:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise
        if resp is None:
            raise RuntimeError("USGS 3DEP request failed without response") from last_exc
        # Decode uncompressed or deflate 32-bit float GeoTIFF via PIL/imageio if installed
        import io

        from PIL import Image

        with Image.open(io.BytesIO(resp.content)) as img:
            arr_north_up = np.asarray(img, dtype=np.float64)
    finally:
        if owns_client:
            http.close()

    # Flip north-up image so axis 0 increases northward (+y)
    z_m = arr_north_up[::-1, :]
    dx_m = (2.0 * half_width_m) / max(z_m.shape[1] - 1, 1)
    dy_m = (2.0 * half_width_m) / max(z_m.shape[0] - 1, 1)
    return z_m, dx_m, dy_m


def compute_station_orographic_priors(
    events_df: pd.DataFrame,
    catalog: PilotCatalog,
) -> dict[str, float]:
    """Compute public-domain stationary orographic precip enhancement priors per station.

    For each region, normalizes each station's winter (Nov-Apr) mean wet-day QPF
    relative to the regional median so coarse NWP QPF can be scaled without
    commercial-restricted PRISM redistribution.
    """
    if events_df.empty:
        return {s.station_id: 1.0 for s in catalog.stations}

    df = events_df.copy()
    dt = pd.to_datetime(df["obs_time_utc"], utc=True)
    winter = df[dt.dt.month.isin([11, 12, 1, 2, 3, 4]) & (df["qpf_mm"] > 0.0)]
    if winter.empty:
        return {s.station_id: 1.0 for s in catalog.stations}

    station_means = winter.groupby("station_id")["qpf_mm"].mean().to_dict()
    priors: dict[str, float] = {}
    for region in ("wasatch", "green_mountains"):
        reg_stations = [s.station_id for s in catalog.stations_for_region(region)]
        vals = [station_means[sid] for sid in reg_stations if sid in station_means]
        reg_med = float(np.median(vals)) if vals else 1.0
        for sid in reg_stations:
            if sid in station_means and reg_med > 0.0:
                priors[sid] = float(np.clip(station_means[sid] / reg_med, 0.5, 2.5))
            else:
                priors[sid] = 1.0
    return priors


def build_pilot_terrain_table(
    resorts: Iterable[PilotResort],
    *,
    n_sectors: int = 16,
    half_width_m: float = 2000.0,
    resolution_m: float = 30.0,
) -> pd.DataFrame:
    """Fetch USGS 3DEP patches and extract static terrain features for pilot resorts."""
    rows: list[dict[str, object]] = []
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        for r in resorts:
            z_m, dx_m, dy_m = fetch_usgs_3dep_patch(
                r.lat,
                r.lon,
                half_width_m=half_width_m,
                resolution_m=resolution_m,
                client=client,
            )
            tf = extract_center_terrain_features(z_m, dx_m, dy_m, n_sectors=n_sectors)
            rec: dict[str, object] = {
                "entity_type": "resort",
                "entity_id": r.slug,
                "resort_slug": r.slug,
                "region": r.region,
                "lat": r.lat,
                "lon": r.lon,
                "dem_elevation_m": tf.elevation_m,
                "slope_deg": tf.slope_deg,
                "aspect_deg": tf.aspect_deg,
                "grad_z_x": tf.grad_z_x,
                "grad_z_y": tf.grad_z_y,
                "shelter_m": tf.shelter_m,
            }
            for k, val in enumerate(tf.sector_upslope):
                rec[f"upslope_s{k:02d}"] = float(val)
            rows.append(rec)
    return pd.DataFrame(rows)


def _copernicus_tile_name(lat_floor: int, lon_floor: int) -> str:
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lon_floor >= 0 else "W"
    return f"Copernicus_DSM_COG_10_{ns}{abs(lat_floor):02d}_00_{ew}{abs(lon_floor):03d}_00_DEM"


def fetch_copernicus_glo30_patch(
    lat: float,
    lon: float,
    *,
    half_width_m: float = 2000.0,
    tile_cache_dir: Path | str = Path("snowfall/data/dem_tiles"),
    timeout: float = 60.0,
    client: httpx.Client | None = None,
) -> tuple[np.ndarray, float, float]:
    """Fetch a ~30 m elevation patch from public AWS Open Data Copernicus GLO-30 COG tiles.

    Caches 1x1 deg tiles locally in `tile_cache_dir` so extracting dozens of resorts
    and stations in Wasatch/Green Mountains downloads only ~5-6 static S3 tiles total.
    """
    from PIL import Image

    lat_f = math.floor(lat)
    lon_f = math.floor(lon)
    tile_name = _copernicus_tile_name(lat_f, lon_f)
    cache_dir = Path(tile_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tif_path = cache_dir / f"{tile_name}.tif"

    if not tif_path.exists():
        url = f"{COPERNICUS_GLO30_S3}/{tile_name}/{tile_name}.tif"
        owns_client = client is None
        http = client or httpx.Client(timeout=timeout, follow_redirects=True)
        try:
            resp = http.get(url)
            resp.raise_for_status()
            tif_path.write_bytes(resp.content)
        finally:
            if owns_client:
                http.close()

    with Image.open(tif_path) as img:
        tile_north_up = np.asarray(img, dtype=np.float64)

    ny, nx = tile_north_up.shape
    # Tile spans [lat_f, lat_f + 1] north-to-south (row 0 = lat_f + 1) and [lon_f, lon_f + 1] west-to-east
    cy = int(np.clip(round(((lat_f + 1.0) - lat) * (ny - 1)), 0, ny - 1))
    cx = int(np.clip(round((lon - lon_f) * (nx - 1)), 0, nx - 1))

    dy_m = (math.pi / 180.0 * EARTH_RADIUS_M) / max(ny - 1, 1)
    dx_m = (math.pi / 180.0 * EARTH_RADIUS_M * math.cos(math.radians(lat))) / max(nx - 1, 1)
    hy = max(2, int(round(half_width_m / dy_m)))
    hx = max(2, int(round(half_width_m / dx_m)))

    y0, y1 = max(0, cy - hy), min(ny, cy + hy + 1)
    x0, x1 = max(0, cx - hx), min(nx, cx + hx + 1)
    patch_north_up = tile_north_up[y0:y1, x0:x1]
    # Flip so axis 0 increases northward (+y)
    return patch_north_up[::-1, :], dx_m, dy_m


def build_full_pilot_terrain_table(
    catalog: PilotCatalog,
    events_df: pd.DataFrame | None = None,
    *,
    n_sectors: int = 16,
    half_width_m: float = 2000.0,
    resolution_m: float = 30.0,
    dem_source: str = "copernicus_glo30",
    tile_cache_dir: Path | str = Path("snowfall/data/dem_tiles"),
) -> pd.DataFrame:
    """Fetch 30 m DEM terrain features for all 24 pilot resorts + 14 stations + priors."""
    priors = (
        compute_station_orographic_priors(events_df, catalog)
        if events_df is not None
        else {s.station_id: 1.0 for s in catalog.stations}
    )

    def _patch(lat: float, lon: float, client: httpx.Client) -> tuple[np.ndarray, float, float]:
        if dem_source == "usgs_3dep":
            return fetch_usgs_3dep_patch(
                lat, lon, half_width_m=half_width_m, resolution_m=resolution_m, client=client
            )
        return fetch_copernicus_glo30_patch(
            lat, lon, half_width_m=half_width_m, tile_cache_dir=tile_cache_dir, client=client
        )

    rows: list[dict[str, object]] = []
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        for r in catalog.resorts:
            z_m, dx_m, dy_m = _patch(r.lat, r.lon, client)
            tf = extract_center_terrain_features(z_m, dx_m, dy_m, n_sectors=n_sectors)
            rec: dict[str, object] = {
                "entity_type": "resort",
                "entity_id": r.slug,
                "region": r.region,
                "lat": r.lat,
                "lon": r.lon,
                "dem_elevation_m": tf.elevation_m,
                "slope_deg": tf.slope_deg,
                "aspect_deg": tf.aspect_deg,
                "grad_z_x": tf.grad_z_x,
                "grad_z_y": tf.grad_z_y,
                "shelter_m": tf.shelter_m,
                "orographic_prior": priors.get(r.primary_station_id or "", 1.0),
            }
            for k, val in enumerate(tf.sector_upslope):
                rec[f"upslope_s{k:02d}"] = float(val)
            rows.append(rec)

        for s in catalog.stations:
            z_m, dx_m, dy_m = _patch(s.lat, s.lon, client)
            tf = extract_center_terrain_features(z_m, dx_m, dy_m, n_sectors=n_sectors)
            rec = {
                "entity_type": "station",
                "entity_id": s.station_id,
                "region": s.region,
                "lat": s.lat,
                "lon": s.lon,
                "dem_elevation_m": tf.elevation_m,
                "slope_deg": tf.slope_deg,
                "aspect_deg": tf.aspect_deg,
                "grad_z_x": tf.grad_z_x,
                "grad_z_y": tf.grad_z_y,
                "shelter_m": tf.shelter_m,
                "orographic_prior": priors.get(s.station_id, 1.0),
            }
            for k, val in enumerate(tf.sector_upslope):
                rec[f"upslope_s{k:02d}"] = float(val)
            rows.append(rec)
    return pd.DataFrame(rows)
