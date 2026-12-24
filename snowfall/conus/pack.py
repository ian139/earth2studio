"""RGBA8 texture packing and immutable cycle bundle writer for WebGL2."""

from __future__ import annotations

import concurrent.futures
import gzip
import json
import math
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from snowfall.conus.nbm_ingest import ConusCycleData
from snowfall.conus.regions import DEFAULT_LAYERS

PACKING_V3 = "planar_td_sd_v3"
SNOW_MAX_IN = 96.0
QPF_MAX_IN = 16.0
SNOW_LEVEL_STEP_FT = 60.0
SNOW_LEVEL_MISSING_BYTE = 255
SNOW_LEVEL_MAX_FT = 15240.0
SLR_MAX = 30.0
GUST_MAX_MPH = 127.0


def _encode_sqrt_u8(values: np.ndarray, max_val: float) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    clamped = np.clip(np.nan_to_num(arr, nan=0.0, posinf=max_val, neginf=0.0), 0.0, max_val)
    scaled = np.rint(255.0 * np.sqrt(clamped / np.float32(max_val)))
    return np.clip(scaled, 0.0, 255.0).astype(np.uint8)


def encode_snow_qpf_rgba8(
    snow_p50_in: np.ndarray,
    snow_p90_in: np.ndarray,
    snow_p10_in: np.ndarray,
    qpf_in: np.ndarray,
    snow_max_in: float = SNOW_MAX_IN,
    qpf_max_in: float = QPF_MAX_IN,
) -> np.ndarray:
    """Pack ``(snow_p50, snow_p90, snow_p10, qpf)`` into ``RGBA8`` ``uint8`` array."""
    r = _encode_sqrt_u8(snow_p50_in, snow_max_in)
    g = _encode_sqrt_u8(snow_p90_in, snow_max_in)
    b = _encode_sqrt_u8(snow_p10_in, snow_max_in)
    a = _encode_sqrt_u8(qpf_in, qpf_max_in)
    return np.stack((r, g, b, a), axis=-1).astype(np.uint8, copy=False)


def decode_snow_qpf_rgba8(
    rgba: np.ndarray,
    snow_max_in: float = SNOW_MAX_IN,
    qpf_max_in: float = QPF_MAX_IN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode ``RGBA8`` ``snow_qpf`` array back into ``float32`` inches."""
    arr = np.asarray(rgba, dtype=np.float32)
    inv_255 = np.float32(1.0 / 255.0)
    snow_max = np.float32(snow_max_in)
    p50 = snow_max * np.square(arr[..., 0] * inv_255)
    p90 = snow_max * np.square(arr[..., 1] * inv_255)
    p10 = snow_max * np.square(arr[..., 2] * inv_255)
    qpf = np.float32(qpf_max_in) * np.square(arr[..., 3] * inv_255)
    return p50, p90, p10, qpf


def encode_phase_env_rgba8(
    snow_level_ft: np.ndarray,
    slr: np.ndarray,
    ptype_code: np.ndarray,
    gust_mph: np.ndarray,
) -> np.ndarray:
    """Pack ``(snow_level_ft, slr, ptype_code, gust_mph)`` into ``RGBA8`` ``uint8``."""
    raw_lvl = np.asarray(snow_level_ft, dtype=np.float32)
    finite_lvl = np.isfinite(raw_lvl)
    lvl_safe = np.clip(np.where(finite_lvl, raw_lvl, 0.0), 0.0, SNOW_LEVEL_MAX_FT)
    r = np.where(
        finite_lvl,
        np.clip(np.rint(lvl_safe / np.float32(SNOW_LEVEL_STEP_FT)), 0.0, 254.0),
        np.float32(SNOW_LEVEL_MISSING_BYTE),
    ).astype(np.uint8)

    slr_c = np.clip(
        np.nan_to_num(np.asarray(slr, dtype=np.float32), nan=0.0, posinf=SLR_MAX, neginf=0.0),
        0.0,
        SLR_MAX,
    )
    g = np.clip(
        np.rint(slr_c * np.float32(255.0 / SLR_MAX)),
        0.0,
        255.0,
    ).astype(np.uint8)

    pt = np.clip(
        np.nan_to_num(np.asarray(ptype_code, dtype=np.float32), nan=0.0, posinf=255.0, neginf=0.0),
        0.0,
        255.0,
    )
    b = np.rint(pt).astype(np.uint8)

    gust_c = np.clip(
        np.nan_to_num(
            np.asarray(gust_mph, dtype=np.float32),
            nan=0.0,
            posinf=GUST_MAX_MPH,
            neginf=0.0,
        ),
        0.0,
        GUST_MAX_MPH,
    )
    a = np.clip(np.rint(gust_c * np.float32(2.0)), 0.0, 255.0).astype(np.uint8)

    return np.stack((r, g, b, a), axis=-1).astype(np.uint8, copy=False)


def decode_phase_env_rgba8(
    rgba: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode ``RGBA8`` ``phase_env`` array back into ``float32`` physical units."""
    arr = np.asarray(rgba, dtype=np.float32)
    snow_level_ft = np.where(
        arr[..., 0] >= np.float32(254.5),
        np.float32(np.nan),
        arr[..., 0] * np.float32(SNOW_LEVEL_STEP_FT),
    ).astype(np.float32, copy=False)
    slr = arr[..., 1] * np.float32(SLR_MAX / 255.0)
    ptype_code = arr[..., 2]
    gust_mph = arr[..., 3] * np.float32(0.5)
    return snow_level_ft, slr, ptype_code, gust_mph


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_cycle_snow_max_in(cycle_data: ConusCycleData) -> float:
    """Return cycle snow encoding ceiling rounded up to a 32-inch step."""
    max_cum_p90 = 0.0
    for gdata in cycle_data.grids.values():
        arr = np.asarray(gdata.cum_snow_p90_in, dtype=np.float32)
        if arr.size == 0:
            continue
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            continue
        grid_max = float(np.max(finite))
        if grid_max > max_cum_p90:
            max_cum_p90 = grid_max
    return float(max(SNOW_MAX_IN, math.ceil(max_cum_p90 / 32.0) * 32.0))


def encode_planar_td_sd(rgba_thw4: np.ndarray) -> bytes:
    """Losslessly pack ``(T, H, W, 4)`` uint8 via planar transpose + temporal/spatial delta."""
    arr = np.asarray(rgba_thw4, dtype=np.uint8)
    if arr.ndim != 4 or arr.shape[3] != 4:
        raise ValueError(f"Expected (T, H, W, 4) uint8 array, got shape {arr.shape}")
    planar = np.ascontiguousarray(arr.transpose(3, 0, 1, 2))
    td = planar.copy()
    if planar.shape[1] > 1:
        td[:, 1:] = np.subtract(planar[:, 1:], planar[:, :-1], dtype=np.uint8)
    sd = td.copy()
    if planar.shape[3] > 1:
        sd[:, :, :, 1:] = np.subtract(td[:, :, :, 1:], td[:, :, :, :-1], dtype=np.uint8)
    return sd.tobytes(order="C")


def decode_planar_td_sd(
    raw: bytes,
    frames: int,
    height: int,
    width: int,
) -> np.ndarray:
    """Inverse of ``encode_planar_td_sd`` returning ``(T, H, W, 4)`` uint8."""
    expected = frames * height * width * 4
    if len(raw) != expected:
        raise ValueError(f"Expected {expected} bytes for ({frames}, {height}, {width}, 4), got {len(raw)}")
    sd = np.frombuffer(raw, dtype=np.uint8).reshape((4, frames, height, width))
    td = np.cumsum(sd, axis=3, dtype=np.uint64).astype(np.uint8)
    planar = np.cumsum(td, axis=1, dtype=np.uint64).astype(np.uint8)
    return np.ascontiguousarray(planar.transpose(1, 2, 3, 0))


def build_manifest(
    cycle_data: ConusCycleData,
    snow_max_in: float | None = None,
) -> dict[str, object]:
    """Build the ``manifest.json`` dict matching the shared binary contract."""
    frames = len(cycle_data.lead_hours)
    resolved_snow_max = (
        compute_cycle_snow_max_in(cycle_data) if snow_max_in is None else float(snow_max_in)
    )
    return {
        "cycle_id": cycle_data.cycle_id,
        "init_time_utc": _iso_utc(cycle_data.init_time_utc),
        "generated_at_utc": _iso_utc(cycle_data.generated_at_utc),
        "snow_max_in": resolved_snow_max,
        "packing": PACKING_V3,
        "lead_hours": [int(h) for h in cycle_data.lead_hours],
        "valid_times_utc": [_iso_utc(dt) for dt in cycle_data.valid_times_utc],
        "grids": {
            gid: gdata.spec.to_manifest_entry(frames=frames, layers=DEFAULT_LAYERS)
            for gid, gdata in cycle_data.grids.items()
        },
    }


def _write_bytes_gzip(path: Path, payload: bytes, compresslevel: int = 6) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb", compresslevel=compresslevel) as f:
        f.write(payload)


def _write_json_atomic(path: Path, obj: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(obj, indent=2, sort_keys=False).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(encoded)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def write_conus_cycle_bundle(
    cycle_data: ConusCycleData,
    out_dir: str | Path,
) -> Path:
    """Write an immutable cycle bundle without advancing ``latest.json``."""
    root = Path(out_dir)
    cycle_dir = root / "cycles" / cycle_data.cycle_id
    cycle_dir.mkdir(parents=True, exist_ok=True)

    snow_max_in = compute_cycle_snow_max_in(cycle_data)

    def _pack_grid(item: tuple[str, object]) -> None:
        gid, gdata = item
        grid_dir = cycle_dir / gid
        snow_qpf = encode_snow_qpf_rgba8(
            gdata.cum_snow_p50_in,
            gdata.cum_snow_p90_in,
            gdata.cum_snow_p10_in,
            gdata.qpf_in,
            snow_max_in=snow_max_in,
        )
        phase_env = encode_phase_env_rgba8(
            gdata.snow_level_ft,
            gdata.slr,
            gdata.ptype,
            gdata.gust_mph,
        )
        _write_bytes_gzip(grid_dir / "snow_qpf.bin.gz", encode_planar_td_sd(snow_qpf))
        _write_bytes_gzip(grid_dir / "phase_env.bin.gz", encode_planar_td_sd(phase_env))

    items = list(cycle_data.grids.items())
    if len(items) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(items))) as pool:
            list(pool.map(_pack_grid, items))
    else:
        for item in items:
            _pack_grid(item)

    manifest = build_manifest(cycle_data, snow_max_in=snow_max_in)
    _write_json_atomic(cycle_dir / "manifest.json", manifest)
    return cycle_dir


def write_latest_cycle(cycle_dir: str | Path, out_dir: str | Path) -> Path:
    """Atomically advance ``latest.json`` to a fully written cycle directory."""
    cycle_path = Path(cycle_dir)
    manifest = json.loads((cycle_path / "manifest.json").read_text(encoding="utf-8"))
    cycle_id = str(manifest["cycle_id"])
    root = Path(out_dir)
    latest = {
        "cycle_id": cycle_id,
        "path": f"cycles/{cycle_id}",
        "init_time_utc": manifest["init_time_utc"],
        "generated_at_utc": manifest["generated_at_utc"],
        "manifest_path": f"cycles/{cycle_id}/manifest.json",
    }
    _write_json_atomic(root / "latest.json", latest)
    return root / "latest.json"
