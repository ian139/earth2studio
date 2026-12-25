"""Tests for CONUS grid definitions, LUT reprojection, NBM .idx ingest, and packing."""

from __future__ import annotations

import gzip
import json
import time
import urllib.error
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from pyproj import Proj

from snowfall.conus.lut import (
    ReprojectionLUT,
    build_lcc_lut,
    build_lut_from_grib_message,
)
from snowfall.conus.nbm_ingest import (
    METERS_TO_FEET,
    METERS_TO_INCHES,
    MM_TO_INCHES,
    MPS_TO_MPH,
    ConusCycleData,
    ConusGridData,
    derive_ptype,
    derive_slr,
    find_latest_nbm_cycle,
    parse_idx,
    select_nbm_messages,
)
from snowfall.conus.pack import (
    FAST_LAYERS,
    PACKING_V3,
    decode_gust,
    decode_phase_env_rgba8,
    decode_phase_map,
    decode_planar_td_sd,
    decode_snow_extra,
    decode_snow_p50,
    decode_snow_qpf_rgba8,
    encode_gust,
    encode_phase_env_rgba8,
    encode_phase_map,
    encode_planar_td_sd,
    encode_snow_extra,
    encode_snow_p50,
    encode_snow_qpf_rgba8,
    write_conus_cycle_bundle,
    write_latest_cycle,
)
from snowfall.conus.regions import CONUS_GRIDS, CORRIDOR_IDS

SYNTH_LCC_PROJ = {
    "proj": "lcc",
    "lat_1": 25.0,
    "lat_2": 25.0,
    "lat_0": 25.0,
    "lon_0": -95.0,
    "a": 6371229.0,
    "b": 6371229.0,
}


def test_conus_grids_contract() -> None:
    expected_ids = {
        "conus",
        "pnw",
        "sierra",
        "wasatch_tetons",
        "colorado_rockies",
        "northern_rockies",
        "northeast",
        "canadian_rockies",
    }
    assert set(CONUS_GRIDS.keys()) == expected_ids
    assert set(CORRIDOR_IDS) == expected_ids - {"conus"}

    conus = CONUS_GRIDS["conus"]
    assert (conus.width, conus.height) == (512, 256)
    assert conus.bounds == ((24.0, -128.0), (55.6, -66.5))
    assert conus.center == (39.5, -98.5)
    assert conus.zoom == 4.2

    lats, lons = conus.latlon_mesh()
    assert lats.shape == (256, 512)
    assert lons.shape == (256, 512)
    # y=0 is NORTH edge, y=H-1 is SOUTH edge
    assert np.isclose(lats[0, 0], conus.north)
    assert np.isclose(lats[-1, 0], conus.south)
    # x=0 is WEST edge, x=W-1 is EAST edge
    assert np.isclose(lons[0, 0], conus.west)
    assert np.isclose(lons[0, -1], conus.east)

    for cid in CORRIDOR_IDS:
        spec = CONUS_GRIDS[cid]
        assert (spec.width, spec.height) == (384, 384)


def test_reprojection_lut_exact_bilinear_and_roundtrip(tmp_path: Path) -> None:
    proj = Proj(SYNTH_LCC_PROJ)
    nx, ny = 80, 60
    dx, dy = 25000.0, 25000.0
    x0, y0 = -1_000_000.0, 1_500_000.0

    # Construct a strictly linear function in LCC grid index space: f(iy, ix) = 2*ix + 3*iy + 5.
    # Bilinear interpolation of any linear field MUST be exact to float32 precision.
    iy, ix = np.indices((ny, nx), dtype=np.float32)
    src_field = 2.0 * ix + 3.0 * iy + 5.0

    dst_lats = np.array([[39.5, 40.2, 41.0], [42.1, 43.0, 10.0]], dtype=np.float64)
    dst_lons = np.array([[-105.0, -100.0, -95.0], [-92.0, -88.0, -160.0]], dtype=np.float64)

    lut = build_lcc_lut(
        projparams=SYNTH_LCC_PROJ,
        grid_x0=x0,
        grid_y0=y0,
        dx=dx,
        dy=dy,
        src_shape=(ny, nx),
        dst_lats=dst_lats,
        dst_lons=dst_lons,
    )

    x_dst, y_dst = proj(dst_lons, dst_lats)
    fx = (x_dst - x0) / dx
    fy = (y_dst - y0) / dy
    expected = 2.0 * fx + 3.0 * fy + 5.0

    out = lut.apply(src_field, fill=-999.0)
    assert out.dtype == np.float32
    assert out.shape == dst_lats.shape
    assert bool(lut.valid[-1, -1]) is False
    assert out[-1, -1] == -999.0
    np.testing.assert_allclose(out[lut.valid], expected[lut.valid], rtol=1e-5, atol=1e-4)

    # Save / load round-trip
    lut_path = tmp_path / "test_lut.npz"
    lut.save(lut_path)
    loaded = ReprojectionLUT.load(lut_path)
    assert loaded.src_shape == lut.src_shape
    assert loaded.dst_shape == lut.dst_shape
    np.testing.assert_array_equal(loaded.idx, lut.idx)
    np.testing.assert_allclose(loaded.weights, lut.weights)
    np.testing.assert_array_equal(loaded.valid, lut.valid)
    np.testing.assert_allclose(loaded.apply(src_field, fill=-999.0), out)


def test_build_lut_from_grib_message_mock() -> None:
    proj = Proj(SYNTH_LCC_PROJ)
    ny, nx = 20, 30
    dx, dy = 50000.0, 50000.0
    x0, y0 = -750_000.0, 1_500_000.0
    lon0, lat0 = proj(x0, y0, inverse=True)

    class _FakeGrib:
        projparams = SYNTH_LCC_PROJ

        def __getitem__(self, key: str) -> float | int:
            return {
                "DxInMeters": dx,
                "DyInMeters": dy,
                "latitudeOfFirstGridPointInDegrees": lat0,
                "longitudeOfFirstGridPointInDegrees": lon0,
                "Nj": ny,
                "Ni": nx,
                "iScansPositively": 1,
                "jScansPositively": 1,
            }[key]

        def has_key(self, key: str) -> bool:
            return key in {
                "DxInMeters",
                "DyInMeters",
                "latitudeOfFirstGridPointInDegrees",
                "longitudeOfFirstGridPointInDegrees",
                "Nj",
                "Ni",
                "iScansPositively",
                "jScansPositively",
            }

    dst_lats, dst_lons = np.array([[41.0, 42.0]]), np.array([[-100.0, -95.0]])
    lut = build_lut_from_grib_message(_FakeGrib(), dst_lats, dst_lons)
    assert lut.src_shape == (ny, nx)
    assert lut.dst_shape == (1, 2)
    assert bool(np.all(lut.valid))


def test_reprojection_lut_speed_conus() -> None:
    src_shape = (1597, 2345)
    conus = CONUS_GRIDS["conus"]
    lats, lons = conus.latlon_mesh()
    lut = build_lcc_lut(
        projparams=SYNTH_LCC_PROJ,
        grid_x0=-2_763_204.0,
        grid_y0=-263_790.0,
        dx=2539.703,
        dy=2539.703,
        src_shape=src_shape,
        dst_lats=lats,
        dst_lons=lons,
    )
    field = np.ones(src_shape, dtype=np.float32)
    # Warm-up
    _ = lut.apply(field)
    t0 = time.perf_counter()
    out = lut.apply(field)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert out.shape == (256, 512)
    assert elapsed_ms < 50.0  # Typically ~1-3 ms


def test_parse_idx_and_select_nbm_messages() -> None:
    sample_idx = "\n".join(
        [
            "1:0:d=2026122400:TMP:2 m above ground:6 hour fcst:",
            "2:1024:d=2026122400:GUST:10 m above ground:6 hour fcst:",
            "3:2048:d=2026122400:APCP:surface:0-6 hour acc fcst:",
            "4:4096:d=2026122400:ASNOW:surface:0-6 hour acc fcst:",
            "5:6144:d=2026122400:ASNOW:surface:0-6 hour acc fcst:10% level",
            "6:8192:d=2026122400:ASNOW:surface:0-6 hour acc fcst:50% level",
            "7:10240:d=2026122400:ASNOW:surface:0-6 hour acc fcst:90% level",
            "8:12288:d=2026122400:ASNOW:surface:0-6 hour acc fcst:ens std dev",
            "9:14336:d=2026122400:SNOWLVL:0 m above mean sea level:6 hour fcst:",
            "10:15360:d=2026122400:SNOWLR:surface:6 hour fcst:50% level",
            "11:16000:d=2026122400:SNOWLR:surface:6 hour fcst:",
            "12:16384:d=2026122400:ASNOW:surface:6-12 hour acc fcst:50% level",
        ]
    )
    records = parse_idx(sample_idx)
    assert len(records) == 12
    assert (records[0].start_byte, records[0].end_byte) == (0, 1023)
    assert (records[3].start_byte, records[3].end_byte) == (4096, 6143)
    assert (records[-1].start_byte, records[-1].end_byte) == (16384, None)

    selected = select_nbm_messages(records, lead_hours=(6,))
    by_name = {m.field_name: m for m in selected}
    assert set(by_name.keys()) == {
        "temp_c",
        "gust_mph",
        "qpf",
        "snow_p50",
        "snow_main",
        "snow_level",
        "slr",
    }
    # The median and the main number are separate fields.
    assert by_name["snow_p50"].record.msg_num == 6
    assert by_name["slr"].record.msg_num == 11
    assert np.isclose(by_name["slr"].unit_scale, 1.0)
    assert np.isclose(by_name["snow_p50"].unit_scale, METERS_TO_INCHES)
    assert not by_name["snow_main"].record.extra
    assert np.isclose(by_name["snow_main"].unit_scale, METERS_TO_INCHES)
    assert np.isclose(by_name["qpf"].unit_scale, MM_TO_INCHES)
    assert np.isclose(by_name["snow_level"].unit_scale, METERS_TO_FEET)
    assert np.isclose(by_name["gust_mph"].unit_scale, MPS_TO_MPH)
    assert by_name["temp_c"].unit_offset == -273.15

    # Lead 12 should fall back cleanly to 50% level when deterministic is absent.
    sel_12 = select_nbm_messages(records, lead_hours=(12,))
    assert len(sel_12) == 1
    assert sel_12[0].field_name == "snow_p50"
    assert sel_12[0].record.msg_num == 12


def test_select_nbm_messages_rejects_1h_and_dt1_windows() -> None:
    sample_idx = "\n".join(
        [
            "1:0:d=2026122400:APCP:surface:5-6 hour acc fcst:",
            "2:1024:d=2026122400:ASNOW:surface:5-6 hour acc fcst:50% level",
            "3:2048:d=2026122400:APCP:surface:0-6 hour acc fcst:",
            "4:3072:d=2026122400:ASNOW:surface:0-6 hour acc fcst:50% level",
            "5:4096:d=2026122400:APCP:surface:53-54 hour acc fcst:",
            "6:5120:d=2026122400:ASNOW:surface:53-54 hour acc fcst:50% level",
            "7:6144:d=2026122400:APCP:surface:48-54 hour acc fcst:dt=1 hour",
            "8:7168:d=2026122400:ASNOW:surface:48-54 hour acc fcst:dt=1 hour:50% level",
            "9:8192:d=2026122400:APCP:surface:48-54 hour acc fcst:",
            "10:9216:d=2026122400:ASNOW:surface:48-54 hour acc fcst:50% level",
        ]
    )
    records = parse_idx(sample_idx)
    selected = select_nbm_messages(records, lead_hours=(6, 54))
    by_key = {(m.lead_hour, m.field_name): m.record.msg_num for m in selected}
    assert by_key == {
        (6, "qpf"): 3,
        (6, "snow_p50"): 4,
        (54, "qpf"): 9,
        (54, "snow_p50"): 10,
    }


def test_encode_decode_snow_qpf_and_phase_env() -> None:
    p50 = np.array([[[0.0, 1.0, 12.0, 48.0, 96.0, 150.0]]], dtype=np.float32)
    p90 = np.array([[[0.0, 2.0, 18.0, 60.0, 96.0, 200.0]]], dtype=np.float32)
    p10 = np.array([[[0.0, 0.25, 6.0, 30.0, 80.0, -5.0]]], dtype=np.float32)
    qpf = np.array([[[0.0, 0.1, 1.0, 4.0, 16.0, 25.0]]], dtype=np.float32)

    packed = encode_snow_qpf_rgba8(p50, p90, p10, qpf)
    assert packed.dtype == np.uint8
    assert packed.shape == (1, 1, 6, 4)

    dp50, dp90, dp10, dqpf = decode_snow_qpf_rgba8(packed)
    # Endpoints exact
    assert dp50[0, 0, 0] == 0.0
    assert np.isclose(dp50[0, 0, 4], 96.0)
    assert np.isclose(dp50[0, 0, 5], 96.0)
    assert dp10[0, 0, 5] == 0.0
    assert np.isclose(dqpf[0, 0, 4], 16.0)
    assert np.isclose(dqpf[0, 0, 5], 16.0)
    # Interior quantization well bounded for sqrt curve
    np.testing.assert_allclose(dp50[0, 0, 1:4], p50[0, 0, 1:4], atol=0.35)
    np.testing.assert_allclose(dqpf[0, 0, 1:4], qpf[0, 0, 1:4], atol=0.07)

    # Custom snow_max_in ceiling
    packed_hi = encode_snow_qpf_rgba8(p50, p90, p10, qpf, snow_max_in=160.0)
    dp50_hi, _, _, dqpf_hi = decode_snow_qpf_rgba8(packed_hi, snow_max_in=160.0)
    np.testing.assert_allclose(dp50_hi[0, 0, 5], 150.0, atol=1.3)
    assert np.isclose(dqpf_hi[0, 0, 4], 16.0)

    lvl = np.array([[[0.0, 3000.0, 7500.0, 15240.0, 20000.0, np.nan]]], dtype=np.float32)
    slr = np.array([[[0.0, 10.0, 15.0, 30.0, 45.0, 0.0]]], dtype=np.float32)
    ptype = np.array([[[0, 85, 170, 255, 255, 0]]], dtype=np.uint8)
    gust = np.array([[[0.0, 25.5, 60.0, 127.0, 200.0, 0.0]]], dtype=np.float32)

    packed_pe = encode_phase_env_rgba8(lvl, slr, ptype, gust)
    assert packed_pe.dtype == np.uint8
    assert packed_pe.shape == (1, 1, 6, 4)
    assert packed_pe[0, 0, 0, 0] == 0
    assert packed_pe[0, 0, 4, 0] == 254
    assert packed_pe[0, 0, 5, 0] == 255

    dlvl, dslr, dptype, dgust = decode_phase_env_rgba8(packed_pe)
    np.testing.assert_allclose(dlvl[0, 0, :4], lvl[0, 0, :4], atol=30.0)
    assert dlvl[0, 0, 4] == 15240.0
    assert np.isnan(dlvl[0, 0, 5])
    np.testing.assert_allclose(dslr[0, 0, :4], slr[0, 0, :4], atol=0.1)
    assert dslr[0, 0, 4] == 30.0
    np.testing.assert_array_equal(dptype[0, 0], np.array([0, 85, 170, 255, 255, 0]))
    np.testing.assert_allclose(dgust[0, 0, :4], gust[0, 0, :4], atol=0.25)
    assert dgust[0, 0, 4] == 127.0


def test_planar_td_sd_roundtrip_exact() -> None:
    rng = np.random.default_rng(123)
    arr = rng.integers(0, 256, size=(5, 17, 23, 4), dtype=np.uint8)
    packed = encode_planar_td_sd(arr)
    assert len(packed) == arr.size
    unpacked = decode_planar_td_sd(packed, 5, 17, 23)
    np.testing.assert_array_equal(unpacked, arr)


def test_fast_layer_codecs_roundtrip() -> None:
    rng = np.random.default_rng(42)
    snow_qpf = rng.integers(0, 256, size=(4, 11, 15, 4), dtype=np.uint8)
    np.testing.assert_array_equal(
        decode_snow_p50(encode_snow_p50(snow_qpf), 4, 11, 15),
        snow_qpf[..., 0],
    )
    np.testing.assert_array_equal(
        decode_snow_extra(encode_snow_extra(snow_qpf), 4, 11, 15),
        snow_qpf[..., 1:],
    )
    phase_env = rng.integers(0, 256, size=(4, 11, 15, 4), dtype=np.uint8)
    phase_env[..., 2] = rng.choice([0, 85, 170, 255], size=(4, 11, 15)).astype(np.uint8)
    pm = decode_phase_map(encode_phase_map(phase_env), 4, 11, 15)
    np.testing.assert_array_equal(pm[..., 0], phase_env[..., 0])
    np.testing.assert_array_equal(pm[..., 2], phase_env[..., 2])
    expected_slr = np.where(
        phase_env[..., 2] == 0,
        0,
        np.clip(np.rint(phase_env[..., 1].astype(np.float32) * (30.0 / 255.0)), 0, 30).astype(np.uint8),
    )
    np.testing.assert_array_equal(pm[..., 1], expected_slr)
    gust = decode_gust(encode_gust(phase_env), 4, 11, 15)
    expected_gust = np.clip(np.rint(phase_env[..., 3].astype(np.float32) * 0.5), 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(gust, expected_gust)
    assert FAST_LAYERS == ("snow_p50", "snow_extra", "phase_map", "gust")


def test_derive_slr_and_ptype() -> None:
    snow = np.array([0.0, 0.005, 1.0, 2.0], dtype=np.float32)
    qpf = np.array([0.0, 0.5, 0.5, 0.2], dtype=np.float32)
    temp_c = np.array([5.0, 6.0, 1.0, -3.0], dtype=np.float32)

    slr = derive_slr(snow, qpf)
    np.testing.assert_allclose(slr, np.array([0.0, 0.0, 2.0, 10.0], dtype=np.float32))

    ptype = derive_ptype(snow, qpf, temp_c=temp_c)
    np.testing.assert_array_equal(ptype, np.array([0, 85, 170, 255], dtype=np.uint8))


def test_write_conus_cycle_bundle(tmp_path: Path) -> None:
    spec = CONUS_GRIDS["conus"]
    frames, h, w = 2, spec.height, spec.width
    zeros = np.zeros((frames, h, w), dtype=np.float32)
    snow = np.full((frames, h, w), 6.0, dtype=np.float32)
    qpf = np.full((frames, h, w), 0.5, dtype=np.float32)
    lvl = np.full((frames, h, w), 6000.0, dtype=np.float32)
    slr = np.full((frames, h, w), 12.0, dtype=np.float32)
    ptype = np.full((frames, h, w), 255, dtype=np.uint8)
    gust = np.full((frames, h, w), 20.0, dtype=np.float32)

    init_dt = datetime(2026, 12, 24, 0, 0, tzinfo=UTC)
    gen_dt = datetime(2026, 12, 24, 1, 15, tzinfo=UTC)
    cycle_data = ConusCycleData(
        cycle_id="20261224T00Z",
        init_time_utc=init_dt,
        generated_at_utc=gen_dt,
        lead_hours=(6, 12),
        valid_times_utc=(
            datetime(2026, 12, 24, 6, 0, tzinfo=UTC),
            datetime(2026, 12, 24, 12, 0, tzinfo=UTC),
        ),
        grids={
            "conus": ConusGridData(
                spec=spec,
                snow_p50_in=snow,
                snow_main_in=snow,
                qpf_in=qpf,
                snow_level_ft=lvl,
                slr=slr,
                ptype=ptype,
                gust_mph=gust,
                temp_c=zeros,
                cum_snow_p50_in=np.cumsum(snow, axis=0),
                cum_snow_p90_in=np.cumsum(snow * 1.5, axis=0),
                cum_snow_p10_in=np.cumsum(snow * 0.5, axis=0),
                cum_qpf_in=np.cumsum(qpf, axis=0),
            )
        },
    )

    cycle_dir = write_conus_cycle_bundle(cycle_data, tmp_path)
    assert cycle_dir == tmp_path / "cycles" / "20261224T00Z"

    manifest = json.loads((cycle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["cycle_id"] == "20261224T00Z"
    assert manifest["init_time_utc"] == "2026-12-24T00:00:00Z"
    assert manifest["snow_max_in"] == 96.0
    assert manifest["packing"] == PACKING_V3
    assert manifest["lead_hours"] == [6, 12]
    assert manifest["grids"]["conus"] == {
        "width": 512,
        "height": 256,
        "frames": 2,
        "bounds": [[24.0, -128.0], [55.6, -66.5]],
        "layers": ["snow_qpf", "phase_env"],
    }

    expected_bytes = frames * h * w * 4
    sq_bytes = gzip.decompress((cycle_dir / "conus" / "snow_qpf.bin.gz").read_bytes())
    pe_bytes = gzip.decompress((cycle_dir / "conus" / "phase_env.bin.gz").read_bytes())
    assert len(sq_bytes) == expected_bytes
    assert len(pe_bytes) == expected_bytes

    # Verify channel A stores per-step qpf_in (0.5 in), not cum_qpf_in (1.0 in on frame 1).
    sq_rgba = decode_planar_td_sd(sq_bytes, frames, h, w)
    _, _, _, dqpf = decode_snow_qpf_rgba8(sq_rgba, snow_max_in=float(manifest["snow_max_in"]))
    np.testing.assert_allclose(dqpf[0], qpf[0], atol=0.05)
    np.testing.assert_allclose(dqpf[1], qpf[1], atol=0.05)

    assert not (tmp_path / "latest.json").exists()
    latest_path = write_latest_cycle(cycle_dir, tmp_path)
    assert latest_path == tmp_path / "latest.json"
    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    assert latest["cycle_id"] == "20261224T00Z"
    assert latest["manifest_path"] == "cycles/20261224T00Z/manifest.json"


@pytest.mark.parametrize("failure", ["unreachable", "empty_index"])
def test_incomplete_cycle_raises_instead_of_forecasting_zero_snow(monkeypatch, failure) -> None:
    import snowfall.conus.nbm_ingest as nbm_ingest

    def fake_text(url: str, timeout: float = 30.0) -> str:
        if failure == "unreachable":
            raise urllib.error.URLError("offline")
        return ""

    monkeypatch.setattr(nbm_ingest, "_fetch_text", fake_text)
    cycle = ("20261224T00Z", datetime(2026, 12, 24, tzinfo=UTC))
    with pytest.raises((RuntimeError, urllib.error.URLError)):
        nbm_ingest.fetch_nbm_conus_cycle(lead_hours=(6, 12), corridors=(), cycle=cycle)


def test_find_latest_nbm_cycle_skips_a_cycle_still_uploading(monkeypatch) -> None:
    import snowfall.conus.nbm_ingest as nbm_ingest

    now = datetime(2026, 12, 24, 7, 0, tzinfo=UTC)
    seen: list[str] = []

    def fake_head(url: str, timeout: float = 10.0) -> bool:
        seen.append(url)
        # 06Z has its last file already, but one in the middle is still missing.
        if "blend.t06z" in url:
            return "core.f036" not in url
        return "blend.t00z" in url

    monkeypatch.setattr(nbm_ingest, "_head_exists", fake_head)
    cycle_id, init_time = find_latest_nbm_cycle(now_utc=now, max_lookback_hours=12)
    assert cycle_id == "20261224T00Z"
    assert init_time == datetime(2026, 12, 24, 0, 0, tzinfo=UTC)
    assert any("blend.t00z.core.f264" in url for url in seen)
    assert any("blend.t06z.core.f036" in url for url in seen)
