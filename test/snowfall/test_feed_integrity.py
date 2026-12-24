"""Joint member trajectories and feed coverage at six-hour boundaries."""

import httpx
import numpy as np
import pandas as pd
import pytest

from snowfall.catalog import load_pilot_catalog
from snowfall.ensemble.stitch import (
    align_accumulation_to_6h,
    fetch_live_multimodel_point,
    parse_open_meteo_hourly,
    stitch_ensembles,
)

INIT = pd.Timestamp("2026-12-23T00:00Z")
ALTA = load_pilot_catalog().resorts_by_slug["alta-ski-area"]


def _global() -> pd.DataFrame:
    return pd.DataFrame({
        "resort_slug": ALTA.slug, "source": "gefs", "init_time_utc": INIT,
        "member_id": [0, 1, 1, 0], "lead_hours": [6, 6, 12, 12],
        "snowfall_mm": [40, 0, 40, 0], "qpf_mm": [4, 0, 4, 0],
        "t2m_c": [-8, 2, -8, 2], "tw2m_c": [-10, 1, -10, 1],
        "wind_gust_mps": [5, 15, 5, 15],
    })


def test_resampling_keeps_member_physics_and_storm_totals() -> None:
    out = stitch_ensembles(pd.DataFrame(), _global(), n_target_members=7)
    columns = ["snowfall_mm", "qpf_mm", "t2m_c", "tw2m_c", "wind_gust_mps"]
    assert set(out[columns].itertuples(index=False, name=None)) == {
        (40, 4, -8, -10, 5), (0, 0, 2, 1, 15),
    }
    assert out.groupby("member_id").snowfall_mm.sum().tolist() == [40] * 7


@pytest.mark.parametrize("hours", [[1, 2, 4, 5, 6], [1, 2, 2, 4, 5, 6], [1, 2, 3, 4, 5, 6]])
def test_incomplete_regional_falls_back_to_global(hours: list[int]) -> None:
    reg = pd.DataFrame({
        "resort_slug": ALTA.slug, "source": "hrrr", "init_time_utc": INIT,
        "member_id": 0, "lead_hours": hours, "snowfall_mm": 0.0, "qpf_mm": 0.0,
    })
    reg.loc[reg.lead_hours == 3, "qpf_mm"] = np.nan
    aligned = align_accumulation_to_6h(reg, native_step_hours=1)
    assert not aligned.window_complete.any()
    assert aligned.snowfall_mm.isna().all()
    out = stitch_ensembles(aligned, _global(), n_target_members=2)
    assert out.global_fallback.all()
    assert out.source_weights.iloc[0] == {"gefs": 1.0}
    assert out.snowfall_mm.tolist() == [40, 0, 0, 40]


def test_missing_measurements_are_not_control_or_default_values() -> None:
    hourly = {
        "time": pd.date_range(INIT, periods=7, freq="h")[1:].astype(str).tolist(),
        "precipitation": [1] * 6, "snowfall": [1] * 6,
        "precipitation_member01": [None] * 6,
    }
    raw = parse_open_meteo_hourly({"hourly": hourly}, ALTA, source="gefs", init_time_utc=INIT)
    assert raw.loc[raw.member_id == 1, ["qpf_mm", "snowfall_mm"]].isna().all().all()
    aligned = align_accumulation_to_6h(raw, native_step_hours=1)
    out = stitch_ensembles(pd.DataFrame(), aligned, n_target_members=2)
    assert out.snowfall_mm.tolist() == [60]
    assert out[["snow_level_m", "freezing_level_m"]].isna().all().all()


def test_cycles_are_isolated_even_at_shared_valid_time() -> None:
    first = _global()
    second = first.assign(init_time_utc=INIT + pd.Timedelta(hours=6), snowfall_mm=80)
    out = stitch_ensembles(pd.DataFrame(), pd.concat([first, second]), n_target_members=2)
    shared = out[out.valid_end_utc == INIT + pd.Timedelta(hours=12)]
    assert shared.groupby("init_time_utc").snowfall_mm.mean().tolist() == [20, 80]


def test_deterministic_guidance_transfers_real_anomalies() -> None:
    reg = _global().iloc[[0]].assign(source="hrrr", snowfall_mm=30, qpf_mm=3)
    out = stitch_ensembles(reg, _global(), n_target_members=2, fetch_time_utc=INIT + pd.Timedelta(minutes=100))
    assert out.snowfall_mm.tolist() == [60, 0, 0, 40]
    assert out.qpf_mm.tolist() == [6, 0, 0, 4]
    assert out.global_anomalies.tolist() == [True, True, False, False]
    assert out.feed_age_hours.iloc[0] == pytest.approx(100 / 60)


def test_live_global_requests_levels_without_wetting_dry_members() -> None:
    init = pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta(hours=8)

    def respond(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        assert "freezing_level_height" in params["hourly"]
        wet = int(params["models"] == "ncep_nbm_conus")
        return httpx.Response(200, json={"hourly": {
            "time": pd.date_range(init, periods=7, freq="h")[1:].astype(str).tolist(),
            "precipitation": [wet] * 6, "snowfall": [wet] * 6,
            "freezing_level_height": [830] * 6,
        }})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        reg, glb, ages = fetch_live_multimodel_point(ALTA, init_time_utc=init, client=client)
    assert set(glb.source) == {"gfs_seamless", "ecmwf_ifs025"}
    assert glb.snowfall_mm.eq(0).all()
    assert glb.freezing_level_m.eq(830).all()
    assert 8 <= ages["gfs_seamless"] < 9.1
    assert stitch_ensembles(reg, glb).feed_age_hours.iloc[0] == pytest.approx(ages["ncep_hrrr_conus"])
