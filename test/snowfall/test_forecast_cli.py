"""Forecast publication and private snapshot replay."""

import json
from pathlib import Path

import pandas as pd
import pytest

from snowfall import cli
from snowfall.serve.shadow import load_archived_payload_forecasts


def test_replay_forecast_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    slug = "alta-ski-area"
    store, live, replay = (tmp_path / name for name in ("store", "live", "replay"))

    def fetch(resort, *, init_time_utc):
        regional = pd.DataFrame([
            {"init_time_utc": init_time_utc, "valid_end_utc": init_time_utc + pd.Timedelta(hours=h),
             "lead_hours": h, "resort_slug": slug, "region": resort.region, "source": "regional",
             "member_id": 0, "window_complete": True, "snowfall_mm": 10.0, "qpf_mm": 3.0,
             "slr": 10.0, "tw2m_c": -3.0, "t2m_c": -2.0, "r2m": 0.8,
             "wind_gust_mps": 4.0, "snow_level_m": 1200.0, "freezing_level_m": 1500.0}
            for h in range(6, 25, 6)
        ])
        return regional, regional.assign(source="global"), {"regional": 1.0, "global": 1.0}

    monkeypatch.setattr(cli, "fetch_live_multimodel_point", fetch)
    assert cli.main(["--store", str(store), "run-forecast", "--no-calibration", "--resorts", slug,
                     "--out-dir", str(live)]) == 0
    snapshot, = (store / "payload_archive").iterdir()
    paths = load_archived_payload_forecasts(snapshot)
    assert paths.lead_hours.unique().tolist() == [24]
    assert paths.qpf_mm.tolist() == [12.0] * 31
    metadata = json.loads((live / "resorts" / f"{slug}.json").read_text())["metadata"]
    assert metadata["model_mix_weights"] == {"regional": 1.0}
    assert not metadata["ml_applied"] and not metadata["emos_applied"]
    monkeypatch.setattr(cli, "fetch_live_multimodel_point", lambda *a, **kw: pytest.fail("network"))
    monkeypatch.setattr(cli, "load_pilot_catalog", lambda *a: pytest.fail("live catalog"))
    assert cli.main(["replay-forecast", "--snapshot-dir", str(snapshot), "--out-dir", str(replay)]) == 0
    for file in live.rglob("*.json"):
        assert (replay / file.relative_to(live)).read_bytes() == file.read_bytes()
