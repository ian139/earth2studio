"""Guards that keep bad forecasts out of the never-rewritten trial archive."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from snowfall.backtest import backfill, live_forward


def _rows(leads: tuple[int, ...]) -> list[dict[str, object]]:
    return [
        {"station_id": s, "lead_hours": lead, "snow_in": 0.0, "qpf_in": 0.0, "t2m_c": -3.0}
        for s in ("A", "B")
        for lead in leads
    ]


@pytest.mark.parametrize("source", ["nbm", "hrrr", "gfs", "ifs"])
def test_incomplete_source_is_refused(source: str) -> None:
    rows = _rows(live_forward._REQUIRED_LEADS[source])
    live_forward._check_complete(source, rows, {"A", "B"})
    with pytest.raises(RuntimeError, match="incomplete"):
        live_forward._check_complete(source, rows[:-1], {"A", "B"})
    rows[0]["qpf_in"] = np.nan
    with pytest.raises(RuntimeError, match="incomplete"):
        live_forward._check_complete(source, rows, {"A", "B"})


def test_late_or_early_issue_is_refused() -> None:
    live_forward._check_issue_time("20261224", pd.Timestamp("2026-12-24T21:00Z"))
    for now in ("2026-12-25T00:01Z", "2026-12-24T11:00Z"):
        with pytest.raises(RuntimeError, match="must be issued"):
            live_forward._check_issue_time("20261224", pd.Timestamp(now))


def test_altered_model_is_refused(tmp_path) -> None:
    (tmp_path / "m.joblib").write_bytes(b"not the frozen model")
    (tmp_path / "m.json").write_text(json.dumps({"joblib_sha256": "0" * 64}))
    with pytest.raises(RuntimeError, match="does not match"):
        live_forward._load_verified_model(tmp_path / "m.joblib", tmp_path / "m.json")


@pytest.mark.parametrize("has_cf", [True, False])
def test_ifs_day_11_reads_control_run_from_either_stream(monkeypatch, has_cf: bool) -> None:
    def index(url: str) -> list[dict[str, object]]:
        kinds = (["pf", "cf"] if has_cf else ["pf"]) if "enfo" in url else ["fc"]
        return [
            {"type": k, "levtype": "sfc", "param": p, "_offset": 0, "_length": 1}
            for k in kinds
            for p in ("tp", "2t")
        ]

    urls: list[str] = []

    def decode(url, ranges, sampler):
        urls.append(url)
        assert len(ranges) == 2  # one run only, never perturbed members
        return {"tp": np.array([0.01]), "2t": np.array([268.0])}

    monkeypatch.setattr(backfill, "_parse_ifs_index", index)
    monkeypatch.setattr(backfill, "_decode_ranges", decode)
    stations = pd.DataFrame({"station_id": ["A"], "region": ["wasatch"]})
    rows = backfill._fetch_ifs_cycle("20261224", stations, None)
    assert [r["lead_hours"] for r in rows] == list(live_forward._REQUIRED_LEADS["ifs"])
    day_11 = [u for u in urls if "-264h-" in u]
    assert len(day_11) == 1 and ("enfo" in day_11[0]) is has_cf
