"""Tests for the scheduled forecast publish job."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from snowfall import publish as job

CYCLE = ("20261224T06Z", datetime(2026, 12, 24, 6, tzinfo=UTC))


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []

    def build(cycle: str, resorts: list, data_dir: Path) -> Path:
        seen.append(f"build {cycle}")
        return data_dir

    def deploy(data_dir: Path, out_dir: Path, *, dry_run: bool) -> dict[str, float]:
        seen.append("deploy")
        return {"n_files": 1, "total_bytes": 1, "resorts": 391}

    monkeypatch.setattr(job, "find_latest_nbm_cycle", lambda: CYCLE)
    monkeypatch.setattr(job, "load_cycle", lambda cycle_id, *_: (cycle_id, []))
    monkeypatch.setattr(job, "build_cycle", build)
    monkeypatch.setattr(job, "score", lambda argv: seen.append("score"))
    monkeypatch.setattr(job, "deploy_cloudflare_site", deploy)
    monkeypatch.setattr(job.time, "sleep", lambda _s: None)
    return seen


@pytest.mark.parametrize("live", [CYCLE[0], "20261224T12Z"])
def test_skips_when_the_same_or_a_newer_cycle_is_live(
    tmp_path: Path, calls: list[str], monkeypatch: pytest.MonkeyPatch, live: str
) -> None:
    monkeypatch.setattr(job, "live_cycle_id", lambda: live)
    assert job.publish(tmp_path, tmp_path, force=False, dry_run=False) is False
    assert calls == []


def test_publishes_even_when_scoring_fails(tmp_path: Path, calls: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    live = iter(["20261224T00Z", "20261224T00Z", CYCLE[0]])
    monkeypatch.setattr(job, "live_cycle_id", lambda: next(live))

    def broken(argv: list[str]) -> int:
        raise ValueError("no history")

    monkeypatch.setattr(job, "score", broken)
    assert job.publish(tmp_path, tmp_path, force=False, dry_run=False) is True
    assert calls == [f"build {CYCLE[0]}", "deploy"]


def test_fails_when_the_deploy_never_goes_live(tmp_path: Path, calls: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(job, "live_cycle_id", lambda: "20261224T00Z")
    with pytest.raises(RuntimeError, match="live site reports 20261224T00Z"):
        job.publish(tmp_path, tmp_path, force=False, dry_run=False)
