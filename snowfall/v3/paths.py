"""Portable path resolution for snowfall v3 (zero machine-specific paths)."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SNOWFALL_DIR = REPO_ROOT / "snowfall"
DATA_ROOT = Path(os.environ.get("SNOWFALL_DATA_DIR", str(SNOWFALL_DIR / "data")))
V3_DATA_DIR = DATA_ROOT / "v3"
BACKTEST_DATA_DIR = DATA_ROOT / "backtest"
REPORTS_DIR = SNOWFALL_DIR / "reports"
EXPERIMENTS_MD = SNOWFALL_DIR / "EXPERIMENTS.md"


def ensure_dirs() -> None:
    V3_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
