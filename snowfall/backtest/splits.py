"""Frozen dev / sealed test splits for the pilot snowfall scoreboard."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from snowfall.backtest.truth import BACKTEST_DATA_DIR

SPLITS_JSON = BACKTEST_DATA_DIR / "splits.json"

HELD_OUT_STATIONS: tuple[str, ...] = (
    # Wasatch (high + mid elevation held out)
    "USC00427846",  # Silver Lake Brighton, 8740 ft
    "USC00426644",  # Park City, 6900 ft
    # Green Mountains (upper + mid + lower elevation held out)
    "US1VTWS0041",  # Warren 2.8 E, 1821 ft
    "US1VTWR0006",  # Ludlow 3.4 S, 1727 ft
    "USC00437612",  # S Lincoln, 1341 ft
)

DEV_WATER_YEARS: tuple[int, ...] = (2024, 2025)
TEST_WATER_YEARS: tuple[int, ...] = (2026,)
WINTER_MONTHS: tuple[int, ...] = (11, 12, 1, 2, 3, 4)


def write_frozen_splits(*, force: bool = False) -> dict[str, object]:
    """Write frozen splits.json describing dev vs sealed test sets."""
    BACKTEST_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if SPLITS_JSON.exists() and not force:
        return json.loads(SPLITS_JSON.read_text(encoding="utf-8"))

    payload: dict[str, object] = {
        "schema": "pilot_splits_v1",
        "winter_months": list(WINTER_MONTHS),
        "dev_water_years": list(DEV_WATER_YEARS),
        "test_water_years": list(TEST_WATER_YEARS),
        "held_out_stations": list(HELD_OUT_STATIONS),
        "rules": {
            "winter_filter": "valid_end_utc month in {11, 12, 1, 2, 3, 4}",
            "dev": "winter AND water_year in {2024, 2025} AND station_id not in held_out_stations",
            "test": "winter AND (water_year == 2026 OR station_id in held_out_stations)",
        },
        "note": (
            "Sealed test combines a full future winter (WY2026: Nov 2025-Apr 2026) "
            "plus 5 held-out stations across all winters (2 Wasatch, 3 Green Mountains). "
            "Never tune on test."
        ),
    }
    SPLITS_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def load_splits() -> dict[str, object]:
    if not SPLITS_JSON.exists():
        return write_frozen_splits()
    return json.loads(SPLITS_JSON.read_text(encoding="utf-8"))


def assign_split(df: pd.DataFrame) -> pd.Series:
    """Assign each row to 'dev', 'test', or 'excluded' (non-winter / out-of-range)."""
    spec = load_splits()
    held_out = set(spec["held_out_stations"])  # type: ignore[arg-type]
    dev_wys = set(spec["dev_water_years"])  # type: ignore[arg-type]
    test_wys = set(spec["test_water_years"])  # type: ignore[arg-type]
    winter_months = set(spec["winter_months"])  # type: ignore[arg-type]

    dt = pd.to_datetime(df["valid_end_utc"], utc=True)
    months = dt.dt.month
    if "water_year" in df.columns:
        wys = df["water_year"].astype(int)
    else:
        wys = dt.dt.year + (dt.dt.month >= 10).astype(int)

    in_winter = months.isin(winter_months)
    is_held_out = df["station_id"].astype(str).isin(held_out)
    is_test = in_winter & (wys.isin(test_wys) | is_held_out)
    is_dev = in_winter & wys.isin(dev_wys) & (~is_held_out)

    out = np.where(is_test, "test", np.where(is_dev, "dev", "excluded"))
    return pd.Series(out, index=df.index, name="split")
