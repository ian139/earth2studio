"""Archiver for ski-tracker NWS/NBM/HRDPS forecast baselines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from snowfall.catalog import PilotCatalog
from snowfall.store import BASELINE_COLUMNS, GroundTruthStore

INCHES_TO_MM = 25.4

_WINDOW_FIELDS: tuple[tuple[str, int], ...] = (
    ("snow24hIn", 24),
    ("snow72hIn", 72),
    ("snow7dIn", 168),
)


def parse_ski_tracker_forecast(
    payload: Mapping[str, Any], catalog: PilotCatalog, *,
    forecast_cutoff_utc: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Parse a `ski-tracker/public/data/forecast.json` payload into canonical baseline rows."""
    generated_at = payload.get("generatedAt")
    if not generated_at:
        raise ValueError("ski-tracker forecast payload missing 'generatedAt'")
    init_ts = pd.to_datetime(generated_at, utc=True)
    if forecast_cutoff_utc is not None and not init_ts <= pd.to_datetime(forecast_cutoff_utc, utc=True):
        return pd.DataFrame(columns=list(BASELINE_COLUMNS))
    resorts_payload = payload.get("resorts") or {}
    pilot_by_slug = catalog.resorts_by_slug

    rows: list[dict[str, Any]] = []
    for slug, resort in pilot_by_slug.items():
        fc = resorts_payload.get(slug)
        if not isinstance(fc, Mapping):
            continue
        source = str(fc.get("source") or "unknown")
        for field, window_hours in _WINDOW_FIELDS:
            raw_in = fc.get(field)
            if raw_in is None:
                continue
            try:
                snow_in = float(raw_in)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(snow_in) or snow_in < 0:
                continue
            valid_end = init_ts + pd.Timedelta(hours=window_hours)
            rows.append(
                {
                    "init_time_utc": init_ts,
                    "valid_start_utc": init_ts,
                    "valid_end_utc": valid_end,
                    "window_hours": window_hours,
                    "lead_hours": window_hours,
                    "resort_slug": slug,
                    "region": resort.region,
                    "source": source,
                    "snowfall_mm": snow_in * INCHES_TO_MM,
                    "qpf_mm": np.nan,
                    "slr": np.nan,
                    "member_id": -1,
                }
            )

    if not rows:
        return pd.DataFrame(columns=list(BASELINE_COLUMNS))
    return pd.DataFrame(rows)[list(BASELINE_COLUMNS)]


def archive_ski_tracker_forecast(
    forecast_json_path: Path | str,
    store: GroundTruthStore,
    catalog: PilotCatalog,
    *,
    forecast_cutoff_utc: str | pd.Timestamp | None = None,
) -> int:
    """Read `forecast.json` read-only and upsert pilot-resort baseline rows into the store."""
    path = Path(forecast_json_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    df = parse_ski_tracker_forecast(payload, catalog, forecast_cutoff_utc=forecast_cutoff_utc)
    if df.empty:
        return 0
    return store.upsert_baselines(df)
