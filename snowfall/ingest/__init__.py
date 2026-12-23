"""Ground-truth and baseline forecast ingestion clients."""

from snowfall.ingest.awdb import fetch_awdb_observations, parse_awdb_response
from snowfall.ingest.baselines import (
    archive_ski_tracker_forecast,
    parse_ski_tracker_forecast,
)
from snowfall.ingest.ghcn import fetch_ghcn_daily, parse_ghcn_csv_lines

__all__ = [
    "archive_ski_tracker_forecast",
    "fetch_awdb_observations",
    "fetch_ghcn_daily",
    "parse_awdb_response",
    "parse_ghcn_csv_lines",
    "parse_ski_tracker_forecast",
]
