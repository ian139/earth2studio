"""Parquet-backed ground-truth and baseline forecast store with optional DuckDB SQL queries."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
import pandas as pd

from snowfall.catalog import PilotCatalog

_INTERVAL_COLUMNS = (
    "obs_start_utc", "obs_end_utc", "precip_measured_mm", "new_snow_cm",
    "swe_proxy_mm", "depth_change_cm", "measurement_type",
)

OBSERVATION_COLUMNS: tuple[str, ...] = (
    *_INTERVAL_COLUMNS,
    "station_id",
    "network",
    "region",
    "obs_time_utc",
    "water_year",
    "swe_mm",
    "snow_depth_mm",
    "snowfall_mm",
    "precip_mm",
    "precip_accum_mm",
    "temp_obs_c",
    "temp_avg_c",
    "temp_min_c",
    "temp_max_c",
    "rh_pct",
    "qc_passed",
    "source",
)

BASELINE_COLUMNS: tuple[str, ...] = (
    "init_time_utc",
    "valid_start_utc",
    "valid_end_utc",
    "window_hours",
    "lead_hours",
    "resort_slug",
    "region",
    "source",
    "snowfall_mm",
    "qpf_mm",
    "slr",
    "member_id",
)

DERIVED_EVENT_COLUMNS: tuple[str, ...] = (
    *_INTERVAL_COLUMNS,
    "station_id",
    "region",
    "obs_time_utc",
    "water_year",
    "qpf_mm",
    "qsf_mm",
    "delta_swe_mm",
    "delta_depth_mm",
    "slr",
    "slr_qc_passed",
    "temp_obs_c",
    "rh_pct",
)

_OBS_DEDUP_KEYS = ["station_id", "obs_time_utc", "source"]
_BASELINE_DEDUP_KEYS = [
    "init_time_utc",
    "valid_start_utc",
    "valid_end_utc",
    "resort_slug",
    "source",
    "member_id",
]


def compute_water_year(times: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Return USGS/NRCS water year (Oct 1 - Sep 30) as int32."""
    dt = pd.to_datetime(times, utc=True)
    years = dt.dt.year.to_numpy(dtype=np.int32) if isinstance(dt, pd.Series) else dt.year.to_numpy(dtype=np.int32)
    months = dt.dt.month.to_numpy(dtype=np.int32) if isinstance(dt, pd.Series) else dt.month.to_numpy(dtype=np.int32)
    return (years + (months >= 10).astype(np.int32)).astype(np.int32)


def _empty_observations() -> pd.DataFrame:
    df = pd.DataFrame(columns=list(OBSERVATION_COLUMNS))
    df["obs_time_utc"] = pd.to_datetime(df["obs_time_utc"], utc=True)
    df["water_year"] = df["water_year"].astype("int32")
    df["qc_passed"] = df["qc_passed"].astype("bool")
    for col in (
        "swe_mm",
        "snow_depth_mm",
        "snowfall_mm",
        "precip_mm",
        "precip_accum_mm",
        "temp_obs_c",
        "temp_avg_c",
        "temp_min_c",
        "temp_max_c",
        "rh_pct",
    ):
        df[col] = df[col].astype("float64")
    return df


def _empty_baselines() -> pd.DataFrame:
    df = pd.DataFrame(columns=list(BASELINE_COLUMNS))
    for col in ("init_time_utc", "valid_start_utc", "valid_end_utc"):
        df[col] = pd.to_datetime(df[col], utc=True)
    for col in ("window_hours", "lead_hours", "member_id"):
        df[col] = df[col].astype("int32")
    for col in ("snowfall_mm", "qpf_mm", "slr"):
        df[col] = df[col].astype("float64")
    return df


def _normalize_observations(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return _empty_observations()
    out = df.copy()
    for col in OBSERVATION_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    for col in ("obs_time_utc", "obs_start_utc", "obs_end_utc"):
        out[col] = pd.to_datetime(out[col], utc=True)
    if out["water_year"].isna().any():
        out["water_year"] = compute_water_year(out["obs_time_utc"])
    else:
        out["water_year"] = out["water_year"].astype("int32")
    out["qc_passed"] = out["qc_passed"].fillna(True).astype("bool")
    for col in (
        "swe_mm",
        "snow_depth_mm",
        "snowfall_mm",
        "precip_mm",
        "precip_accum_mm",
        "temp_obs_c",
        "temp_avg_c",
        "temp_min_c",
        "temp_max_c",
        "rh_pct",
    ):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    for col in ("station_id", "network", "region", "source", "measurement_type"):
        out[col] = out[col].astype("string")
    return out[list(OBSERVATION_COLUMNS)]


def observation_intervals(df: pd.DataFrame, freq: str = "daily") -> pd.DataFrame:
    """Compute interval measurements after merging batches, never across gaps or sources.

    Date-only labels are nominal interval ends unless a station time is supplied.
    """
    out = _normalize_observations(df).sort_values(["station_id", "source", "obs_time_utc"])
    step = pd.Timedelta(hours=1 if freq == "hourly" else 24)
    out["obs_end_utc"] = out.obs_end_utc.fillna(out.obs_time_utc)
    out["obs_start_utc"] = out.obs_start_utc.fillna(out.obs_end_utc - step)
    groups = out.groupby(["station_id", "source"], dropna=False)
    adjacent = groups.obs_end_utc.shift().eq(out.obs_start_utc) & out.qc_passed & groups.qc_passed.shift().eq(True)
    prec = groups.precip_accum_mm.diff().where(adjacent)
    swe = groups.swe_mm.diff().where(adjacent)
    out["precip_measured_mm"] = out.precip_mm.fillna(prec.where(prec >= 0))
    # A reset is unknown, not a dry observation or permission to substitute SWE.
    out["swe_proxy_mm"] = swe.where((swe >= 0) & ~prec.lt(0))
    out["depth_change_cm"] = groups.snow_depth_mm.diff().where(adjacent) / 10
    out["new_snow_cm"] = out.snowfall_mm / 10
    out["measurement_type"] = np.select(
        [out.new_snow_cm.notna(), out.depth_change_cm.notna()],
        ["new_snow", "net_depth_change"], default="unknown",
    )
    return out.reset_index(drop=True)


def _normalize_baselines(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return _empty_baselines()
    out = df.copy()
    for col in BASELINE_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    for col in ("init_time_utc", "valid_start_utc", "valid_end_utc"):
        out[col] = pd.to_datetime(out[col], utc=True)
    out["window_hours"] = pd.to_numeric(out["window_hours"], errors="coerce").astype("int32")
    out["lead_hours"] = pd.to_numeric(out["lead_hours"], errors="coerce").astype("int32")
    out["member_id"] = pd.to_numeric(out["member_id"], errors="coerce").fillna(-1).astype("int32")
    for col in ("snowfall_mm", "qpf_mm", "slr"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    for col in ("resort_slug", "region", "source"):
        out[col] = out[col].astype("string")
    return out[list(BASELINE_COLUMNS)]


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_parquet(tmp_path, index=False, engine="pyarrow")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class GroundTruthStore:
    """Local Parquet store for pilot observations, station/resort metadata, and baselines."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def stations_path(self) -> Path:
        return self.root / "stations.parquet"

    @property
    def resorts_path(self) -> Path:
        return self.root / "resorts.parquet"

    @property
    def daily_obs_path(self) -> Path:
        return self.root / "observations_daily.parquet"

    @property
    def hourly_obs_path(self) -> Path:
        return self.root / "observations_hourly.parquet"

    @property
    def baselines_path(self) -> Path:
        return self.root / "baselines.parquet"

    @property
    def hindcasts_path(self) -> Path:
        return self.root / "hindcasts.parquet"

    def write_hindcasts(self, df: pd.DataFrame) -> int:
        """Upsert station intervals without collapsing different cycles or members."""
        from snowfall.ingest.hindcasts import HINDCAST_KEY_COLUMNS, normalize_hindcasts

        incoming = normalize_hindcasts(df)
        if incoming.empty:
            return 0
        if self.hindcasts_path.exists():
            incoming = pd.concat([self.read_hindcasts(), incoming], ignore_index=True)
        combined = incoming.drop_duplicates(list(HINDCAST_KEY_COLUMNS), keep="last")
        _atomic_write_parquet(combined, self.hindcasts_path)
        return len(combined)

    def read_hindcasts(self, *, replay_cutoff_utc: str | pd.Timestamp | None = None) -> pd.DataFrame:
        from snowfall.ingest.hindcasts import (
            filter_available_forecasts,
            normalize_hindcasts,
        )

        df = pd.read_parquet(self.hindcasts_path) if self.hindcasts_path.exists() else pd.DataFrame()
        if replay_cutoff_utc is not None:
            return filter_available_forecasts(df, replay_cutoff_utc)
        return normalize_hindcasts(df)

    def _obs_path(self, freq: Literal["daily", "hourly"]) -> Path:
        if freq == "daily":
            return self.daily_obs_path
        if freq == "hourly":
            return self.hourly_obs_path
        raise ValueError(f"Unsupported freq {freq!r}; expected 'daily' or 'hourly'")

    def write_catalog(self, catalog: PilotCatalog) -> None:
        _atomic_write_parquet(catalog.stations_frame(), self.stations_path)
        _atomic_write_parquet(catalog.resorts_frame(), self.resorts_path)

    def upsert_observations(
        self, df: pd.DataFrame, freq: Literal["daily", "hourly"] = "daily"
    ) -> int:
        incoming = _normalize_observations(df)
        if incoming.empty:
            return 0
        path = self._obs_path(freq)
        if path.exists():
            existing = _normalize_observations(pd.read_parquet(path, engine="pyarrow"))
            combined = pd.concat([existing, incoming], ignore_index=True)
        else:
            combined = incoming
        combined = (
            combined.drop_duplicates(subset=_OBS_DEDUP_KEYS, keep="last")
            .sort_values(["region", "station_id", "obs_time_utc"], kind="mergesort")
            .reset_index(drop=True)
        )
        _atomic_write_parquet(observation_intervals(combined, freq), path)
        return len(combined)

    def read_observations(
        self,
        freq: Literal["daily", "hourly"] = "daily",
        *,
        region: str | None = None,
        station_ids: Iterable[str] | None = None,
        water_years: Iterable[int] | None = None,
        qc_only: bool = True,
    ) -> pd.DataFrame:
        path = self._obs_path(freq)
        if not path.exists():
            return _empty_observations()
        df = observation_intervals(pd.read_parquet(path, engine="pyarrow"), freq)
        if qc_only:
            df = df[df["qc_passed"]]
        if region is not None:
            df = df[df["region"] == region]
        if station_ids is not None:
            df = df[df["station_id"].isin(list(station_ids))]
        if water_years is not None:
            df = df[df["water_year"].isin([int(y) for y in water_years])]
        return df.reset_index(drop=True)

    def upsert_baselines(self, df: pd.DataFrame) -> int:
        incoming = _normalize_baselines(df)
        if incoming.empty:
            return 0
        if self.baselines_path.exists():
            existing = _normalize_baselines(
                pd.read_parquet(self.baselines_path, engine="pyarrow")
            )
            combined = pd.concat([existing, incoming], ignore_index=True)
        else:
            combined = incoming
        combined = (
            combined.drop_duplicates(subset=_BASELINE_DEDUP_KEYS, keep="last")
            .sort_values(
                ["init_time_utc", "resort_slug", "source", "lead_hours", "member_id"],
                kind="mergesort",
            )
            .reset_index(drop=True)
        )
        _atomic_write_parquet(combined, self.baselines_path)
        return len(combined)

    def read_baselines(
        self,
        *,
        region: str | None = None,
        sources: Iterable[str] | None = None,
        resort_slugs: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        if not self.baselines_path.exists():
            return _empty_baselines()
        df = _normalize_baselines(pd.read_parquet(self.baselines_path, engine="pyarrow"))
        if region is not None:
            df = df[df["region"] == region]
        if sources is not None:
            df = df[df["source"].isin(list(sources))]
        if resort_slugs is not None:
            df = df[df["resort_slug"].isin(list(resort_slugs))]
        return df.reset_index(drop=True)

    def query_sql(self, sql: str) -> pd.DataFrame:
        """Execute a DuckDB SQL query with store Parquet files registered as views."""
        try:
            import duckdb  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "duckdb is not installed. Install it (`uv pip install duckdb`) or use "
                "GroundTruthStore.read_observations()/read_baselines()."
            ) from exc

        con = duckdb.connect(":memory:")
        try:
            for name, path in (
                ("stations", self.stations_path),
                ("resorts", self.resorts_path),
                ("observations_daily", self.daily_obs_path),
                ("observations_hourly", self.hourly_obs_path),
                ("baselines", self.baselines_path),
                ("hindcasts", self.hindcasts_path),
            ):
                if path.exists():
                    safe_path = path.as_posix().replace("'", "''")
                    con.execute(
                        f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{safe_path}')"  # noqa: S608
                    )
            return con.execute(sql).df()
        finally:
            con.close()


SnowfallStore = GroundTruthStore


def derive_daily_snow_events(
    obs_df: pd.DataFrame,
    *,
    min_qpf_mm: float = 2.54,
    min_slr: float = 1.0,
    max_slr: float = 50.0,
) -> pd.DataFrame:
    """Derive 24h QPF, QSF, and QC-flagged SLR from daily station observations.

    Only consecutive calendar days (gap == 1 day) are differenced for `delta_swe_mm`
    and `delta_depth_mm`, preventing missing-day gaps from inflating daily totals.
    """
    if obs_df.empty:
        return pd.DataFrame(columns=list(DERIVED_EVENT_COLUMNS))

    df = observation_intervals(obs_df)
    groups = df.groupby(["station_id", "source"], dropna=False)
    consecutive = groups.obs_end_utc.shift().eq(df.obs_start_utc) & groups.qc_passed.shift().eq(True)
    df["delta_swe_mm"] = groups.swe_mm.diff().where(consecutive)
    df["delta_depth_mm"] = df.depth_change_cm * 10
    df["qpf_mm"] = df.precip_measured_mm.fillna(df.swe_proxy_mm)
    df["qsf_mm"] = df.snowfall_mm.fillna(df.delta_depth_mm.clip(lower=0))
    valid = (df.qpf_mm >= min_qpf_mm) & (df.qsf_mm > 0)
    df["slr"] = df.qsf_mm / df.qpf_mm.where(valid)
    df["slr_qc_passed"] = df.slr.between(min_slr, max_slr)
    return df.loc[df.qc_passed, list(DERIVED_EVENT_COLUMNS)].reset_index(drop=True)
