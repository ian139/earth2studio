"""In-memory AWS NBM 2.5km .idx byte-range ingest and corridor reprojection."""

from __future__ import annotations

import concurrent.futures
import re
import urllib.error
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import urllib3

from snowfall.conus.lut import ReprojectionLUT, build_lut_from_grib_message
from snowfall.conus.regions import CONUS_GRIDS, CORRIDOR_IDS, GridSpec

NBM_S3_BASE = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"
DEFAULT_LEAD_HOURS: tuple[int, ...] = (
    6,
    12,
    18,
    24,
    30,
    36,
    42,
    48,
    54,
    60,
    66,
    72,
    84,
    96,
    108,
    120,
    132,
    144,
    156,
    168,
    192,
    216,
    240,
    264,
)

METERS_TO_INCHES = 39.3700787
MM_TO_INCHES = 1.0 / 25.4
METERS_TO_FEET = 3.28084
MPS_TO_MPH = 2.23694

PTYPE_NONE = 0
PTYPE_RAIN = 85
PTYPE_MIX = 170
PTYPE_SNOW = 255

_FCST_WINDOW_RE = re.compile(r"^(?:(\d+)-)?(\d+)\s+hour\b")
_DT_HOUR_RE = re.compile(r"\bdt=(\d+)\s+hour\b", re.IGNORECASE)
_SYNOPTIC_HOURS = (18, 12, 6, 0)
_USER_AGENT = "earth2studio-conus-snowfall/1.0"


@dataclass(frozen=True)
class IdxRecord:
    """Single message entry parsed from a GRIB2 ``.idx`` sidecar file."""

    msg_num: int
    start_byte: int
    end_byte: int | None
    date_str: str
    var: str
    level: str
    fcst: str
    extra: str = ""


@dataclass(frozen=True)
class SelectedMessage:
    """Matched NBM message with target logical field name and unit conversion."""

    record: IdxRecord
    field_name: str
    lead_hour: int
    unit_scale: float = 1.0
    unit_offset: float = 0.0
    is_deterministic: bool = True


@dataclass
class ConusGridData:
    """Per-grid projected NBM arrays of shape ``(T, H, W)``."""

    spec: GridSpec
    snow_p50_in: np.ndarray
    snow_p90_in: np.ndarray
    snow_p10_in: np.ndarray
    qpf_in: np.ndarray
    snow_level_ft: np.ndarray
    slr: np.ndarray
    ptype: np.ndarray
    gust_mph: np.ndarray
    temp_c: np.ndarray
    cum_snow_p50_in: np.ndarray
    cum_snow_p90_in: np.ndarray
    cum_snow_p10_in: np.ndarray
    cum_qpf_in: np.ndarray


@dataclass
class ConusCycleData:
    """Full projected CONUS + corridor cycle bundle ready for packing."""

    cycle_id: str
    init_time_utc: datetime
    generated_at_utc: datetime
    lead_hours: tuple[int, ...]
    valid_times_utc: tuple[datetime, ...]
    grids: dict[str, ConusGridData]


def format_cycle_id(init_time_utc: datetime) -> str:
    """Format a UTC datetime as an immutable cycle ID (e.g. ``20261224T00Z``)."""
    dt = init_time_utc.astimezone(UTC)
    return dt.strftime("%Y%m%dT%HZ")


def parse_cycle_id(cycle_id: str) -> datetime:
    """Parse an NBM cycle ID (e.g. ``20261224T00Z``) into a UTC datetime."""
    return datetime.strptime(cycle_id.strip(), "%Y%m%dT%HZ").replace(tzinfo=UTC)


def nbm_grib_url(init_time_utc: datetime, lead_hour: int) -> str:
    """Build the AWS PDS URL for an NBM CONUS core GRIB2 file."""
    dt = init_time_utc.astimezone(UTC)
    ymd = dt.strftime("%Y%m%d")
    hh = dt.strftime("%H")
    return f"{NBM_S3_BASE}/blend.{ymd}/{hh}/core/blend.t{hh}z.core.f{lead_hour:03d}.co.grib2"


def parse_idx(idx_text: str) -> list[IdxRecord]:
    """Parse GRIB2 ``.idx`` text into ``IdxRecord`` entries with byte ranges."""
    raw_entries: list[tuple[int, int, str, str, str, str, str]] = []
    for line in idx_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(":")
        if len(parts) < 6:
            continue
        msg_num = int(parts[0])
        start_byte = int(parts[1])
        date_field = parts[2]
        date_str = date_field[2:] if date_field.startswith("d=") else date_field
        var = parts[3]
        level = parts[4]
        fcst = parts[5]
        extra = ":".join(parts[6:]) if len(parts) > 6 else ""
        raw_entries.append((msg_num, start_byte, date_str, var, level, fcst, extra))

    records: list[IdxRecord] = []
    n = len(raw_entries)
    for i, (msg_num, start_byte, date_str, var, level, fcst, extra) in enumerate(
        raw_entries
    ):
        end_byte = raw_entries[i + 1][1] - 1 if i + 1 < n else None
        records.append(
            IdxRecord(
                msg_num=msg_num,
                start_byte=start_byte,
                end_byte=end_byte,
                date_str=date_str,
                var=var,
                level=level,
                fcst=fcst,
                extra=extra,
            )
        )
    return records


def _parse_fcst_window(fcst: str) -> tuple[int | None, int] | None:
    match = _FCST_WINDOW_RE.search(fcst.strip())
    if match is None:
        return None
    start = int(match.group(1)) if match.group(1) is not None else None
    return start, int(match.group(2))


def _parse_lead_hour(fcst: str) -> int | None:
    window = _parse_fcst_window(fcst)
    if window is None:
        return None
    return window[1]


def select_nbm_messages(
    records: Sequence[IdxRecord],
    lead_hours: Sequence[int] | None = None,
) -> list[SelectedMessage]:
    """Select required NBM snowfall/precip/env messages from parsed ``.idx`` records.

    Unit conversions applied upon decode:
    - ``ASNOW``: meters -> inches (``* 39.3700787``)
    - ``APCP``: kg/m^2 (mm) -> inches (``/ 25.4``)
    - ``SNOWLVL``: meters -> feet (``* 3.28084``)
    - ``TMP``: Kelvin -> Celsius (``- 273.15``)
    - ``GUST``: m/s -> mph (``* 2.23694``)
    """
    allowed = {int(h) for h in lead_hours} if lead_hours is not None else None
    chosen: dict[tuple[int, str], SelectedMessage] = {}

    def _put(candidate: SelectedMessage) -> None:
        key = (candidate.lead_hour, candidate.field_name)
        existing = chosen.get(key)
        if existing is None:
            chosen[key] = candidate
            return
        if candidate.field_name == "snow_p50":
            # Prefer percentile 50% level over deterministic for ASNOW median.
            if not candidate.is_deterministic and existing.is_deterministic:
                chosen[key] = candidate
            return
        # Prefer deterministic over percentile/fallback for all other fields.
        if candidate.is_deterministic and not existing.is_deterministic:
            chosen[key] = candidate

    for rec in records:
        window = _parse_fcst_window(rec.fcst)
        if window is None:
            continue
        start, lead = window
        if allowed is not None and lead not in allowed:
            continue

        var = rec.var.upper()
        level_l = rec.level.lower()
        extra_l = rec.extra.lower()

        if var == "ASNOW":
            if start is None or lead - start != 6:
                continue
            dt_match = _DT_HOUR_RE.search(rec.extra)
            if dt_match is not None and int(dt_match.group(1)) != 6:
                continue
            if "std dev" in extra_l or "prob " in extra_l:
                continue
            if "10% level" in extra_l:
                _put(
                    SelectedMessage(
                        record=rec,
                        field_name="snow_p10",
                        lead_hour=lead,
                        unit_scale=METERS_TO_INCHES,
                        is_deterministic=False,
                    )
                )
            elif "90% level" in extra_l:
                _put(
                    SelectedMessage(
                        record=rec,
                        field_name="snow_p90",
                        lead_hour=lead,
                        unit_scale=METERS_TO_INCHES,
                        is_deterministic=False,
                    )
                )
            elif "50% level" in extra_l:
                _put(
                    SelectedMessage(
                        record=rec,
                        field_name="snow_p50",
                        lead_hour=lead,
                        unit_scale=METERS_TO_INCHES,
                        is_deterministic=False,
                    )
                )
            elif "% level" not in extra_l and "ens " not in extra_l:
                _put(
                    SelectedMessage(
                        record=rec,
                        field_name="snow_p50",
                        lead_hour=lead,
                        unit_scale=METERS_TO_INCHES,
                        is_deterministic=True,
                    )
                )

        elif var == "APCP":
            if start is None or lead - start != 6:
                continue
            dt_match = _DT_HOUR_RE.search(rec.extra)
            if dt_match is not None and int(dt_match.group(1)) != 6:
                continue
            if (
                "% level" in extra_l
                or "std dev" in extra_l
                or "prob " in extra_l
                or "ens " in extra_l
            ):
                continue
            _put(
                SelectedMessage(
                    record=rec,
                    field_name="qpf",
                    lead_hour=lead,
                    unit_scale=MM_TO_INCHES,
                    is_deterministic=True,
                )
            )

        elif var == "SNOWLR" and "surface" in level_l:
            if start is not None:
                continue
            if (
                "% level" in extra_l
                or "std dev" in extra_l
                or "prob " in extra_l
                or "ens " in extra_l
            ):
                continue
            _put(
                SelectedMessage(
                    record=rec,
                    field_name="slr",
                    lead_hour=lead,
                    unit_scale=1.0,
                    is_deterministic=True,
                )
            )

        elif var == "SNOWLVL" and "0 m above mean sea level" in level_l:
            if start is not None:
                continue
            _put(
                SelectedMessage(
                    record=rec,
                    field_name="snow_level",
                    lead_hour=lead,
                    unit_scale=METERS_TO_FEET,
                    is_deterministic=True,
                )
            )

        elif var == "TMP" and "2 m above ground" in level_l:
            if start is not None:
                continue
            if "% level" in extra_l or "std dev" in extra_l or "prob " in extra_l:
                continue
            _put(
                SelectedMessage(
                    record=rec,
                    field_name="temp_c",
                    lead_hour=lead,
                    unit_scale=1.0,
                    unit_offset=-273.15,
                    is_deterministic=True,
                )
            )

        elif var == "GUST" and "10 m above ground" in level_l:
            if start is not None:
                continue
            if "% level" in extra_l or "std dev" in extra_l or "prob " in extra_l:
                continue
            _put(
                SelectedMessage(
                    record=rec,
                    field_name="gust_mph",
                    lead_hour=lead,
                    unit_scale=MPS_TO_MPH,
                    is_deterministic=True,
                )
            )

    return sorted(chosen.values(), key=lambda m: (m.lead_hour, m.field_name))


_HTTP_POOL = urllib3.PoolManager(
    num_pools=4,
    maxsize=32,
    headers={"User-Agent": _USER_AGENT},
    retries=urllib3.Retry(total=2, backoff_factor=0.2, status_forcelist=(500, 502, 503, 504)),
)


def _validate_https_url(url: str) -> None:
    if not url.startswith("https://"):
        raise ValueError(f"Only https:// URLs are permitted, got {url!r}")


def _head_exists(url: str, timeout: float = 10.0) -> bool:
    _validate_https_url(url)
    try:
        resp = _HTTP_POOL.request("HEAD", url, timeout=timeout)
        return 200 <= int(resp.status) < 300
    except (urllib3.exceptions.HTTPError, TimeoutError, OSError):
        return False


def find_latest_nbm_cycle(
    now_utc: datetime | None = None,
    max_lookback_hours: int = 12,
    timeout: float = 10.0,
) -> tuple[str, datetime]:
    """Find the latest complete NBM CONUS cycle on AWS PDS.

    Prefers synoptic cycles (00/06/12/18Z) within ``max_lookback_hours``,
    falling back to the latest hourly cycle. NOAA uploads a cycle's files out
    of order over several minutes, so a cycle only counts as complete when every
    6-hourly step up to the last lead hour is there.
    """
    steps = range(6, max(DEFAULT_LEAD_HOURS) + 1, 6)
    base = (now_utc or datetime.now(UTC)).astimezone(UTC)
    base = base.replace(minute=0, second=0, microsecond=0)

    candidates = [base - timedelta(hours=h) for h in range(max_lookback_hours + 1)]
    synoptic = [dt for dt in candidates if dt.hour in _SYNOPTIC_HOURS]
    hourly = [dt for dt in candidates if dt.hour not in _SYNOPTIC_HOURS]

    for dt in synoptic + hourly:
        urls = [f"{nbm_grib_url(dt, step)}.idx" for step in steps]
        if not _head_exists(urls[-1], timeout=timeout):
            continue
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            if all(pool.map(lambda url: _head_exists(url, timeout=timeout), urls)):
                return format_cycle_id(dt), dt

    raise RuntimeError(
        f"No NBM CONUS cycle found within last {max_lookback_hours}h "
        f"before {base.isoformat()}"
    )


def _fetch_text(url: str, timeout: float = 30.0) -> str:
    _validate_https_url(url)
    resp = _HTTP_POOL.request("GET", url, timeout=timeout)
    if resp.status >= 400:
        raise urllib.error.HTTPError(url, resp.status, str(resp.reason), resp.headers, None)
    return resp.data.decode("utf-8", errors="replace")


def _fetch_byte_range(
    url: str,
    start_byte: int,
    end_byte: int | None,
    timeout: float = 60.0,
) -> bytes:
    _validate_https_url(url)
    range_val = f"bytes={start_byte}-{end_byte}" if end_byte is not None else f"bytes={start_byte}-"
    resp = _HTTP_POOL.request("GET", url, headers={"Range": range_val}, timeout=timeout)
    if resp.status >= 400:
        raise urllib.error.HTTPError(url, resp.status, str(resp.reason), resp.headers, None)
    return resp.data


def derive_slr(snow_in: np.ndarray, qpf_in: np.ndarray) -> np.ndarray:
    """Compute snow-to-liquid ratio clamped to ``[0, 30]``."""
    snow = np.asarray(snow_in, dtype=np.float32)
    qpf = np.asarray(qpf_in, dtype=np.float32)
    out = np.zeros_like(snow, dtype=np.float32)
    mask = (qpf >= 0.01) & (snow >= 0.01)
    out[mask] = np.clip(snow[mask] / qpf[mask], 0.0, 30.0)
    return out


def derive_ptype(
    snow_in: np.ndarray,
    qpf_in: np.ndarray,
    temp_c: np.ndarray | None = None,
    snow_level_ft: np.ndarray | None = None,
) -> np.ndarray:
    """Classify precip type as ``uint8`` codes: 0=none, 85=rain, 170=mix, 255=snow."""
    del snow_level_ft  # Reserved for terrain-aware classification when DEM is attached.
    snow = np.asarray(snow_in, dtype=np.float32)
    qpf = np.asarray(qpf_in, dtype=np.float32)

    ptype = np.full(snow.shape, PTYPE_NONE, dtype=np.uint8)
    wet = (qpf >= 0.005) | (snow >= 0.05)
    if not np.any(wet):
        return ptype

    ratio = snow / np.maximum(qpf, np.float32(1e-4))
    is_snow = ratio >= 5.0
    is_mix = (~is_snow) & (ratio >= 1.5)

    if temp_c is not None:
        tc = np.asarray(temp_c, dtype=np.float32)
        is_snow = is_snow | ((tc <= 0.0) & (snow >= 0.05))
        is_mix = (~is_snow) & (is_mix | ((tc <= 2.0) & (snow >= 0.01)))

    ptype[wet] = PTYPE_RAIN
    ptype[wet & is_mix] = PTYPE_MIX
    ptype[wet & is_snow] = PTYPE_SNOW
    return ptype


def _lut_cache_path(
    cache_dir: Path,
    spec: GridSpec,
    src_shape: tuple[int, int],
) -> Path:
    key = (
        f"{spec.width}x{spec.height}_"
        f"{spec.south:.4f}_{spec.west:.4f}_{spec.north:.4f}_{spec.east:.4f}"
    )
    return cache_dir / f"nbm_lcc_{src_shape[0]}x{src_shape[1]}_{spec.grid_id}_{key}.npz"


def _load_or_build_luts(
    grb: Any,
    specs: Sequence[GridSpec],
    lut_cache_dir: Path | None,
) -> dict[str, ReprojectionLUT]:
    src_shape = (int(grb["Nj"]), int(grb["Ni"]))
    luts: dict[str, ReprojectionLUT] = {}
    for spec in specs:
        cache_path = (
            _lut_cache_path(lut_cache_dir, spec, src_shape)
            if lut_cache_dir is not None
            else None
        )
        if cache_path is not None and cache_path.exists():
            luts[spec.grid_id] = ReprojectionLUT.load(cache_path)
            continue
        lats, lons = spec.latlon_mesh()
        lut = build_lut_from_grib_message(grb, lats, lons)
        if cache_path is not None:
            lut.save(cache_path)
        luts[spec.grid_id] = lut
    return luts


def fetch_nbm_conus_cycle(
    lead_hours: Sequence[int] = DEFAULT_LEAD_HOURS,
    corridors: Sequence[str] | None = None,
    lut_cache_dir: str | Path | None = None,
    max_workers: int = 24,
    cycle: tuple[str, datetime] | None = None,
    timeout: float = 60.0,
) -> ConusCycleData:
    """Download matched NBM byte ranges in memory and project to CONUS + corridors.

    Uses ``pygrib.fromstring`` so zero GRIB temp files are written to disk.
    Raw 3.7M-cell source fields are discarded immediately after projection.
    """
    import pygrib

    if cycle is None:
        cycle_id, init_time_utc = find_latest_nbm_cycle(timeout=min(timeout, 15.0))
    else:
        cycle_id, init_time_utc = cycle

    leads = tuple(int(h) for h in lead_hours)
    corridor_list = list(corridors) if corridors is not None else list(CORRIDOR_IDS)
    grid_ids = ["conus"] + [gid for gid in corridor_list if gid != "conus"]
    specs = [CONUS_GRIDS[gid] for gid in grid_ids]
    cache_dir = Path(lut_cache_dir) if lut_cache_dir is not None else None

    # Build 6-hour sub-lead decomposition so 12h and 24h frames sum all constituent steps.
    step_fields = {"snow_p50", "snow_p10", "snow_p90", "qpf"}
    frame_sub_leads: list[list[int]] = []
    sub_lead_targets: dict[int, list[tuple[int, bool]]] = {}
    unique_sub_leads: list[int] = []
    for t_idx, lh in enumerate(leads):
        prev_lh = 0 if t_idx == 0 else leads[t_idx - 1]
        sub_leads = list(range(prev_lh + 6, lh + 1, 6)) or [lh]
        frame_sub_leads.append(sub_leads)
        for sub_lh in sub_leads:
            if sub_lh not in sub_lead_targets:
                sub_lead_targets[sub_lh] = []
                unique_sub_leads.append(sub_lh)
            sub_lead_targets[sub_lh].append((t_idx, sub_lh == lh))

    # Fetch and parse .idx manifests for each unique 6-hour sub-lead in parallel.
    idx_jobs: list[tuple[int, str, SelectedMessage]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        idx_futures = {
            pool.submit(_fetch_text, f"{nbm_grib_url(init_time_utc, sub_lh)}.idx", timeout): sub_lh
            for sub_lh in unique_sub_leads
        }
        for fut in concurrent.futures.as_completed(idx_futures):
            sub_lh = idx_futures[fut]
            grib_url = nbm_grib_url(init_time_utc, sub_lh)
            messages = select_nbm_messages(parse_idx(fut.result()), lead_hours=(sub_lh,))
            # A missing step would read as zero snow, so an incomplete cycle is an error.
            missing = {"snow_p50", "qpf"} - {msg.field_name for msg in messages}
            if missing:
                raise RuntimeError(f"NBM {cycle_id} f{sub_lh:03d} is missing {sorted(missing)}")
            need_inst = any(is_inst for _, is_inst in sub_lead_targets[sub_lh])
            for msg in messages:
                if msg.field_name not in step_fields and not need_inst:
                    continue
                idx_jobs.append((sub_lh, grib_url, msg))

    t_count = len(leads)
    field_names = (
        "snow_p50",
        "snow_p90",
        "snow_p10",
        "qpf",
        "snow_level",
        "slr",
        "temp_c",
        "gust_mph",
    )
    buffers: dict[str, dict[str, np.ndarray]] = {
        spec.grid_id: {
            fn: (
                np.full((t_count, spec.height, spec.width), np.nan, dtype=np.float32)
                if fn in {"snow_level", "slr"}
                else np.zeros((t_count, spec.height, spec.width), dtype=np.float32)
            )
            for fn in field_names
        }
        for spec in specs
    }
    downloaded_fields_by_sub_lead: dict[int, set[str]] = {
        sub_lh: set() for sub_lh in unique_sub_leads
    }

    luts: dict[str, ReprojectionLUT] | None = None

    def _download_one(
        job: tuple[int, str, SelectedMessage],
    ) -> tuple[int, SelectedMessage, bytes]:
        sub_lh, grib_url, msg = job
        raw = _fetch_byte_range(
            grib_url,
            msg.record.start_byte,
            msg.record.end_byte,
            timeout=timeout,
        )
        return sub_lh, msg, raw

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_download_one, job) for job in idx_jobs]
        for fut in concurrent.futures.as_completed(futures):
            sub_lh, msg, raw = fut.result()
            grb = pygrib.fromstring(raw)
            if luts is None:
                luts = _load_or_build_luts(grb, specs, cache_dir)
            vals = grb.values
            if np.ma.isMaskedArray(vals):
                arr = np.ma.filled(vals, np.nan).astype(np.float32, copy=False)
            else:
                arr = np.asarray(vals, dtype=np.float32)
            if msg.unit_scale != 1.0 or msg.unit_offset != 0.0:
                arr = arr * np.float32(msg.unit_scale) + np.float32(msg.unit_offset)

            downloaded_fields_by_sub_lead[sub_lh].add(msg.field_name)
            fill_val = np.nan if msg.field_name in {"snow_level", "slr"} else 0.0
            is_step = msg.field_name in step_fields
            for spec in specs:
                projected = luts[spec.grid_id].apply(arr, fill=fill_val)
                for t_idx, is_inst in sub_lead_targets[sub_lh]:
                    if is_step:
                        buffers[spec.grid_id][msg.field_name][t_idx] += projected
                    elif is_inst:
                        buffers[spec.grid_id][msg.field_name][t_idx] = projected
            # Release raw 3.7M-cell array immediately.
            del arr, vals, grb, raw

    has_real_pct = [
        bool(
            p50_subs := [
                sl for sl in frame_sub_leads[t_idx] if "snow_p50" in downloaded_fields_by_sub_lead[sl]
            ]
        )
        and all(
            "snow_p10" in downloaded_fields_by_sub_lead[sl]
            and "snow_p90" in downloaded_fields_by_sub_lead[sl]
            for sl in p50_subs
        )
        for t_idx in range(t_count)
    ]

    grids: dict[str, ConusGridData] = {}
    for spec in specs:
        buf = buffers[spec.grid_id]
        snow_p50 = np.maximum(buf["snow_p50"], np.float32(0.0))
        snow_p90 = np.maximum(buf["snow_p90"], snow_p50)
        snow_p10 = np.clip(buf["snow_p10"], np.float32(0.0), snow_p50)

        rel_samples: list[np.ndarray] = []
        for t_idx in range(t_count):
            if not has_real_pct[t_idx]:
                continue
            wet = snow_p50[t_idx] > np.float32(0.05)
            if np.any(wet):
                sigma_t = (snow_p90[t_idx, wet] - snow_p10[t_idx, wet]) / np.float32(2.5631)
                rel_samples.append(sigma_t / snow_p50[t_idx, wet])
        if rel_samples:
            sigma_rel_base = float(np.clip(np.median(np.concatenate(rel_samples)), 0.15, 0.85))
        else:
            sigma_rel_base = 0.35

        for t_idx in range(t_count):
            if has_real_pct[t_idx]:
                continue
            rel = min(0.85, sigma_rel_base * float(np.sqrt(leads[t_idx] / 54.0)))
            snow_p10[t_idx] = np.maximum(
                np.float32(0.0),
                snow_p50[t_idx] * np.float32(max(0.0, 1.0 - 1.28155 * rel)),
            )
            snow_p90[t_idx] = snow_p50[t_idx] * np.float32(1.0 + 1.28155 * rel)

        snow_p10 = np.clip(snow_p10, np.float32(0.0), snow_p50)
        snow_p90 = np.maximum(snow_p90, snow_p50)

        step_sigma = np.maximum(np.float32(0.0), (snow_p90 - snow_p10) / np.float32(2.5631))
        s1 = np.cumsum(step_sigma, axis=0, dtype=np.float32)
        s2 = np.cumsum(step_sigma * step_sigma, axis=0, dtype=np.float32)
        cum_sigma = np.sqrt(np.float32(0.75) * s1 * s1 + np.float32(0.25) * s2)
        cum_p50 = np.cumsum(snow_p50, axis=0, dtype=np.float32)
        cum_p10 = np.maximum(np.float32(0.0), cum_p50 - np.float32(1.28155) * cum_sigma)
        cum_p90 = cum_p50 + np.float32(1.28155) * cum_sigma
        cum_p10 = np.clip(cum_p10, np.float32(0.0), cum_p50)
        cum_p90 = np.maximum(cum_p90, cum_p50)
        zero_mask = cum_p50 <= np.float32(0.0)
        cum_p10[zero_mask] = np.float32(0.0)
        cum_p90[zero_mask] = np.float32(0.0)

        qpf = np.maximum(buf["qpf"], np.float32(0.0))
        snow_lvl = np.where(
            np.isfinite(buf["snow_level"]),
            np.maximum(buf["snow_level"], np.float32(0.0)),
            np.float32(np.nan),
        )
        gust = np.maximum(buf["gust_mph"], np.float32(0.0))
        temp_c = buf["temp_c"]
        fallback_slr = derive_slr(snow_p50, qpf)
        slr = np.where(
            np.isfinite(buf["slr"]),
            np.clip(buf["slr"], np.float32(0.0), np.float32(30.0)),
            fallback_slr,
        ).astype(np.float32)
        ptype = derive_ptype(snow_p50, qpf, temp_c=temp_c, snow_level_ft=snow_lvl)

        grids[spec.grid_id] = ConusGridData(
            spec=spec,
            snow_p50_in=snow_p50,
            snow_p90_in=snow_p90,
            snow_p10_in=snow_p10,
            qpf_in=qpf,
            snow_level_ft=snow_lvl,
            slr=slr,
            ptype=ptype,
            gust_mph=gust,
            temp_c=temp_c,
            cum_snow_p50_in=cum_p50,
            cum_snow_p90_in=cum_p90,
            cum_snow_p10_in=cum_p10,
            cum_qpf_in=np.cumsum(qpf, axis=0, dtype=np.float32),
        )

    valid_times = tuple(init_time_utc + timedelta(hours=lh) for lh in leads)
    return ConusCycleData(
        cycle_id=cycle_id,
        init_time_utc=init_time_utc,
        generated_at_utc=datetime.now(UTC),
        lead_hours=leads,
        valid_times_utc=valid_times,
        grids=grids,
    )
