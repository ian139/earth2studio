"""Stage 2: 15-region GHCN-Daily + ECCC snowfall station audit and truth builder.

Always preserves all 43 previously scored pilot/batch1 stations (flagged
`previously_used=True` so splits_v3 keeps them strictly out of sealed_test).
Checks reporting hours (`SNOW_ATTRIBUTES` 4th field) and matches each station
to the 12:00 UTC forecast window.
"""

from __future__ import annotations

import concurrent.futures
import io
import json
import math
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from snowfall.catalog_na import load_na_catalog
from snowfall.regions import NA_REGIONS, assign_na_region
from snowfall.v3.paths import BACKTEST_DATA_DIR, REPORTS_DIR, V3_DATA_DIR, ensure_dirs

GHCN_STATIONS_URL = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt"
GHCN_INVENTORY_URL = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-inventory.txt"
GHCN_CSV_URL = "https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access/{sid}.csv"
ECCC_API_URL = "https://api.weather.gc.ca/collections/climate-daily/items"

MM_TO_IN = 1.0 / 25.4
CM_TO_IN = 1.0 / 2.54
MAX_DAILY_SNOW_IN = 60.0
DATE_START = "2021-10-01"
DATE_END = "2026-05-31"
WATER_YEARS = (2022, 2023, 2024, 2025, 2026)
WINTER_MONTHS = (11, 12, 1, 2, 3, 4)
MAX_STATIONS_PER_REGION = 16
CANADIAN_REGIONS = frozenset({"bc_coast", "canadian_rockies", "ontario", "quebec"})


def _haversine_mi(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 3958.7613
    p1 = math.radians(lat1)
    p2 = np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _water_year(dates: pd.Series) -> pd.Series:
    return dates.dt.year + (dates.dt.month >= 10).astype(int)


def _load_previously_used_ids() -> dict[str, str]:
    used: dict[str, str] = {}
    for fn in ("pilot_stations.parquet", "batch1_stations.parquet"):
        p = BACKTEST_DATA_DIR / fn
        if p.exists():
            df = pd.read_parquet(p)
            for r in df.itertuples(index=False):
                used[str(r.station_id)] = str(r.region)
    return used


def _download_inventory() -> tuple[Path, Path]:
    ensure_dirs()
    st_path = V3_DATA_DIR / "ghcnd-stations.txt"
    inv_path = V3_DATA_DIR / "ghcnd-inventory.txt"
    if not st_path.exists():
        urllib.request.urlretrieve(GHCN_STATIONS_URL, st_path)
    if not inv_path.exists():
        urllib.request.urlretrieve(GHCN_INVENTORY_URL, inv_path)
    return st_path, inv_path


def _parse_candidates(used_ids: dict[str, str], resorts_by_reg: dict[str, list]) -> pd.DataFrame:
    st_path, inv_path = _download_inventory()
    snow_inv: dict[str, tuple[int, int]] = {}
    with open(inv_path, encoding="utf-8") as fh:
        for line in fh:
            if line[31:35] == "SNOW":
                sid = line[:11].strip()
                y0, y1 = int(line[36:40]), int(line[41:45])
                if sid in used_ids or (y0 <= 2022 and y1 >= 2025):
                    snow_inv[sid] = (y0, y1)

    rows = []
    with open(st_path, encoding="utf-8") as fh:
        for line in fh:
            sid = line[:11].strip()
            if sid not in snow_inv:
                continue
            if sid[:2] not in ("US", "CA"):
                continue
            lat = float(line[12:20])
            lon = float(line[21:30])
            el_m = float(line[31:37])
            if el_m < -500:
                continue
            state = line[38:40].strip()
            name = line[41:71].strip()
            if sid in used_ids:
                reg = used_ids[sid]
            else:
                try:
                    reg = assign_na_region(sid, state, lat, lon)
                except ValueError:
                    continue
                if reg not in NA_REGIONS:
                    continue
            rs = resorts_by_reg.get(reg, [])
            if not rs:
                continue
            r_lats = np.array([r.lat for r in rs], dtype=np.float64)
            r_lons = np.array([r.lon for r in rs], dtype=np.float64)
            dist_mi = float(_haversine_mi(lat, lon, r_lats, r_lons).min())
            y0, y1 = snow_inv[sid]
            rows.append(
                {
                    "station_id": sid,
                    "name": name,
                    "state": state,
                    "region": reg,
                    "lat": lat,
                    "lon": lon,
                    "elevation_ft": el_m * 3.28084,
                    "dist_resort_mi": dist_mi,
                    "y0": y0,
                    "y1": y1,
                    "previously_used": sid in used_ids,
                }
            )
    return pd.DataFrame(rows)


def _select_probe_pool(cands: pd.DataFrame, resorts_by_reg: dict[str, list]) -> pd.DataFrame:
    """Pick promising candidates per region favoring high elevation near resorts + state balance."""
    keep_parts = []
    for reg in sorted(NA_REGIONS):
        sub = cands[cands["region"] == reg].copy()
        used = sub[sub["previously_used"]]
        fresh = sub[~sub["previously_used"]].copy()
        # Prefer stations within 60 miles of a resort (expand to 100 mi for sparse regions)
        near = fresh[fresh["dist_resort_mi"] <= 60.0].copy()
        if len(near) < 30:
            near = fresh[fresh["dist_resort_mi"] <= 100.0].copy()
        if len(near) < 20:
            near = fresh.copy()
        # Guard against CoCoRaHS feet-vs-meters bugs in ranking by capping elevation at region max resort summit + 500
        max_sum = float(max(r.summit_ft for r in resorts_by_reg[reg]))
        med_el = float(np.median([r.mid_ft for r in resorts_by_reg[reg]]))
        el_capped = np.minimum(near["elevation_ft"], max_sum + 500.0)
        near["_score"] = el_capped - 10.0 * near["dist_resort_mi"] - 0.1 * np.maximum(0.0, med_el - el_capped)
        near = near.sort_values("_score", ascending=False)
        # Round-robin across states first so PA/VA/MT/ID/ME aren't drowned out by NC/WY/NH
        states = list(near["state"].dropna().unique())
        limit = 70 if reg in CANADIAN_REGIONS else 50
        rr_rows = []
        by_st = {s: near[near["state"] == s].index.tolist() for s in states}
        round_i = 0
        while len(rr_rows) < limit:
            added = False
            for s in states:
                idxs = by_st[s]
                if round_i < len(idxs):
                    rr_rows.append(idxs[round_i])
                    added = True
                    if len(rr_rows) >= limit:
                        break
            if not added:
                break
            round_i += 1
        picked = pd.concat([used, near.loc[rr_rows]], ignore_index=True).drop_duplicates(subset=["station_id"])
        keep_parts.append(picked.drop(columns=["_score"], errors="ignore"))
    return pd.concat(keep_parts, ignore_index=True)


def _parse_obs_hour_local(attr_series: pd.Series, station_id: str) -> tuple[float, str]:
    """Return (median_local_hour_0_24, source_label) from GHCN SNOW_ATTRIBUTES."""
    hours = []
    for raw in attr_series.dropna().astype(str):
        parts = raw.split(",")
        if len(parts) >= 4:
            tok = parts[3].strip()
            if tok.isdigit() and 0 <= int(tok) <= 2400:
                hh = int(tok) // 100
                mm = int(tok) % 100
                if 0 <= hh <= 24 and 0 <= mm < 60:
                    hours.append(hh + mm / 60.0)
    if hours:
        return float(np.median(hours)), "ghcn_attr"
    if station_id.startswith("US1"):
        return 7.0, "cocorahs_std_0700"
    if station_id.startswith("USW"):
        return 24.0, "wban_midnight"
    if station_id.startswith("CA"):
        return 6.0, "eccc_clim_day_0600"
    return 7.0, "coop_default_0700"


def _obs_hour_utc_offset(hour_local: float, tz_name: str) -> tuple[float, float]:
    """Compute winter (Jan 15) UTC observation hour and signed offset vs 12:00 UTC."""
    tz = ZoneInfo(tz_name)
    dt_local = datetime(2025, 1, 15, int(hour_local) % 24, int((hour_local % 1) * 60), tzinfo=tz)
    utc_offset_h = dt_local.utcoffset().total_seconds() / 3600.0
    hour_utc = (hour_local - utc_offset_h) % 24.0
    # Signed difference in [-12, +12] relative to 12:00 UTC valid_end
    diff = ((hour_utc - 12.0 + 12.0) % 24.0) - 12.0
    return round(hour_utc, 2), round(diff, 2)


def _extract_qflag(attr_series: pd.Series) -> pd.Series:
    s = attr_series.fillna("").astype(str)
    parts = s.str.split(",", expand=False)
    return parts.map(lambda p: p[1].strip() if isinstance(p, list) and len(p) > 1 else "")


def _fetch_one_ghcn(row: dict) -> tuple[dict | None, pd.DataFrame | None]:
    sid = row["station_id"]
    url = GHCN_CSV_URL.format(sid=sid)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "earth2studio-snowfall-v3/1.0"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw = resp.read()
        df = pd.read_csv(io.BytesIO(raw), low_memory=False)
    except Exception:
        return None, None
    if "SNOW" not in df.columns or "DATE" not in df.columns or df.empty:
        return None, None

    df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")
    df = df[(df["DATE"] >= DATE_START) & (df["DATE"] <= DATE_END)].copy()
    if df.empty:
        return None, None

    snow_mm = pd.to_numeric(df["SNOW"], errors="coerce")
    qflag = _extract_qflag(df["SNOW_ATTRIBUTES"]) if "SNOW_ATTRIBUTES" in df.columns else pd.Series("", index=df.index)
    snow_in = snow_mm * MM_TO_IN
    qc_ok = snow_in.notna() & (qflag == "") & (snow_in >= 0.0) & (snow_in <= MAX_DAILY_SNOW_IN)
    df = df.loc[qc_ok].copy()
    if df.empty:
        return None, None

    df["obs_snow_in"] = (pd.to_numeric(df["SNOW"], errors="coerce") * MM_TO_IN).astype(np.float64)
    df["obs_snwd_in"] = (pd.to_numeric(df["SNWD"], errors="coerce") * MM_TO_IN) if "SNWD" in df.columns else np.nan
    df["obs_prcp_in"] = (pd.to_numeric(df["PRCP"], errors="coerce") * MM_TO_IN / 10.0) if "PRCP" in df.columns else np.nan
    df["water_year"] = _water_year(df["DATE"]).astype(int)
    df["month"] = df["DATE"].dt.month.astype(int)

    winter = df[df["month"].isin(WINTER_MONTHS)]
    wy_counts = winter.groupby("water_year").size().to_dict()
    n_wy_ok = sum(1 for wy in WATER_YEARS if wy_counts.get(wy, 0) >= 60)

    hour_local, hour_src = _parse_obs_hour_local(
        df["SNOW_ATTRIBUTES"] if "SNOW_ATTRIBUTES" in df.columns else pd.Series(dtype=str), sid
    )
    tz_name = NA_REGIONS[row["region"]].tz
    hour_utc, diff_12z = _obs_hour_utc_offset(hour_local, tz_name)

    meta = {
        **row,
        "source_network": "GHCN",
        "license": "NOAA NCEI public domain",
        "obs_hour_local": round(hour_local, 2),
        "obs_hour_source": hour_src,
        "obs_hour_utc": hour_utc,
        "offset_vs_12z_h": diff_12z,
        "n_winters_ge60d": int(n_wy_ok),
        **{f"n_wy{wy}": int(wy_counts.get(wy, 0)) for wy in WATER_YEARS},
        "n_total_winter": int(len(winter)),
        "n_snow_days": int((winter["obs_snow_in"] >= 1.0).sum()),
        "n_6in_plus": int((winter["obs_snow_in"] >= 6.0).sum()),
    }
    # Align valid_end_utc to 12:00 UTC of DATE (evening obs >=16h local shifted +0d vs 12Z recorded in offset_vs_12z_h)
    valid_end = df["DATE"].dt.tz_localize("UTC") + pd.Timedelta(hours=12)
    out = pd.DataFrame(
        {
            "station_id": sid,
            "region": row["region"],
            "obs_date": df["DATE"].dt.strftime("%Y-%m-%d"),
            "valid_end_utc": valid_end,
            "water_year": df["water_year"].to_numpy(dtype=int),
            "obs_snow_in": df["obs_snow_in"].to_numpy(dtype=np.float64),
            "obs_snwd_in": df["obs_snwd_in"].to_numpy(dtype=np.float64),
            "qc_passed": True,
            "source_network": "GHCN",
        }
    )
    return meta, out


def _fetch_eccc_region_supplement(reg: str, prov: str, existing_count: int) -> tuple[list[dict], list[pd.DataFrame]]:
    """Query ECCC GeoMet API (Open Government Licence - Canada) if GHCN CA coverage is sparse."""
    if existing_count >= 8:
        return [], []
    spec = NA_REGIONS[reg]
    (s, w), (n, e) = spec.bounds
    bbox = f"{w},{s},{e},{n}"
    # Discover stations with non-null TOTAL_SNOW on a snowy January day in WY2023 and WY2025
    found: dict[str, dict] = {}
    for probe_date in ("2023-01-15", "2024-01-15", "2025-01-15"):
        params = urllib.parse.urlencode(
            {
                "f": "json",
                "limit": 200,
                "PROVINCE_CODE": prov,
                "bbox": bbox,
                "datetime": f"{probe_date}T00:00:00Z/{probe_date}T23:59:59Z",
            }
        )
        try:
            data = json.loads(urllib.request.urlopen(f"{ECCC_API_URL}?{params}", timeout=20).read())
        except Exception:
            continue
        for feat in data.get("features", []):
            p = feat.get("properties") or {}
            if p.get("TOTAL_SNOW") is None:
                continue
            cid = str(p.get("CLIMATE_IDENTIFIER") or "")
            coords = (feat.get("geometry") or {}).get("coordinates") or [None, None]
            if cid and coords[0] is not None and coords[1] is not None:
                found[cid] = {
                    "station_id": f"ECCC_{cid}",
                    "climate_id": cid,
                    "name": str(p.get("STATION_NAME") or cid),
                    "lat": float(coords[1]),
                    "lon": float(coords[0]),
                    "state": prov,
                    "region": reg,
                }
    if not found:
        return [], []

    metas, frames = [], []
    # Fetch up to 20 discovered stations
    for cid, info in list(found.items())[:20]:
        params = urllib.parse.urlencode(
            {
                "f": "json",
                "limit": 2500,
                "CLIMATE_IDENTIFIER": cid,
                "datetime": f"{DATE_START}T00:00:00Z/{DATE_END}T23:59:59Z",
                "sortby": "LOCAL_DATE",
            }
        )
        try:
            data = json.loads(urllib.request.urlopen(f"{ECCC_API_URL}?{params}", timeout=25).read())
        except Exception:
            continue
        recs = []
        for feat in data.get("features", []):
            p = feat.get("properties") or {}
            ts = p.get("TOTAL_SNOW")
            if ts is None:
                continue
            try:
                snow_in = float(ts) * CM_TO_IN
            except (TypeError, ValueError):
                continue
            if not (0.0 <= snow_in <= MAX_DAILY_SNOW_IN):
                continue
            ld = str(p.get("LOCAL_DATE") or "")[:10]
            if len(ld) != 10:
                continue
            sg = p.get("SNOW_ON_GROUND")
            snwd_in = float(sg) * CM_TO_IN if sg is not None else np.nan
            recs.append((ld, snow_in, snwd_in))
        if not recs:
            continue
        df = pd.DataFrame(recs, columns=["obs_date", "obs_snow_in", "obs_snwd_in"])
        dt = pd.to_datetime(df["obs_date"])
        df["water_year"] = _water_year(dt).astype(int)
        df["month"] = dt.dt.month.astype(int)
        winter = df[df["month"].isin(WINTER_MONTHS)]
        wy_counts = winter.groupby("water_year").size().to_dict()
        n_wy_ok = sum(1 for wy in WATER_YEARS if wy_counts.get(wy, 0) >= 60)
        if n_wy_ok < 2:
            continue
        hour_utc, diff_12z = _obs_hour_utc_offset(6.0, spec.tz)
        metas.append(
            {
                "station_id": info["station_id"],
                "name": info["name"],
                "state": prov,
                "region": reg,
                "lat": info["lat"],
                "lon": info["lon"],
                "elevation_ft": np.nan,
                "dist_resort_mi": np.nan,
                "y0": int(df["water_year"].min()),
                "y1": int(df["water_year"].max()),
                "previously_used": False,
                "source_network": "ECCC_GeoMet",
                "license": "Open Government Licence - Canada",
                "obs_hour_local": 6.0,
                "obs_hour_source": "eccc_clim_day_0600",
                "obs_hour_utc": hour_utc,
                "offset_vs_12z_h": diff_12z,
                "n_winters_ge60d": int(n_wy_ok),
                **{f"n_wy{wy}": int(wy_counts.get(wy, 0)) for wy in WATER_YEARS},
                "n_total_winter": int(len(winter)),
                "n_snow_days": int((winter["obs_snow_in"] >= 1.0).sum()),
                "n_6in_plus": int((winter["obs_snow_in"] >= 6.0).sum()),
            }
        )
        frames.append(
            pd.DataFrame(
                {
                    "station_id": info["station_id"],
                    "region": reg,
                    "obs_date": df["obs_date"],
                    "valid_end_utc": pd.to_datetime(df["obs_date"]).dt.tz_localize("UTC") + pd.Timedelta(hours=12),
                    "water_year": df["water_year"].to_numpy(dtype=int),
                    "obs_snow_in": df["obs_snow_in"].to_numpy(dtype=np.float64),
                    "obs_snwd_in": df["obs_snwd_in"].to_numpy(dtype=np.float64),
                    "qc_passed": True,
                    "source_network": "ECCC_GeoMet",
                }
            )
        )
    return metas, frames


def run_data_audit() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ensure_dirs()
    resorts = load_na_catalog()
    resorts_by_reg: dict[str, list] = {}
    for r in resorts:
        resorts_by_reg.setdefault(r.region, []).append(r)

    used_ids = _load_previously_used_ids()
    print(f"[audit] Preserving {len(used_ids)} previously used stations (guaranteed dev-only).", flush=True)

    cands = _parse_candidates(used_ids, resorts_by_reg)
    pool = _select_probe_pool(cands, resorts_by_reg)
    print(f"[audit] Probing {len(pool)} GHCN-Daily candidate stations across 15 regions...", flush=True)

    metas: list[dict] = []
    obs_by_sid: dict[str, pd.DataFrame] = {}
    records = pool.to_dict(orient="records")
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for meta, df_obs in ex.map(_fetch_one_ghcn, records):
            if meta is None or df_obs is None:
                continue
            # Always keep previously used stations; require >=3 winters & WY2023>=60d for new ones
            if meta["previously_used"] or (
                meta["n_winters_ge60d"] >= 3 and meta["n_wy2023"] >= 60 and meta["n_total_winter"] >= 240
            ):
                metas.append(meta)
                obs_by_sid[meta["station_id"]] = df_obs

    meta_df = pd.DataFrame(metas)
    print(f"[audit] Qualified GHCN stations: {len(meta_df)}", flush=True)

    # Supplement sparse Canadian regions via ECCC GeoMet API if needed
    ca_prov_map = {
        "bc_coast": "BC",
        "canadian_rockies": "AB",
        "ontario": "ON",
        "quebec": "QC",
    }
    for reg, prov in ca_prov_map.items():
        cnt = int((meta_df["region"] == reg).sum()) if not meta_df.empty else 0
        if cnt < 8:
            print(f"[audit] Region {reg} has only {cnt} GHCN SNOW stations; checking ECCC GeoMet ({prov})...", flush=True)
            e_metas, e_frames = _fetch_eccc_region_supplement(reg, prov, cnt)
            if e_metas:
                meta_df = pd.concat([meta_df, pd.DataFrame(e_metas)], ignore_index=True)
                for ef in e_frames:
                    obs_by_sid[ef["station_id"].iloc[0]] = ef
                print(f"[audit] Added {len(e_metas)} ECCC stations for {reg}.", flush=True)

    # Select up to MAX_STATIONS_PER_REGION per region (all previously_used + best new)
    selected_parts = []
    cov_rows = []
    for reg in sorted(NA_REGIONS):
        sub = meta_df[meta_df["region"] == reg].copy() if not meta_df.empty else pd.DataFrame()
        rs = resorts_by_reg[reg]
        r_med_mid = float(np.median([r.mid_ft for r in rs]))
        r_med_sum = float(np.median([r.summit_ft for r in rs]))
        r_max_sum = float(max(r.summit_ft for r in rs))

        if sub.empty:
            cov_rows.append(
                {
                    "region": reg, "n_resorts": len(rs), "resort_med_mid_ft": round(r_med_mid),
                    "resort_med_summit_ft": round(r_med_sum), "resort_max_summit_ft": round(r_max_sum),
                    "n_stations": 0, "n_prev_used": 0, "n_new_unused": 0,
                    "stn_min_ft": None, "stn_max_ft": None, "elev_gap_to_summit_ft": None,
                    "n_wy2022_ok": 0, "n_wy2023_ok": 0, "n_wy2024_ok": 0, "n_wy2025_ok": 0, "n_wy2026_ok": 0,
                    "median_offset_12z_h": None, "total_snow_days": 0, "total_6in_plus": 0,
                    "stage2_status": "neither_borrow_only",
                }
            )
            continue

        used = sub[sub["previously_used"]].copy()
        fresh = sub[~sub["previously_used"]].copy()
        # Favor high elevation, multi-winter completeness, proximity to resorts, and state balance
        max_sum = float(max(r.summit_ft for r in rs))
        el_rank = np.minimum(fresh["elevation_ft"].fillna(0.0), max_sum + 500.0)
        fresh["_rank"] = (
            el_rank
            + 500.0 * fresh["n_winters_ge60d"]
            - 15.0 * fresh["dist_resort_mi"].fillna(30.0)
        )
        fresh = fresh.sort_values("_rank", ascending=False)
        n_room = max(4, MAX_STATIONS_PER_REGION - len(used))
        # Ensure multi-state representation via round-robin across states (preferring ski states)
        states = list(fresh["state"].dropna().unique())
        # Order states by their best station's rank
        states.sort(key=lambda s: float(fresh[fresh["state"] == s]["_rank"].max()), reverse=True)
        by_st = {s: fresh[fresh["state"] == s].index.tolist() for s in states}
        chosen_idx: list[int] = []
        round_i = 0
        # For broad multi-state regions, cap round-robin breadth cleanly so key states get >= 3-4 stations
        while len(chosen_idx) < n_room:
            added = False
            for s in states:
                idxs = by_st[s]
                if round_i < len(idxs):
                    chosen_idx.append(idxs[round_i])
                    added = True
                    if len(chosen_idx) >= n_room:
                        break
            if not added:
                break
            round_i += 1
        picked = pd.concat([used, fresh.loc[chosen_idx]], ignore_index=True).drop(columns=["_rank"], errors="ignore")
        selected_parts.append(picked)

        el_valid = picked["elevation_ft"].dropna()
        n_new = int((~picked["previously_used"]).sum())
        n_wy23 = int((picked["n_wy2023"] >= 60).sum())
        tot_sd = int(picked["n_snow_days"].sum())
        tot_6 = int(picked["n_6in_plus"].sum())
        if len(picked) >= 8 and tot_6 >= 100 and n_wy23 >= 6:
            status = "model+range"
        elif len(picked) >= 4 and tot_sd >= 200:
            status = "range_only"
        else:
            status = "neither_borrow_only"

        cov_rows.append(
            {
                "region": reg,
                "n_resorts": len(rs),
                "resort_med_mid_ft": round(r_med_mid),
                "resort_med_summit_ft": round(r_med_sum),
                "resort_max_summit_ft": round(r_max_sum),
                "n_stations": int(len(picked)),
                "n_prev_used": int(len(used)),
                "n_new_unused": n_new,
                "stn_min_ft": round(float(el_valid.min())) if len(el_valid) else None,
                "stn_max_ft": round(float(el_valid.max())) if len(el_valid) else None,
                "elev_gap_to_summit_ft": round(r_med_sum - float(el_valid.max())) if len(el_valid) else None,
                **{f"n_wy{wy}_ok": int((picked[f"n_wy{wy}"] >= 60).sum()) for wy in WATER_YEARS},
                "median_offset_12z_h": round(float(picked["offset_vs_12z_h"].median()), 1),
                "total_snow_days": tot_sd,
                "total_6in_plus": tot_6,
                "stage2_status": status,
            }
        )

    return _save_outputs(selected_parts, obs_by_sid, cov_rows)


def _verify_elevations_terrarium(stations_df: pd.DataFrame) -> pd.DataFrame:
    """Verify GHCN station elevations against AWS Terrarium DEM to catch ft-vs-m bugs."""
    from snowfall.catalog_na import _fetch_point_elevation_ft

    tile_cache: dict[tuple[int, int, int], np.ndarray] = {}
    dem_vals = []
    for r in stations_df.itertuples(index=False):
        try:
            dem_ft = _fetch_point_elevation_ft(float(r.lat), float(r.lon), zoom=10, tile_cache=tile_cache)
        except Exception:
            dem_ft = float("nan")
        dem_vals.append(dem_ft)
    out = stations_df.copy()
    out["dem_elev_ft"] = np.array(dem_vals, dtype=np.float64)
    ghcn_el = out["elevation_ft"].to_numpy(dtype=np.float64)
    dem_el = out["dem_elev_ft"].to_numpy(dtype=np.float64)
    bad = np.isfinite(dem_el) & (~np.isfinite(ghcn_el) | (np.abs(ghcn_el - dem_el) > 1000.0))
    n_bad = int(np.sum(bad))
    if n_bad:
        print(f"[audit] Corrected {n_bad} station elevation(s) differing >1000 ft from Terrarium DEM:", flush=True)
        for i in np.flatnonzero(bad):
            print(
                f"  {out.iloc[i]['station_id']} ({out.iloc[i]['name']}, {out.iloc[i]['state']}): "
                f"GHCN={ghcn_el[i]:.0f}ft -> DEM={dem_el[i]:.0f}ft",
                flush=True,
            )
    out["ghcn_elev_ft"] = ghcn_el
    out["elevation_ft"] = np.where(bad, dem_el, ghcn_el)
    out["elev_source"] = np.where(bad, "terrarium_corrected", "ghcn")
    return out


def _save_outputs(selected_parts: list[pd.DataFrame], obs_by_sid: dict[str, pd.DataFrame], cov_rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    stations_df = pd.concat(selected_parts, ignore_index=True)
    stations_df = _verify_elevations_terrarium(stations_df)
    truth_df = pd.concat([obs_by_sid[s] for s in stations_df["station_id"] if s in obs_by_sid], ignore_index=True)
    cov_df = pd.DataFrame(cov_rows)
    # Recompute stn_min_ft, stn_max_ft, elev_gap_to_summit_ft after DEM elevation correction
    for i, r in cov_df.iterrows():
        sub = stations_df[stations_df["region"] == r["region"]]["elevation_ft"].dropna()
        if len(sub):
            cov_df.loc[i, "stn_min_ft"] = round(float(sub.min()))
            cov_df.loc[i, "stn_max_ft"] = round(float(sub.max()))
            cov_df.loc[i, "elev_gap_to_summit_ft"] = round(float(r["resort_med_summit_ft"]) - float(sub.max()))
    stations_df.to_parquet(V3_DATA_DIR / "stations_15r.parquet", index=False)
    truth_df.to_parquet(V3_DATA_DIR / "truth_daily_15r.parquet", index=False)
    cov_df.to_csv(REPORTS_DIR / "data_coverage_15r.csv", index=False)
    print("\n=== STAGE 2: 15-REGION STATION COVERAGE (DEM-verified, state-balanced) ===", flush=True)
    print(cov_df.to_string(index=False), flush=True)
    print(f"\nTotal selected stations: {len(stations_df)} | Total daily truth rows: {len(truth_df)}", flush=True)
    return stations_df, truth_df, cov_df


if __name__ == "__main__":
    run_data_audit()
