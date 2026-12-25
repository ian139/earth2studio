"""Single-function portable inference API for frozen snowfall model v3.

NOT integrated into production (`snowfall/conus/`, `snowfall/serve/`, or `../ski-tracker`).
Builds features with the EXACT same functions as training (`features_v3.compute_daily_features`
and `features_v3.aggregate_window_features`).

Contract:
  - Missing `model_path` -> raises `FileNotFoundError`.
  - Corrupt or invalid model file -> raises `ValueError`.
  - Missing required source (`hrrr`, `gfs`, `gefs`) or ANY blank field the model uses
    from a source (`nbm`, `hrrr`, `gfs`, `gefs`) on a required day -> uses Stage 3
    (`s3_eb_rel_k60`), sets `routed_model = "s3_eb_rel_k60_fallback"`, and names every
    missing source/field in `fallback_reason` (for example,
    `"missing_sources:gefs"` or `"missing_fields:gfs.gfs_rh700(6/7)"`).
  - Works mechanically for 00, 06, 12, and 18 UTC `init_time_utc` runs (note: 00, 06,
    and 18 UTC forecast accuracy is unmeasured; all backtests used 12 UTC cycles).
  - Always enforces `1d <= 3d <= 7d <= 11d` and `0 <= P10 <= P50 <= P90`.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd

from snowfall.backtest.windows import (
    count_window_monotonicity_violations,
    enforce_window_monotonicity,
)
from snowfall.v3.features_v3 import aggregate_window_features, compute_daily_features
from snowfall.v3.honest_range import CLIMATE_GROUPS, apply_honest_range_table
from snowfall.v3.metrics_v3 import WINDOWS_DAYS

logger = logging.getLogger(__name__)

# Every daily field consumed by features_v3.py for Stage 4 ML models.
# Tuples are (canonical_column_name, min_lead_hours).
_REQUIRED_DAILY_FIELDS: dict[str, tuple[tuple[str, int], ...]] = {
    "nbm": (
        ("nbm_snow_in", 24),
        ("nbm_qpf_in", 24),
        ("nbm_t2m_c", 24),
        ("nbm_slr", 24),
        ("nbm_snow_level_ft", 24),
        ("nbm_gust_mph", 24),
    ),
    "hrrr": (
        ("hrrr_snow_in", 24),
        ("hrrr_qpf_in", 24),
        ("hrrr_weasd_in", 24),
        ("hrrr_t2m_c", 24),
        ("hrrr_d2m_c", 24),
        ("hrrr_csnow", 24),
    ),
    "gfs": (
        ("gfs_snow_in", 24),
        ("gfs_qpf_in", 24),
        # GFS f024 has no prior-day WEASD in the archive (0% finite at f024, 100% at f048+).
        ("gfs_dweasd_in", 48),
        ("gfs_csnow", 24),
        ("gfs_t850_k", 24),
        ("gfs_t700_k", 24),
        ("gfs_rh700", 24),
        ("gfs_u700", 24),
        ("gfs_v700", 24),
        ("gfs_w700", 24),
    ),
    "gefs": (
        ("gefs_avg_qpf_in", 24),
        ("gefs_spr_qpf_in", 24),
        ("gefs_avg_snow10_in", 24),
        ("gefs_spr_snow10_in", 24),
        ("gefs_spr_t2m_c", 24),
    ),
}


def _load_frozen_bundle(model_path: str | Path) -> dict[str, Any]:
    mpath = Path(model_path)
    if not mpath.exists():
        raise FileNotFoundError(f"Frozen v3 model not found: {mpath}")
    try:
        payload = joblib.load(mpath)
    except Exception as exc:
        raise ValueError(f"Corrupt frozen v3 model file: {mpath}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid frozen v3 model payload type ({type(payload).__name__}): {mpath}")
    for req_key in ("routing", "s3_tables", "ml_bundles"):
        if req_key not in payload:
            raise ValueError(f"Invalid frozen v3 model missing key {req_key!r}: {mpath}")
    return payload


def _required_sources(model_name: str) -> tuple[str, ...]:
    req: list[str] = ["nbm"]
    if "hrrr" in model_name or model_name in ("h6_blend_tree_emos_s3", "h7_blend_tail_fix"):
        req.append("hrrr")
    if "gfs" in model_name or model_name in ("h6_blend_tree_emos_s3", "h7_blend_tail_fix"):
        req.append("gfs")
    if "gefs" in model_name or "emos" in model_name or model_name in ("h6_blend_tree_emos_s3", "h7_blend_tail_fix"):
        req.append("gefs")
    return tuple(req)


def _source_max_lead(source: str, window_days: int) -> int:
    if source == "hrrr":
        return 24 * min(int(window_days), 2)
    if source == "gefs":
        # NOAA GEFS 0.25-deg pgrb2sp25 ends at f240 (10 days), matching training.
        return 24 * min(int(window_days), 10)
    return 24 * int(window_days)


def _build_field_completeness_reasons(
    daily: pd.DataFrame,
    wdf: pd.DataFrame,
    *,
    req_sources: tuple[str, ...],
    provided_sources: set[str],
    window_days: int,
) -> list[str]:
    """Check every used field on every required day for each `(station_id, init_time_utc)` row.

    Returns one reason string per row of `wdf` ('' means all sources and fields complete).
    """
    n = len(wdf)
    missing_sources = [s for s in req_sources if s != "nbm" and s not in provided_sources]

    # Pre-index daily counts per (station_id, init_time_utc) for each active source & required field
    active_sources = [s for s in req_sources if s == "nbm" or s in provided_sources]
    keys_series = list(zip(wdf["station_id"].astype(str).tolist(), wdf["init_time_utc"].tolist()))
    key_index = pd.MultiIndex.from_tuples(keys_series, names=["station_id", "init_time_utc"])

    d_sub_base = daily[daily["lead_hours"] <= 24 * int(window_days)].copy()
    d_sub_base["_sid_str"] = d_sub_base["station_id"].astype(str)

    field_issues: list[list[str]] = [[] for _ in range(n)]
    for src in sorted(active_sources):
        max_lh = _source_max_lead(src, window_days)
        for col, min_lh in _REQUIRED_DAILY_FIELDS[src]:
            if max_lh < min_lh:
                continue
            need = (max_lh - min_lh) // 24 + 1
            if col not in d_sub_base.columns:
                tag = f"{src}.{col}(0/{need})"
                for i in range(n):
                    field_issues[i].append(tag)
                continue
            sl = d_sub_base[(d_sub_base["lead_hours"] >= min_lh) & (d_sub_base["lead_hours"] <= max_lh)]
            vals = sl[col].to_numpy(dtype=np.float64)
            finite = np.isfinite(vals)
            cnt_s = (
                pd.Series(finite.astype(np.int64), index=sl.index)
                .groupby([sl["_sid_str"], sl["init_time_utc"]], sort=False)
                .sum()
            )
            aligned = cnt_s.reindex(key_index, fill_value=0).to_numpy(dtype=np.int64)
            bad_idx = np.flatnonzero(aligned < need)
            for i in bad_idx:
                field_issues[int(i)].append(f"{src}.{col}({int(aligned[i])}/{need})")

    out: list[str] = []
    for i in range(n):
        parts: list[str] = []
        if missing_sources:
            parts.append("missing_sources:" + ",".join(sorted(missing_sources)))
        if field_issues[i]:
            parts.append("missing_fields:" + ",".join(field_issues[i]))
        out.append(";".join(parts))
    return out


def predict_resorts_v3(
    nbm_daily_df: pd.DataFrame,
    resorts_df: pd.DataFrame,
    *,
    model_path: str | Path,
    extra_models: Mapping[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Predict calibrated, strictly monotonic 1, 3, 7, and 11-day totals for all resorts.

    Parameters
    ----------
    nbm_daily_df : pd.DataFrame
        Daily 24h NBM rows (lead_hours = 24..264) for any UTC init cycle (00, 06, 12, 18).
    resorts_df : pd.DataFrame
        Resort catalog (`slug`/`resort_slug`/`station_id`, `region`, `mid_ft`/`elevation_ft`,
        optional `nbm_elev_ft`, `hrrr_elev_ft`, `gfs_elev_ft`).
    model_path : str | Path
        Path to `frozen_model_v3.joblib`. Raises `FileNotFoundError` if missing,
        `ValueError` if corrupt or invalid.
    extra_models : Mapping[str, pd.DataFrame] | None
        Optional raw daily DataFrames keyed by source name: `"hrrr"`, `"gfs"`, `"gefs"`.
        Any row missing a required source or with any blank used field on a required day
        uses Stage 3 `s3_eb_rel_k60` and names every gap in `fallback_reason`.

    Returns
    -------
    pd.DataFrame
        One row per `(station_id, init_time_utc, window_days)` with columns
        `snow_in`, `snow_p10_in`, `snow_p50_in`, `snow_p90_in`, `routed_model`,
        and `fallback_reason`. Guaranteed `1d <= 3d <= 7d <= 11d` and
        `0 <= snow_p10_in <= snow_p50_in <= snow_p90_in`.
    """
    payload = _load_frozen_bundle(model_path)
    routing: dict[str, str] = payload["routing"]
    s3_tables: dict[int, dict[str, Any]] = payload["s3_tables"]
    ml_bundles: dict[str, dict[int, Any]] = payload["ml_bundles"]

    if nbm_daily_df.empty or resorts_df.empty:
        return pd.DataFrame()

    ex_map = extra_models or {}
    hrrr_df = ex_map.get("hrrr")
    gfs_df = ex_map.get("gfs")
    gefs_df = ex_map.get("gefs")
    provided_sources = {
        name for name, frame in (("hrrr", hrrr_df), ("gfs", gfs_df), ("gefs", gefs_df))
        if frame is not None and not frame.empty
    }

    daily = compute_daily_features(
        nbm_daily_df,
        hrrr_df=hrrr_df if "hrrr" in provided_sources else None,
        gfs_df=gfs_df if "gfs" in provided_sources else None,
        gefs_df=gefs_df if "gefs" in provided_sources else None,
        elev_df=resorts_df,
    )
    if "station_id" in resorts_df.columns:
        valid_ids = set(resorts_df["station_id"].astype(str))
    elif "resort_slug" in resorts_df.columns:
        valid_ids = set(resorts_df["resort_slug"].astype(str))
    else:
        valid_ids = set(resorts_df["slug"].astype(str))
    daily = daily[daily["station_id"].astype(str).isin(valid_ids)].copy()
    if daily.empty:
        return pd.DataFrame()

    grp_names = sorted(set(CLIMATE_GROUPS.values()))
    grp_id = {g: float(i) for i, g in enumerate(grp_names)}
    reg_names = sorted(CLIMATE_GROUPS.keys())
    reg_id = {r: float(i) for i, r in enumerate(reg_names)}

    from snowfall.v3.model_v3 import (
        _blend_preds,
        _predict_emos_group,
        _predict_hurdle_gbdt,
        _tail_ratio_shift,
    )

    window_parts = []
    for w in WINDOWS_DAYS:
        wdf = aggregate_window_features(
            daily,
            w,
            require_obs=False,
            include_site_current=False,
            include_split=False,
        )
        if wdf.empty:
            continue
        wdf["climate_group_id"] = wdf["climate_group"].map(grp_id).fillna(0.0)
        wdf["region_id"] = wdf["region"].map(reg_id).fillna(0.0)

        s3_p = apply_honest_range_table(s3_tables[w], wdf)
        s3_p["routed_model"] = "s3_eb_rel_k60"
        s3_p["fallback_reason"] = ""

        for rg in sorted(wdf["region"].astype(str).unique()):
            target_m = routing.get(rg, "s3_eb_rel_k60")
            if target_m == "s3_eb_rel_k60":
                continue
            rmask = (wdf["region"].astype(str) == rg).to_numpy()
            if not np.any(rmask):
                continue
            sub_all = wdf.loc[rmask].reset_index(drop=True)
            req_sources = _required_sources(target_m)
            reasons = _build_field_completeness_reasons(
                daily,
                sub_all,
                req_sources=req_sources,
                provided_sources=provided_sources,
                window_days=w,
            )
            r_indices = np.flatnonzero(rmask)
            ready_local = [i for i, rsn in enumerate(reasons) if rsn == ""]
            fallback_local = [i for i, rsn in enumerate(reasons) if rsn != ""]

            for li in fallback_local:
                gi = int(r_indices[li])
                s3_p.loc[gi, "routed_model"] = "s3_eb_rel_k60_fallback"
                s3_p.loc[gi, "fallback_reason"] = reasons[li]

            if not ready_local:
                continue

            sub_ok = sub_all.iloc[ready_local].reset_index(drop=True)
            global_ok = r_indices[ready_local]
            try:
                if target_m in ml_bundles and w in ml_bundles[target_m]:
                    b = ml_bundles[target_m][w]
                    mp = _predict_emos_group(b, sub_ok) if b.get("kind") == "emos_gefs" else _predict_hurdle_gbdt(b, sub_ok)
                elif target_m in ("h6_blend_tree_emos_s3", "h7_blend_tail_fix"):
                    p_h4 = _predict_hurdle_gbdt(ml_bundles["h4_nbm_hrrr_gfs_gefs"][w], sub_ok)
                    p_em = _predict_emos_group(ml_bundles["h5_emos_gefs"][w], sub_ok)
                    p_s3 = s3_p.iloc[global_ok].reset_index(drop=True)
                    mp = _blend_preds([p_h4, p_em, p_s3], [0.55, 0.20, 0.25])
                    if target_m == "h7_blend_tail_fix":
                        mp = _tail_ratio_shift(mp, sub_ok, thr=3.0 * math.sqrt(w), w_nbm=0.35)
                else:
                    raise KeyError(f"Unknown model {target_m}")

                for col in ("snow_in", "snow_p10_in", "snow_p50_in", "snow_p90_in"):
                    s3_p.loc[global_ok, col] = mp[col].to_numpy(dtype=np.float64)
                s3_p.loc[global_ok, "routed_model"] = target_m
                s3_p.loc[global_ok, "fallback_reason"] = ""
            except Exception as exc:
                logger.warning("ML prediction failed for region=%s w=%dd: %s", rg, w, exc)
                s3_p.loc[global_ok, "routed_model"] = "s3_eb_rel_k60_fallback"
                s3_p.loc[global_ok, "fallback_reason"] = f"ml_error:{type(exc).__name__}"

        window_parts.append(s3_p)

    if not window_parts:
        return pd.DataFrame()

    out = enforce_window_monotonicity(pd.concat(window_parts, ignore_index=True))
    viols = count_window_monotonicity_violations(out)
    if viols != 0:
        raise RuntimeError(f"predict_resorts_v3 monotonicity violation count={viols}")
    return out
