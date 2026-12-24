"""Stage 2: Compare NBM v4.0, v4.1, v4.2, and v4.3 error statistics before mixing."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from snowfall.v3.paths import REPORTS_DIR, V3_DATA_DIR, ensure_dirs
from snowfall.v3.splits_v3 import assign_split_column, build_splits_v3


def build_aligned_daily_nbm() -> pd.DataFrame:
    """Join NBM 12Z daily forecasts to GHCN/ECCC daily truth (reporting-hour aligned)."""
    nbm = pd.read_parquet(V3_DATA_DIR / "nbm_daily_15r.parquet")
    truth = pd.read_parquet(V3_DATA_DIR / "truth_daily_15r.parquet")
    stations = pd.read_parquet(V3_DATA_DIR / "stations_15r.parquet")
    elev = pd.read_parquet(V3_DATA_DIR / "nbm_elev_15r.parquet")

    nbm["init_time_utc"] = pd.to_datetime(nbm["init_time_utc"], utc=True)
    nbm["valid_end_utc"] = pd.to_datetime(nbm["valid_end_utc"], utc=True)
    truth["valid_end_utc"] = pd.to_datetime(truth["valid_end_utc"], utc=True)

    # Physical reporting-hour alignment by published network contract (zero peeking):
    # - US1* / CA1* (CoCoRaHS) & USC* (COOP morning): ending ~07:00 local on D -> valid_end = D 12Z (+0d).
    # - USW* (WBAN midnight-to-midnight, obs_hour_local >= 22.0): 00:00-24:00 local (05Z/06Z D..D+1)
    #   stamped on D overlaps 18-19h of 12Z D..12Z D+1 -> valid_end = (D + 1) 12Z (+1d).
    # - CAN* (ECCC climatological day): 06:00Z D..06:00Z D+1 stamped on D overlaps 18h of
    #   12Z D..12Z D+1 -> valid_end = (D + 1) 12Z (+1d). Verified on dev WY24-26:
    #   CAN* r jumps 0.235 -> 0.746 (MAE 0.675" -> 0.396"); CA1* stays +0d (r=0.758 vs 0.391).
    midnight_ids = set(stations.loc[stations["obs_hour_local"] >= 22.0, "station_id"].astype(str))
    is_shift_1d = truth["station_id"].astype(str).isin(midnight_ids) | truth["station_id"].astype(str).str.startswith("CAN")
    truth.loc[is_shift_1d, "valid_end_utc"] = truth.loc[is_shift_1d, "valid_end_utc"] + pd.Timedelta(days=1)

    st_meta = stations[["station_id", "elevation_ft", "offset_vs_12z_h", "obs_hour_local", "previously_used"]].merge(
        elev[["station_id", "nbm_elev_ft"]], on="station_id", how="left"
    )

    df = nbm.rename(
        columns={
            "snow_in": "nbm_snow_in",
            "snow_p10_in": "nbm_p10_in",
            "snow_p50_in": "nbm_p50_in",
            "snow_p90_in": "nbm_p90_in",
            "qpf_in": "nbm_qpf_in",
            "t2m_c": "nbm_t2m_c",
            "slr": "nbm_slr",
            "snow_level_ft": "nbm_snow_level_ft",
            "gust_mph": "nbm_gust_mph",
        }
    ).drop(columns=["source"], errors="ignore")

    df = df.merge(
        truth[["station_id", "valid_end_utc", "obs_snow_in", "water_year"]],
        on=["station_id", "valid_end_utc"],
        how="inner",
    )
    df = df.merge(st_meta, on="station_id", how="left")
    df["dz_nbm_ft"] = df["elevation_ft"] - df["nbm_elev_ft"]
    df["nbm_snow_in"] = pd.to_numeric(df["nbm_snow_in"], errors="coerce")
    df = df[df["nbm_snow_in"].notna() & df["obs_snow_in"].notna()].copy()
    return df.reset_index(drop=True)


def run_version_check() -> pd.DataFrame:
    """Compare NBM v4.0/v4.1/v4.2/v4.3 24h error distribution across WY2022-WY2026."""
    ensure_dirs()
    df = build_aligned_daily_nbm()
    df["err"] = df["obs_snow_in"] - df["nbm_snow_in"]
    df["abs_err"] = np.abs(df["err"])
    df["is_wet_obs"] = df["obs_snow_in"] >= 1.0

    rows = []
    for (ver, lead_grp), grp in df.assign(
        lead_grp=np.where(df["lead_hours"] <= 72, "d1-3", np.where(df["lead_hours"] <= 168, "d4-7", "d8-11"))
    ).groupby(["nbm_version", "lead_grp"], sort=True):
        sd = grp[grp["is_wet_obs"]]
        has_sl = float(grp["nbm_snow_level_ft"].notna().mean())
        has_p50 = float(grp["nbm_p50_in"].notna().mean()) if "nbm_p50_in" in grp else 0.0
        rows.append(
            {
                "nbm_version": ver,
                "lead_grp": lead_grp,
                "n_pairs": int(len(grp)),
                "mae_in": round(float(grp["abs_err"].mean()), 4),
                "bias_obs_minus_nbm": round(float(grp["err"].mean()), 4),
                "sd_bias_in": round(float(sd["err"].mean()), 4) if len(sd) else None,
                "q10_err": round(float(np.quantile(grp["err"], 0.10)), 3),
                "q90_err": round(float(np.quantile(grp["err"], 0.90)), 3),
                "frac_snowlvl": round(has_sl, 3),
                "frac_p50_native": round(has_p50, 3),
                "mean_obs_in": round(float(grp["obs_snow_in"].mean()), 3),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS_DIR / "nbm_version_check.csv", index=False)
    print("\n=== NBM VERSION COMPARABILITY CHECK (v4.0 vs v4.1 vs v4.2 vs v4.3) ===", flush=True)
    print(out.to_string(index=False), flush=True)

    # Check whether evening/midnight stations show a shift benefit (diagnostic ONLY on WY2024-2026)
    dev_sub = df[df["water_year"].isin([2024, 2025, 2026]) & (df["lead_hours"] == 24)].copy()
    if not dev_sub.empty:
        truth = pd.read_parquet(V3_DATA_DIR / "truth_daily_15r.parquet")
        truth["valid_end_utc"] = pd.to_datetime(truth["valid_end_utc"], utc=True)
        eve = dev_sub[dev_sub["offset_vs_12z_h"].abs() >= 6.0].copy()
        if not eve.empty:
            print("\n=== REPORTING HOUR CHECK (dev WY24-26, |offset_vs_12z_h| >= 6h, f024) ===", flush=True)
            t_prev = truth[["station_id", "valid_end_utc", "obs_snow_in"]].copy()
            t_prev["valid_end_utc"] = t_prev["valid_end_utc"] - pd.Timedelta(days=1)
            t_prev = t_prev.rename(columns={"obs_snow_in": "obs_next_day"})
            t_lag = truth[["station_id", "valid_end_utc", "obs_snow_in"]].copy()
            t_lag["valid_end_utc"] = t_lag["valid_end_utc"] + pd.Timedelta(days=1)
            t_lag = t_lag.rename(columns={"obs_snow_in": "obs_prev_day"})
            eve = eve.merge(t_prev, on=["station_id", "valid_end_utc"], how="left").merge(
                t_lag, on=["station_id", "valid_end_utc"], how="left"
            )
            for sid, g in eve.groupby("station_id"):
                g2 = g.dropna(subset=["obs_snow_in", "obs_prev_day", "obs_next_day"])
                if len(g2) < 20:
                    continue
                c0 = float(np.corrcoef(g2["nbm_snow_in"], g2["obs_snow_in"])[0, 1]) if g2["obs_snow_in"].std() > 0 else np.nan
                cm = float(np.corrcoef(g2["nbm_snow_in"], g2["obs_prev_day"])[0, 1]) if g2["obs_prev_day"].std() > 0 else np.nan
                cp = float(np.corrcoef(g2["nbm_snow_in"], g2["obs_next_day"])[0, 1]) if g2["obs_next_day"].std() > 0 else np.nan
                print(
                    f"  {sid} (off={g2['offset_vs_12z_h'].iloc[0]:+.1f}h, n={len(g2)}): "
                    f"r(D-1)={cm:.3f}  r(D)={c0:.3f}  r(D+1)={cp:.3f}",
                    flush=True,
                )

    return out


if __name__ == "__main__":
    run_version_check()
