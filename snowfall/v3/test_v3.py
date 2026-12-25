"""Unit and invariant tests for snowfall v3 (Stages 2-5)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from snowfall.v3.honest_range import (
    CLIMATE_GROUPS,
    apply_honest_range_table,
    fit_honest_range_table,
)
from snowfall.v3.metrics_v3 import (
    assert_monotonic_windows,
    enforce_window_monotonicity,
    region_verdict,
    storm_block_skill_ci,
)
from snowfall.v3.splits_v3 import assign_split_column

V3_DIR = Path(__file__).resolve().parent


def test_no_machine_specific_paths_in_v3() -> None:
    """Rule 10: zero /Users/ian or machine-specific paths anywhere in snowfall/v3/."""
    bad = []
    for py in sorted(V3_DIR.glob("*.py")):
        if py.name == "test_v3.py":
            continue
        txt = py.read_text(encoding="utf-8")
        if "/Users/" in txt or "/home/" in txt:
            bad.append(py.name)
    assert not bad, f"Hardcoded user paths found in: {bad}"


def test_splits_v3_zero_leakage() -> None:
    """Rule 2: previously_used never in sealed_test; sealed_stations never in dev; WY2023 never in dev."""
    splits = {
        "sealed_winter_wy": 2023,
        "dev_winters": [2022, 2024, 2025, 2026],
        "previously_used_station_ids": ["USED1"],
        "sealed_station_ids": ["SEAL1"],
    }
    df = pd.DataFrame(
        {
            "station_id": ["USED1", "USED1", "DEV1", "DEV1", "SEAL1", "SEAL1"],
            "water_year": [2023, 2024, 2023, 2024, 2023, 2024],
        }
    )
    sp = assign_split_column(df, splits)
    assert list(sp) == ["excluded", "dev", "sealed_test", "dev", "sealed_test", "sealed_test"]


def test_honest_range_eb_shrinkage_and_monotonicity() -> None:
    """EB table shrinks sparse regions toward climate group and keeps totals monotonic."""
    rng = np.random.default_rng(7)
    rows = []
    for w in (1, 3, 7, 11):
        for i in range(120):
            reg = "wasatch" if i < 100 else "canadian_rockies"
            nbm = float(rng.exponential(2.0 * np.sqrt(w)))
            obs = max(0.0, nbm * 1.15 + rng.normal(0.0, 1.0 * np.sqrt(w)))
            rows.append(
                {
                    "station_id": f"S{i%6}",
                    "init_time_utc": pd.Timestamp("2024-01-01T12:00:00Z") + pd.Timedelta(days=i % 20),
                    "region": reg,
                    "climate_group": CLIMATE_GROUPS[reg],
                    "window_days": w,
                    "nbm_total_in": nbm,
                    "obs_total_in": obs,
                }
            )
    df = pd.DataFrame(rows)
    preds = []
    for w in (1, 3, 7, 11):
        sub = df[df["window_days"] == w]
        tbl = fit_honest_range_table(sub, window_days=w, mode="eb", shrink_k=60.0)
        assert "canadian_rockies" in tbl["borrowed_regions"]
        assert "wasatch" not in tbl["borrowed_regions"]
        preds.append(apply_honest_range_table(tbl, sub))
    full = enforce_window_monotonicity(pd.concat(preds, ignore_index=True))
    assert_monotonic_windows(full)


def test_storm_block_bootstrap_ci_detects_clear_win() -> None:
    """Bootstrap CI returns strictly positive interval when candidate clearly beats reference."""
    ve = pd.date_range("2023-01-01", periods=100, freq="D", tz="UTC")
    c_ref = np.full(100, 2.0)
    c_cand = np.full(100, 1.2)
    pt, lo, hi, nb = storm_block_skill_ci(c_cand, c_ref, pd.Series(ve), n_boot=500)
    assert nb >= 10
    assert pt == pytest.approx(0.4, abs=1e-6)
    assert lo > 0.35 and hi < 0.45


def test_region_verdict_rules() -> None:
    df_win = pd.DataFrame(
        {
            "n_pairs": [100, 100, 100, 100],
            "n_snow_days": [30, 40, 50, 60],
            "n_blocks": [10, 10, 10, 10],
            "ci_lo_vs_site_current": [0.05, 0.08, 0.12, 0.04],
            "ci_hi_vs_site_current": [0.20, 0.25, 0.28, 0.19],
        }
    )
    assert region_verdict(df_win, ref_name="site_current") == "better"
    assert region_verdict(df_win, ref_name="site_current", is_borrowed=True) == "not enough data"

    df_loss = df_win.copy()
    df_loss["ci_lo_vs_site_current"] = [-0.20, -0.15, -0.10, -0.02]
    df_loss["ci_hi_vs_site_current"] = [-0.05, -0.03, 0.04, 0.08]
    assert region_verdict(df_loss, ref_name="site_current") == "worse"

    df_tie = df_win.copy()
    df_tie["ci_lo_vs_site_current"] = [-0.05, -0.04, -0.06, -0.02]
    df_tie["ci_hi_vs_site_current"] = [0.08, 0.09, 0.07, 0.10]
    assert region_verdict(df_tie, ref_name="site_current") == "no clear difference"


def test_predict_resorts_v3_and_frozen_artifact(tmp_path: Path) -> None:
    """Verify frozen_model_v3 integrity, strict errors, fallback reasons, and UTC cycles."""
    import hashlib
    from snowfall.v3.freeze_v3 import FROZEN_V3_JOBLIB, FROZEN_V3_MANIFEST
    from snowfall.v3.inference_api import predict_resorts_v3

    if not FROZEN_V3_JOBLIB.exists() or not FROZEN_V3_MANIFEST.exists():
        pytest.skip("frozen_model_v3 artifact not present locally")

    # 1. Verify frozen v3 model file was NOT changed
    expected_sha = "a94a4dda87ed092df2a866bf39f8b54faeab802d995560b452be645e06abb756"
    manifest = json.loads(FROZEN_V3_MANIFEST.read_text(encoding="utf-8"))
    sha = hashlib.sha256(FROZEN_V3_JOBLIB.read_bytes()).hexdigest()
    assert sha == expected_sha
    assert sha == manifest["joblib_sha256"]
    assert manifest["routing"]["quebec"] == "s3_eb_rel_k60"
    assert manifest["routing"]["northern_rockies"] == "h6_blend_tree_emos_s3"
    assert manifest["routing"]["wasatch"] == "h4_nbm_hrrr_gfs_gefs"

    init = pd.Timestamp("2026-12-24T12:00:00Z")
    resorts_df = pd.DataFrame(
        [
            {"station_id": "r-ut", "region": "wasatch", "elevation_ft": 8500.0, "nbm_elev_ft": 7500.0, "hrrr_elev_ft": 7600.0, "gfs_elev_ft": 6800.0},
            {"station_id": "r-qc", "region": "quebec", "elevation_ft": 1800.0, "nbm_elev_ft": 1600.0, "hrrr_elev_ft": 1600.0, "gfs_elev_ft": 1400.0},
            {"station_id": "r-nr", "region": "northern_rockies", "elevation_ft": 7200.0, "nbm_elev_ft": 6400.0, "hrrr_elev_ft": 6500.0, "gfs_elev_ft": 5800.0},
        ]
    )

    def _make_daily(init_ts: pd.Timestamp) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
        nbm_r, hrrr_r, gfs_r, gefs_r = [], [], [], []
        for sid in ("r-ut", "r-qc", "r-nr"):
            for d in range(1, 12):
                lh = 24 * d
                nbm_r.append(
                    {
                        "station_id": sid, "init_time_utc": init_ts, "lead_hours": lh,
                        "snow_in": 1.5, "qpf_in": 0.15, "t2m_c": -4.0,
                        "slr": 11.0, "snow_level_ft": 6000.0, "gust_mph": 15.0,
                        "snow_p10_in": 0.8 if d <= 2 else np.nan,
                        "snow_p50_in": 1.5 if d <= 2 else np.nan,
                        "snow_p90_in": 2.4 if d <= 2 else np.nan,
                    }
                )
                if d <= 2:
                    hrrr_r.append(
                        {
                            "station_id": sid, "init_time_utc": init_ts, "lead_hours": lh,
                            "snow_in": 1.6, "qpf_in": 0.16, "weasd_in": 0.16,
                            "t2m_c": -4.5, "d2m_c": -6.0, "csnow": 0.9,
                        }
                    )
                gfs_r.append(
                    {
                        "station_id": sid, "init_time_utc": init_ts, "lead_hours": lh,
                        "snow_in": 1.4, "qpf_in": 0.14, "dweasd_in": 0.14,
                        "csnow": 0.8, "t2m_c": -3.5, "d2m_c": -5.5, "rh2m": 80.0,
                        "t850": 269.0, "t700": 259.0, "rh700": 75.0, "u700": 10.0, "v700": 5.0, "w700": -0.2,
                    }
                )
                if d <= 10:
                    gefs_r.append(
                        {
                            "station_id": sid, "init_time_utc": init_ts, "lead_hours": lh,
                            "gefs_avg_qpf_in": 0.13, "gefs_spr_qpf_in": 0.05,
                            "gefs_avg_snow10_in": 1.3, "gefs_spr_snow10_in": 0.5,
                            "gefs_avg_t2m_c": -4.0, "gefs_spr_t2m_c": 1.5,
                        }
                    )
        return pd.DataFrame(nbm_r), {
            "hrrr": pd.DataFrame(hrrr_r),
            "gfs": pd.DataFrame(gfs_r),
            "gefs": pd.DataFrame(gefs_r),
        }

    nbm_df, extra = _make_daily(init)

    # 2. Missing model file raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        predict_resorts_v3(nbm_df, resorts_df, model_path=tmp_path / "does_not_exist.joblib")

    # 3. Corrupt model file raises ValueError
    bad_file = tmp_path / "corrupt.joblib"
    bad_file.write_bytes(b"not a valid joblib archive")
    with pytest.raises(ValueError):
        predict_resorts_v3(nbm_df, resorts_df, model_path=bad_file)

    # 4. Missing extra_models falls back to Stage 3 and names missing sources
    out_nbm = predict_resorts_v3(nbm_df, resorts_df, model_path=FROZEN_V3_JOBLIB, extra_models=None)
    assert len(out_nbm) == 12
    assert_monotonic_windows(out_nbm)
    assert set(out_nbm[out_nbm["region"] == "quebec"]["routed_model"]) == {"s3_eb_rel_k60"}
    assert set(out_nbm[out_nbm["region"] == "quebec"]["fallback_reason"]) == {""}
    ut_nbm = out_nbm[out_nbm["region"] == "wasatch"]
    assert set(ut_nbm["routed_model"]) == {"s3_eb_rel_k60_fallback"}
    assert all("missing_sources:gefs,gfs,hrrr" in r for r in ut_nbm["fallback_reason"])

    # 5. Missing single source (gefs) -> Stage 3 fallback naming gefs
    out_no_gefs = predict_resorts_v3(
        nbm_df, resorts_df, model_path=FROZEN_V3_JOBLIB,
        extra_models={"hrrr": extra["hrrr"], "gfs": extra["gfs"]},
    )
    assert_monotonic_windows(out_no_gefs)
    ut_ng = out_no_gefs[out_no_gefs["region"] == "wasatch"]
    assert set(ut_ng["routed_model"]) == {"s3_eb_rel_k60_fallback"}
    assert all("missing_sources:gefs" in r for r in ut_ng["fallback_reason"])

    # 6. Missing single lead (gfs f168) -> 1d & 3d still ML, 7d & 11d fall back naming gfs fields
    gfs_partial = extra["gfs"][extra["gfs"]["lead_hours"] != 168].copy()
    out_part = predict_resorts_v3(
        nbm_df, resorts_df, model_path=FROZEN_V3_JOBLIB,
        extra_models={"hrrr": extra["hrrr"], "gfs": gfs_partial, "gefs": extra["gefs"]},
    )
    assert_monotonic_windows(out_part)
    ut_p = out_part[out_part["region"] == "wasatch"].set_index("window_days")
    assert ut_p.loc[1, "routed_model"] == "h4_nbm_hrrr_gfs_gefs"
    assert ut_p.loc[3, "routed_model"] == "h4_nbm_hrrr_gfs_gefs"
    assert ut_p.loc[7, "routed_model"] == "s3_eb_rel_k60_fallback"
    assert "missing_fields:" in ut_p.loc[7, "fallback_reason"]
    assert "gfs.gfs_snow_in(6/7)" in ut_p.loc[7, "fallback_reason"]
    assert ut_p.loc[11, "routed_model"] == "s3_eb_rel_k60_fallback"
    assert "missing_fields:" in ut_p.loc[11, "fallback_reason"]
    assert "gfs.gfs_snow_in(10/11)" in ut_p.loc[11, "fallback_reason"]

    # 7. Missing HRRR f048 -> 1d still ML, 3d/7d/11d fall back naming hrrr fields
    hrrr_partial = extra["hrrr"][extra["hrrr"]["lead_hours"] != 48].copy()
    out_hp = predict_resorts_v3(
        nbm_df, resorts_df, model_path=FROZEN_V3_JOBLIB,
        extra_models={"hrrr": hrrr_partial, "gfs": extra["gfs"], "gefs": extra["gefs"]},
    )
    assert_monotonic_windows(out_hp)
    ut_h = out_hp[out_hp["region"] == "wasatch"].set_index("window_days")
    assert ut_h.loc[1, "routed_model"] == "h4_nbm_hrrr_gfs_gefs"
    for ww in (3, 7, 11):
        assert ut_h.loc[ww, "routed_model"] == "s3_eb_rel_k60_fallback"
        assert "missing_fields:" in ut_h.loc[ww, "fallback_reason"]
        assert "hrrr.hrrr_snow_in(1/2)" in ut_h.loc[ww, "fallback_reason"]

    # 8. Missing GEFS f240 (leaving 9/10 leads) -> 1d/3d/7d still ML, 11d falls back naming gefs(9/10)
    gefs_partial = extra["gefs"][extra["gefs"]["lead_hours"] != 240].copy()
    out_gp = predict_resorts_v3(
        nbm_df, resorts_df, model_path=FROZEN_V3_JOBLIB,
        extra_models={"hrrr": extra["hrrr"], "gfs": extra["gfs"], "gefs": gefs_partial},
    )
    assert_monotonic_windows(out_gp)
    ut_g = out_gp[out_gp["region"] == "wasatch"].set_index("window_days")
    assert ut_g.loc[1, "routed_model"] == "h4_nbm_hrrr_gfs_gefs"
    assert ut_g.loc[3, "routed_model"] == "h4_nbm_hrrr_gfs_gefs"
    assert ut_g.loc[7, "routed_model"] == "h4_nbm_hrrr_gfs_gefs"
    assert ut_g.loc[11, "routed_model"] == "s3_eb_rel_k60_fallback"
    assert "gefs." in ut_g.loc[11, "fallback_reason"] and "(9/10)" in ut_g.loc[11, "fallback_reason"]

    # 9. Blank one used field at a time from EVERY source (nbm, hrrr, gfs, gefs) on a required day
    # (a) NBM: blank gust_mph on f024 for r-ut only -> all windows fall back naming nbm.nbm_gust_mph
    nbm_blank = nbm_df.copy()
    nbm_blank.loc[(nbm_blank["station_id"] == "r-ut") & (nbm_blank["lead_hours"] == 24), "gust_mph"] = np.nan
    out_nb = predict_resorts_v3(nbm_blank, resorts_df, model_path=FROZEN_V3_JOBLIB, extra_models=extra)
    assert_monotonic_windows(out_nb)
    ut_nb = out_nb[out_nb["region"] == "wasatch"].set_index("window_days")
    for ww in (1, 3, 7, 11):
        assert ut_nb.loc[ww, "routed_model"] == "s3_eb_rel_k60_fallback"
        assert "nbm.nbm_gust_mph" in ut_nb.loc[ww, "fallback_reason"]
    # r-nr (northern_rockies) unaffected!
    assert (out_nb[out_nb["region"] == "northern_rockies"]["routed_model"] == "h6_blend_tree_emos_s3").all()

    # (b) HRRR: blank d2m_c on f048 -> 1d still ML, 3d/7d/11d fall back naming hrrr.hrrr_d2m_c
    hrrr_blank = extra["hrrr"].copy()
    hrrr_blank.loc[(hrrr_blank["station_id"] == "r-ut") & (hrrr_blank["lead_hours"] == 48), "d2m_c"] = np.nan
    out_hb = predict_resorts_v3(
        nbm_df, resorts_df, model_path=FROZEN_V3_JOBLIB,
        extra_models={"hrrr": hrrr_blank, "gfs": extra["gfs"], "gefs": extra["gefs"]},
    )
    assert_monotonic_windows(out_hb)
    ut_hb = out_hb[out_hb["region"] == "wasatch"].set_index("window_days")
    assert ut_hb.loc[1, "routed_model"] == "h4_nbm_hrrr_gfs_gefs"
    for ww in (3, 7, 11):
        assert ut_hb.loc[ww, "routed_model"] == "s3_eb_rel_k60_fallback"
        assert "hrrr.hrrr_d2m_c(1/2)" in ut_hb.loc[ww, "fallback_reason"]

    # (c) GFS: blank rh700 on f120 -> 1d/3d still ML, 7d/11d fall back naming gfs.gfs_rh700
    gfs_blank = extra["gfs"].copy()
    gfs_blank.loc[(gfs_blank["station_id"] == "r-ut") & (gfs_blank["lead_hours"] == 120), "rh700"] = np.nan
    out_gb = predict_resorts_v3(
        nbm_df, resorts_df, model_path=FROZEN_V3_JOBLIB,
        extra_models={"hrrr": extra["hrrr"], "gfs": gfs_blank, "gefs": extra["gefs"]},
    )
    assert_monotonic_windows(out_gb)
    ut_gb = out_gb[out_gb["region"] == "wasatch"].set_index("window_days")
    assert ut_gb.loc[1, "routed_model"] == "h4_nbm_hrrr_gfs_gefs"
    assert ut_gb.loc[3, "routed_model"] == "h4_nbm_hrrr_gfs_gefs"
    assert ut_gb.loc[7, "routed_model"] == "s3_eb_rel_k60_fallback"
    assert "gfs.gfs_rh700(6/7)" in ut_gb.loc[7, "fallback_reason"]
    assert ut_gb.loc[11, "routed_model"] == "s3_eb_rel_k60_fallback"
    assert "gfs.gfs_rh700(10/11)" in ut_gb.loc[11, "fallback_reason"]

    # (c2) GFS dweasd_in: blank on f024 is allowed (0% in archive), blank on f048 triggers fallback
    gfs_dw = extra["gfs"].copy()
    gfs_dw.loc[(gfs_dw["station_id"] == "r-ut") & (gfs_dw["lead_hours"] == 24), "dweasd_in"] = np.nan
    gfs_dw.loc[(gfs_dw["station_id"] == "r-ut") & (gfs_dw["lead_hours"] == 48), "dweasd_in"] = np.nan
    out_dw = predict_resorts_v3(
        nbm_df, resorts_df, model_path=FROZEN_V3_JOBLIB,
        extra_models={"hrrr": extra["hrrr"], "gfs": gfs_dw, "gefs": extra["gefs"]},
    )
    ut_dw = out_dw[out_dw["region"] == "wasatch"].set_index("window_days")
    assert ut_dw.loc[1, "routed_model"] == "h4_nbm_hrrr_gfs_gefs"
    assert ut_dw.loc[3, "routed_model"] == "s3_eb_rel_k60_fallback"
    assert "gfs.gfs_dweasd_in(1/2)" in ut_dw.loc[3, "fallback_reason"]

    # (d) GEFS: blank gefs_spr_t2m_c on f168 -> 1d/3d still ML, 7d/11d fall back naming gefs.gefs_spr_t2m_c
    gefs_blank = extra["gefs"].copy()
    gefs_blank.loc[(gefs_blank["station_id"] == "r-ut") & (gefs_blank["lead_hours"] == 168), "gefs_spr_t2m_c"] = np.nan
    out_eb = predict_resorts_v3(
        nbm_df, resorts_df, model_path=FROZEN_V3_JOBLIB,
        extra_models={"hrrr": extra["hrrr"], "gfs": extra["gfs"], "gefs": gefs_blank},
    )
    assert_monotonic_windows(out_eb)
    ut_eb = out_eb[out_eb["region"] == "wasatch"].set_index("window_days")
    assert ut_eb.loc[1, "routed_model"] == "h4_nbm_hrrr_gfs_gefs"
    assert ut_eb.loc[3, "routed_model"] == "h4_nbm_hrrr_gfs_gefs"
    assert ut_eb.loc[7, "routed_model"] == "s3_eb_rel_k60_fallback"
    assert "gefs.gefs_spr_t2m_c(6/7)" in ut_eb.loc[7, "fallback_reason"]
    assert ut_eb.loc[11, "routed_model"] == "s3_eb_rel_k60_fallback"
    assert "gefs.gefs_spr_t2m_c(9/10)" in ut_eb.loc[11, "fallback_reason"]


@pytest.mark.parametrize("init_hour", [0, 6, 12, 18])
def test_predict_resorts_v3_utc_cycles(init_hour: int) -> None:
    """Verify predict_resorts_v3 works identically on 00, 06, 12, and 18 UTC runs."""
    from snowfall.v3.freeze_v3 import FROZEN_V3_JOBLIB
    from snowfall.v3.inference_api import predict_resorts_v3

    if not FROZEN_V3_JOBLIB.exists():
        pytest.skip("frozen_model_v3 artifact not present locally")

    init_ts = pd.Timestamp(f"2026-12-24T{init_hour:02d}:00:00Z")
    resorts_df = pd.DataFrame(
        [
            {"station_id": "ut1", "region": "wasatch", "elevation_ft": 8700.0, "nbm_elev_ft": 7800.0, "hrrr_elev_ft": 7900.0, "gfs_elev_ft": 7000.0},
            {"station_id": "vt1", "region": "green_mountains", "elevation_ft": 2600.0, "nbm_elev_ft": 2100.0, "hrrr_elev_ft": 2200.0, "gfs_elev_ft": 1800.0},
            {"station_id": "nr1", "region": "northern_rockies", "elevation_ft": 7200.0, "nbm_elev_ft": 6400.0, "hrrr_elev_ft": 6500.0, "gfs_elev_ft": 5800.0},
            {"station_id": "qc1", "region": "quebec", "elevation_ft": 1800.0, "nbm_elev_ft": 1600.0, "hrrr_elev_ft": 1600.0, "gfs_elev_ft": 1400.0},
        ]
    )
    nbm_r, hrrr_r, gfs_r, gefs_r = [], [], [], []
    for sid in resorts_df["station_id"]:
        for d in range(1, 12):
            lh = 24 * d
            nbm_r.append(
                {
                    "station_id": sid, "init_time_utc": init_ts, "lead_hours": lh,
                    "snow_in": 1.2, "qpf_in": 0.12, "t2m_c": -3.5,
                    "slr": 11.0, "snow_level_ft": 5500.0, "gust_mph": 16.0,
                    "snow_p10_in": 0.5 if d <= 2 else np.nan,
                    "snow_p50_in": 1.2 if d <= 2 else np.nan,
                    "snow_p90_in": 2.0 if d <= 2 else np.nan,
                }
            )
            if d <= 2:
                hrrr_r.append(
                    {
                        "station_id": sid, "init_time_utc": init_ts, "lead_hours": lh,
                        "snow_in": 1.4, "qpf_in": 0.14, "weasd_in": 0.14,
                        "t2m_c": -4.0, "d2m_c": -5.5, "csnow": 0.9,
                    }
                )
            gfs_r.append(
                {
                    "station_id": sid, "init_time_utc": init_ts, "lead_hours": lh,
                    "snow_in": 1.3, "qpf_in": 0.13, "dweasd_in": 0.13,
                    "csnow": 0.85, "t2m_c": -3.0, "d2m_c": -5.0, "rh2m": 78.0,
                    "t850": 269.5, "t700": 259.5, "rh700": 72.0, "u700": 9.0, "v700": 4.0, "w700": -0.15,
                }
            )
            gefs_r.append(
                {
                    "station_id": sid, "init_time_utc": init_ts, "lead_hours": lh,
                    "gefs_avg_qpf_in": 0.12, "gefs_spr_qpf_in": 0.04,
                    "gefs_avg_snow10_in": 1.2, "gefs_spr_snow10_in": 0.4,
                    "gefs_avg_t2m_c": -3.5, "gefs_spr_t2m_c": 1.3,
                }
            )
    out = predict_resorts_v3(
        pd.DataFrame(nbm_r),
        resorts_df,
        model_path=FROZEN_V3_JOBLIB,
        extra_models={"hrrr": pd.DataFrame(hrrr_r), "gfs": pd.DataFrame(gfs_r), "gefs": pd.DataFrame(gefs_r)},
    )
    assert len(out) == 16
    assert (pd.to_datetime(out["init_time_utc"], utc=True) == init_ts).all()
    assert_monotonic_windows(out)
    assert (out["fallback_reason"] == "").all()
    assert set(out[out["region"] == "wasatch"]["routed_model"]) == {"h4_nbm_hrrr_gfs_gefs"}
    assert set(out[out["region"] == "northern_rockies"]["routed_model"]) == {"h6_blend_tree_emos_s3"}
    assert set(out[out["region"] == "quebec"]["routed_model"]) == {"s3_eb_rel_k60"}


def test_inference_matches_training_pipeline_exactly() -> None:
    """Verify predict_resorts_v3 matches training features_v3 + model_v3 on real cached data."""
    import joblib
    from snowfall.v3.features_v3 import build_stage4_daily, build_stage4_windows
    from snowfall.v3.freeze_v3 import FROZEN_V3_JOBLIB
    from snowfall.v3.honest_range import apply_honest_range_table
    from snowfall.v3.inference_api import predict_resorts_v3
    from snowfall.v3.metrics_v3 import enforce_window_monotonicity
    from snowfall.v3.model_v3 import _add_cat_ids, _blend_preds, _predict_emos_group, _predict_hurdle_gbdt
    from snowfall.v3.paths import V3_DATA_DIR

    nbm_path = V3_DATA_DIR / "nbm_daily_15r.parquet"
    if not FROZEN_V3_JOBLIB.exists() or not nbm_path.exists():
        pytest.skip("v3 cached training data or frozen model not present locally")

    # Pick an actual complete WY2025 12Z cycle present in all 4 cached sources for 3 stations (h4, h6, s3)
    st_df = pd.read_parquet(V3_DATA_DIR / "stations_15r.parquet")
    ge_df = pd.read_parquet(V3_DATA_DIR / "grid_elev_15r.parquet")
    nbm_all = pd.read_parquet(nbm_path)
    nbm_all["init_time_utc"] = pd.to_datetime(nbm_all["init_time_utc"], utc=True)
    hrrr_all = pd.read_parquet(V3_DATA_DIR / "hrrr_daily_15r.parquet")
    hrrr_all["init_time_utc"] = pd.to_datetime(hrrr_all["init_time_utc"], utc=True)
    gfs_all = pd.read_parquet(V3_DATA_DIR / "gfs_daily_15r.parquet")
    gfs_all["init_time_utc"] = pd.to_datetime(gfs_all["init_time_utc"], utc=True)
    gefs_all = pd.read_parquet(V3_DATA_DIR / "gefs_daily_15r.parquet")
    gefs_all["init_time_utc"] = pd.to_datetime(gefs_all["init_time_utc"], utc=True)

    wy25_inits = sorted(
        set(nbm_all[nbm_all["init_time_utc"] >= "2025-01-01T00:00:00Z"]["init_time_utc"])
        & set(hrrr_all["init_time_utc"])
        & set(gfs_all["init_time_utc"])
        & set(gefs_all["init_time_utc"])
    )
    assert wy25_inits, "No common WY2025 init_time_utc across nbm/hrrr/gfs/gefs"
    target_init = wy25_inits[0]

    # Pick morning-reporting (non-CAN, non-USW) stations with valid obs on target_init
    daily_tr_full = build_stage4_daily()
    dt_cy = daily_tr_full[daily_tr_full["init_time_utc"] == target_init]
    sample_ids = []
    for rg in ("wasatch", "northern_rockies", "quebec"):
        cands = dt_cy[dt_cy["region"] == rg].groupby("station_id")["lead_hours"].nunique()
        full_cands = cands[cands == 11].index.tolist()
        assert full_cands, f"No 11-lead station for {rg} at {target_init}"
        sample_ids.append(str(full_cands[0]))

    resorts_sub = st_df[st_df["station_id"].isin(sample_ids)][["station_id", "region", "elevation_ft"]].merge(
        ge_df[["station_id", "nbm_elev_ft", "hrrr_elev_ft", "gfs_elev_ft"]], on="station_id", how="left"
    )

    nbm_s = nbm_all[(nbm_all["init_time_utc"] == target_init) & (nbm_all["station_id"].isin(sample_ids))].copy()
    hrrr_s = hrrr_all[(hrrr_all["init_time_utc"] == target_init) & (hrrr_all["station_id"].isin(sample_ids))].copy()
    gfs_s = gfs_all[(gfs_all["init_time_utc"] == target_init) & (gfs_all["station_id"].isin(sample_ids))].copy()
    gefs_s = gefs_all[(gefs_all["init_time_utc"] == target_init) & (gefs_all["station_id"].isin(sample_ids))].copy()

    # Inference path
    out_inf = predict_resorts_v3(
        nbm_s,
        resorts_sub,
        model_path=FROZEN_V3_JOBLIB,
        extra_models={"hrrr": hrrr_s, "gfs": gfs_s, "gefs": gefs_s},
    ).sort_values(["station_id", "window_days"]).reset_index(drop=True)
    assert len(out_inf) == 12
    assert (out_inf["fallback_reason"] == "").all()

    # Training pipeline path
    payload = joblib.load(FROZEN_V3_JOBLIB)
    daily_tr = dt_cy[dt_cy["station_id"].isin(sample_ids)].copy()
    parts = []
    for w in (1, 3, 7, 11):
        wd = _add_cat_ids(build_stage4_windows(daily_tr, w))
        s3_p = apply_honest_range_table(payload["s3_tables"][w], wd)
        v3_p = s3_p.copy()
        for rg in wd["region"].unique():
            tgt = payload["routing"][rg]
            if tgt == "s3_eb_rel_k60":
                continue
            m = (wd["region"] == rg).to_numpy()
            sub = wd.loc[m].reset_index(drop=True)
            if tgt == "h4_nbm_hrrr_gfs_gefs":
                mp = _predict_hurdle_gbdt(payload["ml_bundles"][tgt][w], sub)
            else:
                p_h4 = _predict_hurdle_gbdt(payload["ml_bundles"]["h4_nbm_hrrr_gfs_gefs"][w], sub)
                p_em = _predict_emos_group(payload["ml_bundles"]["h5_emos_gefs"][w], sub)
                mp = _blend_preds([p_h4, p_em, s3_p.loc[m].reset_index(drop=True)], [0.55, 0.20, 0.25])
            for col in ("snow_in", "snow_p10_in", "snow_p50_in", "snow_p90_in"):
                v3_p.loc[m, col] = mp[col].to_numpy(dtype=np.float64)
        parts.append(v3_p)
    out_tr = enforce_window_monotonicity(pd.concat(parts, ignore_index=True)).sort_values(["station_id", "window_days"]).reset_index(drop=True)

    for col in ("snow_in", "snow_p10_in", "snow_p50_in", "snow_p90_in"):
        np.testing.assert_allclose(out_inf[col].to_numpy(), out_tr[col].to_numpy(), rtol=1e-6, atol=1e-6)


def test_hurdle_cqr_5q_monotonic_and_calibrated() -> None:
    """Verify packaged 5-quantile hurdle + scaled CQR API outputs ordered, monotonic bands."""
    from snowfall.v3.range_precision.exp_multimodel import assert_monotonic_5q
    from snowfall.v3.range_precision.hurdle_cqr_model import (
        fit_hurdle_cqr_5q,
        predict_hurdle_cqr_5q,
    )

    rng = np.random.default_rng(123)
    feats = ["nbm_total_in", "gefs_rel_spr", "abs_nbm_gfs_diff", "freezing_frac"]
    window_dfs: dict[int, pd.DataFrame] = {}
    bundles: dict[int, dict[str, object]] = {}

    for w in (1, 3, 7, 11):
        rows = []
        for wy in (2024, 2025):
            for i in range(40):
                nbm = float(rng.exponential(1.2 * np.sqrt(w)))
                gspr = float(rng.uniform(0.1, 0.8))
                diff = float(rng.exponential(0.3 * np.sqrt(w)))
                fzx = float(rng.uniform(0.0, 1.0))
                noise = float(rng.normal(0.0, (0.3 + gspr) * np.sqrt(w)))
                obs = max(0.0, nbm + noise) if rng.random() > 0.25 else 0.0
                rows.append(
                    {
                        "station_id": f"S{i % 8}",
                        "init_time_utc": pd.Timestamp(f"{wy}-01-15T12:00:00Z") + pd.Timedelta(days=i // 8),
                        "region": "wasatch",
                        "climate_group": "intermountain",
                        "water_year": wy,
                        "nbm_total_in": nbm,
                        "gefs_rel_spr": gspr,
                        "abs_nbm_gfs_diff": diff,
                        "freezing_frac": fzx,
                        "obs_total_in": obs,
                    }
                )
        df_w = pd.DataFrame(rows)
        window_dfs[w] = df_w
        bundles[w] = fit_hurdle_cqr_5q(df_w, feats, window_days=w, max_iter_clf=30, max_iter_reg=30)

    out = predict_hurdle_cqr_5q(bundles, window_dfs)
    for col in ("snow_p10_in", "snow_p25_in", "snow_p50_in", "snow_p75_in", "snow_p90_in", "snow_in"):
        assert col in out.columns
    assert len(out) == sum(len(d) for d in window_dfs.values())
    assert_monotonic_5q(out)



