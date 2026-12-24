"""Forecast coordinates, liquid-only correction and temporal calibration boundaries."""

import numpy as np
import pandas as pd
import pytest

from snowfall.ensemble.calibrate import (
    EMOSCalibrator,
    apply_live_calibration,
    fit_stitched_oos,
)
from snowfall.ml.models import SnowfallMLBundle
from snowfall.ml.qpf import QpfBiasModel


def test_hurdle_priors_and_predictions_ignore_held_out_liquid() -> None:
    df = pd.DataFrame({
        "station_id": ["a", "b", "a", "b"] * 12 + ["c"] * 3,
        "tp_mm": [0., 0., 5., 60.] * 12 + [0., 0., 1000.],
        "upslope_700_mps": [-2., 4., 4., 4.] * 12 + [-2., 4., 4.],
        "precip_measured_mm": [0., 4., 8., 100.] * 12 + [0., 5., 900.],
    })
    held = df.station_id == "c"
    first = QpfBiasModel().fit(df.loc[~held])
    df.loc[held, "precip_measured_mm"] = 1e6
    df["orographic_prior"] = df.precip_measured_mm.mean()
    second = QpfBiasModel().fit(df.loc[~held])
    assert first.priors == second.priors and first.priors["a"] < first.priors["b"]
    assert (second.apply_priors(df.loc[held]).orographic_prior == 1.).all()
    pred = first.predict_quantiles(df.loc[held])
    pd.testing.assert_frame_equal(pred, second.predict_quantiles(df.loc[held]))
    amounts = pred.filter(like="qpf_").to_numpy()
    assert np.isfinite(amounts).all() and (amounts >= 0).all()
    assert (np.diff(amounts, axis=1) >= 0).all() and amounts[1, 2] > 0
    with pytest.raises(ValueError, match="precip_measured_mm"):
        QpfBiasModel().fit(df.rename(columns={"precip_measured_mm": "delta_depth_mm"}))


def test_distinct_leads_survive_same_valid_end() -> None:
    valid = pd.Timestamp("2025-01-10", tz="UTC")
    df = pd.DataFrame({"obs_time_utc": valid, "station_id": "a", "region": "wasatch",
                       "tp_mm": [1., 2.], "lead_hours": [6, 48]})
    df["init_time_utc"] = valid - pd.to_timedelta(df.lead_hours, unit="h")
    forecasts = SnowfallMLBundle(feature_columns=("tp_mm",)).predict_ensemble(df, n_members=3)
    assert forecasts.groupby(["init_time_utc", "lead_hours"]).size().to_dict() == {
        (row.init_time_utc, row.lead_hours): 3 for row in df.itertuples()
    }


def test_reject_daily_artifacts_without_changing_snow() -> None:
    df = pd.DataFrame({"accum_hours": [6], "lead_hours": [12], "snowfall_mm": [7.]})
    for kwargs in ({"ml_bundle": SnowfallMLBundle()}, {"emos": EMOSCalibrator(accum_hours=24)}):
        result, status = apply_live_calibration(df, **kwargs)
        assert status["calibrated"] is False and "accum_hours" in status["reason"]
        pd.testing.assert_frame_equal(result, df)


def test_emos_fits_only_completed_windows_by_lead() -> None:
    cutoff = pd.Timestamp("2025-01-15", tz="UTC")
    df = pd.DataFrame([
        {"init_time_utc": init, "valid_end_utc": init + pd.Timedelta(hours=lead),
         "lead_hours": lead, "member_id": member, "accum_hours": 6,
         "snowfall_mm": 5. + member, "qsf_mm": lead}
        for init in pd.date_range("2025-01-01", periods=18, tz="UTC")
        for lead in (6, 30) for member in range(3)
    ])
    models, predictions = fit_stitched_oos(df, train_cutoff_utc=cutoff.isoformat())
    df.loc[df.valid_end_utc > cutoff, "qsf_mm"] = 1e6
    again, _ = fit_stitched_oos(df, train_cutoff_utc=cutoff.isoformat())
    assert models == again and len(models) == 2
    assert (predictions.init_time_utc > cutoff).all()
    means = predictions.groupby("lead_hours").snowfall_mm.mean()
    assert means[30] > means[6]
