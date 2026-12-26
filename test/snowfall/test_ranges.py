"""The low and high ends of the forecast."""

import numpy as np
import pytest

from snowfall.conus.ranges import (
    MEDIAN_REGIONS,
    cumulative_range,
    exceedance_prob_from_quantiles,
    main_share,
    range_quantiles,
    region_weights,
)
from snowfall.nationwide import NAResort

LEADS = [6, 24, 48, 72, 120, 168, 264]


def _resort(region: str, lat: float, lon: float) -> NAResort:
    return NAResort(region, region, "XX", "other", region, lat, lon, 1000, 2000, 3000)


RESORTS = [_resort("green_mountains", 44.5, -72.8), _resort("sierra_california", 38.9, -120.0)]


def test_range_holds_the_shown_total_and_never_falls() -> None:
    rng = np.random.default_rng(1)
    main = np.cumsum(rng.gamma(0.4, 3.0, (len(LEADS), 400)), axis=0)
    shown = main * rng.uniform(0.1, 1.2, 400)
    weights = region_weights(rng.uniform(30, 55, 400), rng.uniform(-125, -70, 400), RESORTS)
    low, high = cumulative_range(LEADS, main, shown, weights)
    assert (low >= 0).all() and (low <= shown + 1e-4).all() and (high >= shown - 1e-4).all()
    assert (np.diff(low, axis=0) >= 0).all() and (np.diff(high, axis=0) >= 0).all()


def test_a_dry_forecast_has_no_range() -> None:
    zero = np.zeros((len(LEADS), 1))
    low, high = cumulative_range(LEADS, zero, zero, region_weights([44.5], [-72.8], RESORTS))
    assert not low.any() and not high.any()


def test_range_changes_smoothly_with_size_and_place() -> None:
    inches = np.linspace(0.0, 40.0, 4001)[None, :]
    weights = np.repeat(region_weights([44.5], [-72.8], RESORTS), 4001, axis=0)
    for lead in (24, 168):
        low, high = cumulative_range([lead], inches, inches, weights)
        # Steepest at the first hundredths of an inch, where the high end lifts off zero.
        assert np.abs(np.diff(low[0])).max() < 0.05 and np.abs(np.diff(high[0])).max() < 0.2
    lons = np.linspace(-125.0, -70.0, 2000)
    ten = np.full((1, 2000), 10.0)
    _, high = cumulative_range([72], ten, ten, region_weights(np.full(2000, 42.0), lons, RESORTS))
    assert np.abs(np.diff(high[0])).max() < 0.1


def test_regions_use_their_own_errors_and_far_places_use_all() -> None:
    weights = region_weights([44.5, 38.9, 27.0], [-72.8, -120.0, -81.0], RESORTS)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    assert weights[0].max() > 0.9 and weights[1].max() > 0.9
    assert weights[0].argmax() != weights[1].argmax()
    assert weights[2, -1] > 0.99


def test_expected_snow_uses_the_main_number_only_where_it_did_better() -> None:
    assert "sierra_california" in MEDIAN_REGIONS and "green_mountains" not in MEDIAN_REGIONS
    vermont, sierra, florida = main_share(region_weights([44.5, 38.9, 27.0], [-72.8, -120.0, -81.0], RESORTS))
    assert vermont > 0.99 and florida > 0.99
    assert sierra < 0.05
    # No seam between regions.
    lons = np.linspace(-125.0, -70.0, 2000)
    assert np.abs(np.diff(main_share(region_weights(np.full(2000, 42.0), lons, RESORTS)))).max() < 0.05


def test_unknown_region_is_an_error() -> None:
    with pytest.raises(ValueError, match="No range"):
        region_weights([40.0], [-100.0], [_resort("atlantis", 40.0, -100.0)])


def test_range_table_is_50pct_and_tighter_on_big_storms() -> None:
    import json

    from snowfall.conus.ranges import TABLE_PATH

    raw = json.loads(TABLE_PATH.read_text(encoding="utf-8"))
    assert raw["quantile_levels"] == [0.25, 0.75]
    assert raw["coverage_pct"] == 50

    pnw = [_resort("pacific_northwest", 47.4, -121.4)]
    weights = region_weights([47.4], [-121.4], pnw)
    total = np.array([[39.0]])
    low, high = cumulative_range([264], total, total, weights)
    width = float(high[0, 0] - low[0, 0])
    assert 0.0 <= float(low[0, 0]) <= 39.0 <= float(high[0, 0])
    assert width < 24.0, f"Expected 50% range width < 24\" on 39\" 11d forecast, got {width:.2f}\""


def test_exceedance_prob_matches_quantiles_and_collapsed_bounds() -> None:
    assert range_quantiles() == (0.25, 0.75)

    for qs in ((0.25, 0.75), (0.10, 0.90)):
        q_lo, q_hi = qs
        assert exceedance_prob_from_quantiles(2.0, 5.0, 10.0, 2.0, quantiles=qs) == pytest.approx(1.0 - q_lo, abs=1e-6)
        assert exceedance_prob_from_quantiles(2.0, 5.0, 10.0, 5.0, quantiles=qs) == pytest.approx(0.5, abs=1e-6)
        assert exceedance_prob_from_quantiles(2.0, 5.0, 10.0, 10.0, quantiles=qs) == pytest.approx(1.0 - q_hi, abs=1e-6)

    # Light dusting must not get a flat 10% tail probability for 6".
    assert exceedance_prob_from_quantiles(0.0, 0.2, 0.6, 6.0, quantiles=(0.25, 0.75)) < 0.001
    assert exceedance_prob_from_quantiles(0.0, 0.2, 0.6, 6.0, quantiles=(0.10, 0.90)) < 0.001

    # Collapsed upper bounds (high == mid > low) fit a single normal through (low, q_lo) and (high, q_hi).
    assert exceedance_prob_from_quantiles(6.63, 23.89, 23.89, 6.63, quantiles=(0.25, 0.75)) == pytest.approx(0.75, abs=1e-6)
    assert exceedance_prob_from_quantiles(6.63, 23.89, 23.89, 23.89, quantiles=(0.25, 0.75)) == pytest.approx(0.25, abs=1e-6)
    assert exceedance_prob_from_quantiles(6.63, 23.89, 23.89, 6.0, quantiles=(0.25, 0.75)) == pytest.approx(0.765, abs=0.005)
    assert exceedance_prob_from_quantiles(1.30, 5.54, 5.54, 6.0, quantiles=(0.25, 0.75)) == pytest.approx(0.206, abs=0.005)
    assert exceedance_prob_from_quantiles(1.30, 5.54, 5.54 + 5e-7, 6.0, quantiles=(0.25, 0.75)) == pytest.approx(0.206, abs=0.005)
    assert exceedance_prob_from_quantiles(12.10, 32.36, 32.36 + 1e-6, 6.0, quantiles=(0.25, 0.75)) == pytest.approx(0.860, abs=0.005)

    # Degenerate zero triplet.
    assert exceedance_prob_from_quantiles(0.0, 0.0, 0.0, 6.0, quantiles=(0.25, 0.75)) == 0.0
