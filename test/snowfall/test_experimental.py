"""The experimental map: v3 in its regions, the normal forecast elsewhere, and no edges between."""

import numpy as np

from snowfall.conus.ranges import _table
from snowfall.v3 import experimental as xp

LEADS = [6, 24, 48, 72, 120, 168, 264]


def test_shares_are_exactly_zero_away_from_the_regions_and_have_no_steps() -> None:
    regions = _table()[0]
    weights = np.zeros((1001, len(regions) + 1))
    t = np.linspace(0.0, 1.0, 1001)
    weights[:, regions.index("colorado_rockies")] = t
    weights[:, regions.index("wasatch")] = 1.0 - t
    shares = xp.region_shares(weights)
    assert (shares[t < 0.05] == 0.0).all()
    np.testing.assert_allclose(shares[-1].sum(), 1.0)
    assert np.abs(np.diff(shares.sum(axis=1))).max() < 0.005
    np.testing.assert_allclose(shares.sum(axis=1), shares[:, xp.REGIONS.index("colorado_rockies")])


def test_change_reproduces_v3_at_its_four_totals_and_keeps_totals_in_order() -> None:
    normal = np.cumsum(np.full((len(LEADS), 1, 3), 1.0) * [0.5, 1.0, 1.5], axis=0)
    at = [LEADS.index(24 * w) for w in xp.WINDOWS_DAYS]
    v3 = normal[at] * np.array([0.8, 1.2, 1.5, 1.3])[:, None, None]
    out = xp.apply_change(normal, xp.change(v3, normal[at]), LEADS)
    np.testing.assert_allclose(out[at], v3)
    assert (np.diff(out, axis=0) >= 0).all() and (np.diff(out, axis=-1) >= 0).all()


def test_no_change_and_no_snow_stay_as_they_are() -> None:
    normal = np.cumsum(np.ones((len(LEADS), 4, 3)), axis=0)
    np.testing.assert_allclose(xp.apply_change(normal, np.zeros((4, 4, 3)), LEADS), normal)
    dry = np.zeros((len(LEADS), 4, 3))
    assert xp.apply_change(dry, xp.change(np.zeros((4, 4, 3)), np.zeros((4, 4, 3))), LEADS).max() == 0.0


def test_water_is_filled_smoothly_and_fades_far_from_shore() -> None:
    known = np.ones((60, 200), dtype=bool)
    known[:, 50:150] = False
    normal = np.where(known, 4.0, 0.0)[None, :, :, None] * np.ones((4, 1, 1, 3))
    moved = xp.smooth_change(normal * 1.5, normal, known)[0][0, 30, :, 1]
    assert abs(moved[20] - np.log(6.25 / 4.25)) < 0.01
    assert moved[52] > 0.2 and abs(moved[100]) < 0.01
    assert np.abs(np.diff(moved)).max() < 0.08


def test_mountain_snow_does_not_leak_into_a_bare_valley() -> None:
    everywhere = np.ones((20, 20), dtype=bool)
    shape = (4, 20, 20, 3)
    valley = np.zeros((len(LEADS), 20, 20, 3))
    # Heavy snow around the valley that v3 makes heavier.
    moved, trace = xp.smooth_change(np.full(shape, 40.0), np.full(shape, 10.0), everywhere)
    assert xp.apply_change(valley, moved, LEADS, trace).max() < 0.05
    # Dry all around, where v3 adds a little.
    moved, trace = xp.smooth_change(np.full(shape, 0.3), np.zeros(shape), everywhere)
    np.testing.assert_allclose(xp.apply_change(valley, moved, LEADS, trace)[-1], 0.3)


def test_v3_is_not_used_where_hrrr_has_no_data() -> None:
    # Vail, Whistler, Marmot Basin, Hudson Bay Mountain, Mount Waddington.
    lats, lons = np.array([39.6, 50.1, 52.8, 54.8, 51.4]), np.array([-106.4, -122.9, -118.1, -127.2, -125.3])
    cover = xp.hrrr_cover(lats, lons)
    assert cover[0] == 1.0
    assert (cover[2:] == 0.0).all()
    north = xp.hrrr_cover(np.arange(45.0, 56.0, 0.1), np.full(110, -115.0))
    assert north[0] == 1.0 and north[-1] == 0.0
    assert np.abs(np.diff(north)).max() < 0.15
