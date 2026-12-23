"""Unit tests for Phase 1 terrain features and orographic forcing math."""

from __future__ import annotations

import numpy as np
import pytest

from snowfall.terrain import (
    brunt_vaisala_frequency,
    directional_upslope_exposure,
    extract_center_terrain_features,
    froude_number,
    horn_gradient,
    slope_and_aspect,
    topographic_shelter,
    upslope_forcing,
)


def test_planar_slope_aspect_and_upslope_exposure() -> None:
    # Plane rising eastward at 10% grade: z(y, x) = 2000 + 0.1 * x
    dx = dy = 30.0
    ny, nx = 41, 41
    x = np.arange(nx) * dx
    y = np.arange(ny) * dy
    xx, _ = np.meshgrid(x, y)
    z = 2000.0 + 0.1 * xx

    dz_dx, dz_dy = horn_gradient(z, dx, dy)
    assert dz_dx[20, 20] == pytest.approx(0.1, rel=1e-6)
    assert dz_dy[20, 20] == pytest.approx(0.0, abs=1e-12)

    slope_deg, aspect_deg = slope_and_aspect(z, dx, dy)
    assert slope_deg[20, 20] == pytest.approx(np.degrees(np.arctan(0.1)), rel=1e-6)
    # Plane rises east -> downhill faces west (270 deg)
    assert aspect_deg[20, 20] == pytest.approx(270.0, abs=1e-6)

    # 16 sectors: sector 12 is wind FROM West (270 deg) blowing east (upslope -> +0.1)
    # sector 4 is wind FROM East (90 deg) blowing west (downslope -> -0.1)
    sectors = directional_upslope_exposure(z, dx, dy, n_sectors=16, fetch_m=300.0)
    assert sectors[12] == pytest.approx(0.1, abs=1e-3)
    assert sectors[4] == pytest.approx(-0.1, abs=1e-3)
    assert sectors[0] == pytest.approx(0.0, abs=1e-3)

    # Westerly wind (u=+10 m/s, v=0) -> w_oro = +1.0 m/s
    assert float(upslope_forcing(10.0, 0.0, dz_dx[20, 20], dz_dy[20, 20])) == pytest.approx(1.0)


def test_topographic_shelter_distinguishes_bowl_from_ridge() -> None:
    dx = dy = 30.0
    yy, xx = np.mgrid[-20:21, -20:21]
    r2 = (xx * dx) ** 2 + (yy * dy) ** 2
    ridge = 3000.0 - 0.0005 * r2
    bowl = 2500.0 + 0.0005 * r2

    s_ridge = topographic_shelter(ridge, dx, dy, radius_m=300.0)
    s_bowl = topographic_shelter(bowl, dx, dy, radius_m=300.0)
    assert s_ridge[20, 20] < -10.0  # exposed crest -> negative shelter
    assert s_bowl[20, 20] > 10.0    # sheltered bowl -> positive shelter

    tf = extract_center_terrain_features(bowl, dx, dy, n_sectors=8, shelter_radius_m=300.0, fetch_m=300.0)
    assert tf.elevation_m == pytest.approx(2500.0)
    assert tf.shelter_m > 10.0
    assert tf.sector_upslope.shape == (8,)


def test_brunt_vaisala_and_froude_blocked_vs_unblocked() -> None:
    # Stable atmosphere: ~6.5 K/km lapse -> N ~ 0.01 s^-1
    n_val = float(brunt_vaisala_frequency(273.15, 266.65, 90_000.0, 80_000.0, 1000.0))
    assert 0.008 < n_val < 0.015

    # Weak wind (4 m/s) against 1000 m barrier -> Fr < 1 (blocked)
    fr_blocked = float(froude_number(4.0, n_val, 1000.0))
    # Strong wind (20 m/s) against 1000 m barrier -> Fr > 1 (unblocked)
    fr_unblocked = float(froude_number(20.0, n_val, 1000.0))
    assert fr_blocked < 0.6
    assert fr_unblocked > 1.5
