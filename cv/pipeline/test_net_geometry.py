"""Regression tests for the net band, written after it shipped a queue of nonsense.

The defect: the camera projects to NATIVE 1920x1080 pixels, ball tracks are in ARTIFACT
960x540 space, and the two were compared directly. A 540-space ball landed inside the
native-space band by numeric coincidence and was reported as sitting on the net plane with
a confident-looking height ratio. Every assertion here exists to make that class of error
fail loudly instead of producing plausible numbers.
"""

from __future__ import annotations

import numpy as np
import pytest

from net_geometry import (
    ARTIFACT_SPACE,
    NATIVE_SPACE,
    candidate_net_geometry,
    net_band,
    net_height_at,
)


def _camera() -> np.ndarray:
    """A behind-baseline camera roughly matching the broadcast cohort."""
    return np.array([
        [-80.0, 0.0, 0.0, 1400.0],
        [0.0, -25.0, -95.0, 900.0],
        [0.0, 0.055, 0.0, 1.0],
    ])


def test_net_height_is_lowest_at_the_centre():
    centre = net_height_at(10.97 / 2)
    assert centre == pytest.approx(0.914, abs=1e-6)
    assert net_height_at(0.0) > centre
    assert net_height_at(10.97) > centre


def test_artifact_band_is_exactly_half_the_native_band():
    """The two spaces must differ by the known 2x factor, never by coincidence."""
    P = _camera()
    native = net_band(P, space=NATIVE_SPACE)
    artifact = net_band(P, space=ARTIFACT_SPACE)
    assert np.allclose(artifact.cord, native.cord * 0.5)
    assert np.allclose(artifact.base, native.base * 0.5)
    assert native.space == NATIVE_SPACE and artifact.space == ARTIFACT_SPACE


def test_unknown_space_raises_rather_than_guessing():
    with pytest.raises(ValueError):
        net_band(_camera(), space="540")


def test_cord_projects_above_its_ground_line():
    band = net_band(_camera(), space=NATIVE_SPACE)
    assert band.ok
    # Image y grows downward, so the cord must sit ABOVE (smaller y than) the base.
    assert np.all(band.cord[:, 1] < band.base[:, 1])


def test_a_ball_at_cord_height_is_on_the_plane_in_its_own_space():
    P = _camera()
    for space in (NATIVE_SPACE, ARTIFACT_SPACE):
        band = net_band(P, space=space)
        middle = len(band.cord) // 2
        x, y = band.cord[middle]
        geometry = candidate_net_geometry(P, float(x), float(y), space=space)
        assert geometry["on_net_plane"], space
        assert geometry["net_height_ratio"] == pytest.approx(0.0, abs=1e-6)


def test_mismatched_space_is_not_silently_plausible():
    """The exact defect: an artifact-space ball evaluated as if it were native.

    Feeding artifact coordinates while asking for the native band must NOT return a
    plausible on-plane verdict; the point is far above the court in native pixels.
    """
    P = _camera()
    band = net_band(P, space=ARTIFACT_SPACE)
    middle = len(band.cord) // 2
    x, y = band.cord[middle]

    correct = candidate_net_geometry(P, float(x), float(y), space=ARTIFACT_SPACE)
    mismatched = candidate_net_geometry(P, float(x), float(y), space=NATIVE_SPACE)

    assert correct["on_net_plane"]
    assert not mismatched["on_net_plane"]
    assert abs(mismatched["net_height_ratio"]) > 1.0


def test_ball_far_above_the_net_is_rejected():
    P = _camera()
    band = net_band(P, space=ARTIFACT_SPACE)
    middle = len(band.cord) // 2
    x, cord_y = band.cord[middle]
    height = band.base[middle, 1] - cord_y
    geometry = candidate_net_geometry(P, float(x), float(cord_y - 5 * height), space=ARTIFACT_SPACE)
    assert not geometry["on_net_plane"]
    assert geometry["net_height_ratio"] > 1.0


def test_ball_outside_the_posts_is_off_the_plane():
    P = _camera()
    band = net_band(P, space=ARTIFACT_SPACE)
    right_edge = float(np.nanmax(band.cord[:, 0]))
    middle_y = float(band.cord[len(band.cord) // 2, 1])
    geometry = candidate_net_geometry(P, right_edge + 200.0, middle_y, space=ARTIFACT_SPACE)
    assert geometry["net_dx_px"] > 0
    assert not geometry["on_net_plane"]
