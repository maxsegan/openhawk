"""All camera overlays use the metric singles supports and sampled sag."""

import numpy as np
import pytest

from cv.pipeline.camera_cal import net_height_at_x
from cv.viz import flight_overlay_geometry as flight
from cv.viz.net_overlay_geometry import STICK_X, singles_net_points, singles_net_segments


def test_overlay_tape_matches_metric_camera_sag_and_singles_sticks():
    points = singles_net_points()
    assert points[0, 0] == pytest.approx(0.456)
    assert points[-1, 0] == pytest.approx(10.514)
    assert points[0, 2] == points[-1, 2] == pytest.approx(1.07)
    assert points[len(points) // 2, 2] == pytest.approx(0.914)
    np.testing.assert_allclose(points[:, 2], [net_height_at_x(x) for x in points[:, 0]])
    assert len(points) >= 41
    assert singles_net_segments()[-2:] == [((x, 11.885, 0.0), (x, 11.885, 1.07)) for x in STICK_X]


def test_perspective_overlay_contains_raised_sag_instead_of_a_flat_double_width_line():
    # Height changes image row; endpoints and centre must not share a top row.
    matrix = np.array([[100, 0, 0, 100], [0, -10, -100, 800], [0, 0, 0, 1]])
    segments = flight.court_segments()
    top = [s for s in segments if s[0][2] > 0 and s[1][2] > 0]
    assert len(top) >= 40
    projected = flight.court_lines(matrix, top)
    assert min(s[1] for s in projected) < max(s[1] for s in projected) - 10
    assert not any(a[0] == 0 and b[0] == 10.97 for a, b in top)


def test_legacy_review_band_uses_identical_singles_sag_and_explicit_pixel_scale():
    from cv.viz.net_overlay_geometry import singles_net_band

    matrix = np.array([[100, 0, 0, 100], [0, -10, -100, 800], [0, 0, 0, 1]])
    native = singles_net_band(matrix)
    artifact = singles_net_band(matrix, space="artifact")
    assert native.ok
    assert native.xs[0] == pytest.approx(STICK_X[0])
    np.testing.assert_allclose(artifact.cord * 2, native.cord)
    np.testing.assert_allclose(artifact.base * 2, native.base)
    with pytest.raises(ValueError, match="coordinate space"):
        singles_net_band(matrix, space="guess")
