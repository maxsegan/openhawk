"""Regulation singles net for drawings, in the pipeline's metric court frame.

The singles sticks are 0.914 m outside the singles sidelines. A sampled parabolic
sag agrees with camera_cal.net_height_at_x; the supported span ends at the sticks,
as in the 3D viewer. This drawing helper does not change inference net gates.
"""

from __future__ import annotations

import numpy as np

COURT_WIDTH = 10.97
NET_Y = 23.77 / 2
SINGLES_INSET = 1.37
STICK_OFFSET = 0.914
STICK_X = (SINGLES_INSET - STICK_OFFSET, COURT_WIDTH - SINGLES_INSET + STICK_OFFSET)
CENTRE_HEIGHT = 0.914
STICK_HEIGHT = 1.07


def singles_net_points(samples: int = 41) -> np.ndarray:
    """Top-tape native world points, including centre and both 1.07 m supports."""
    if samples < 3:
        raise ValueError("at least three net samples required")
    xs = np.unique(np.r_[np.linspace(*STICK_X, samples), COURT_WIDTH / 2])
    ratio = np.abs(xs - COURT_WIDTH / 2) / (COURT_WIDTH / 2 - STICK_X[0])
    heights = CENTRE_HEIGHT + (STICK_HEIGHT - CENTRE_HEIGHT) * ratio**2
    return np.c_[xs, np.full(len(xs), NET_Y), heights]


def singles_net_segments() -> list[tuple[tuple[float, ...], tuple[float, ...]]]:
    """Sampled top tape and the two singles sticks, with no full-width flat top."""
    points = singles_net_points()
    segments = [(tuple(a), tuple(b)) for a, b in zip(points, points[1:])]
    segments += [((x, NET_Y, 0.0), (x, NET_Y, STICK_HEIGHT)) for x in STICK_X]
    return segments


def singles_net_band(matrix: np.ndarray, samples: int = 41, space: str = "native"):
    """Drawing-only band compatible with the legacy net-review renderers.

    Runtime net_geometry.net_band and its collision policy remain independent.
    """
    from cv.pipeline.net_geometry import NetBand, ARTIFACT_SPACE, NATIVE_SPACE

    points = singles_net_points(samples)
    base_points = points.copy()
    base_points[:, 2] = 0

    def project(world):
        homogeneous = np.c_[world, np.ones(len(world))] @ np.asarray(matrix, float).T
        with np.errstate(divide="ignore", invalid="ignore"):
            image = homogeneous[:, :2] / homogeneous[:, 2, None]
        image[np.abs(homogeneous[:, 2]) < 1e-9] = np.nan
        return image

    cord, base = project(points), project(base_points)
    if space == ARTIFACT_SPACE:
        cord, base = cord * 0.5, base * 0.5
    elif space != NATIVE_SPACE:
        raise ValueError(f"unknown coordinate space: {space}")
    return NetBand(
        xs=points[:, 0],
        cord=cord,
        base=base,
        ok=bool(np.isfinite(cord).all() and np.isfinite(base).all()),
        space=space,
    )
