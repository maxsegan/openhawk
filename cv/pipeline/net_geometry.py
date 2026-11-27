#!/usr/bin/env python3
"""The net as an image-space band, and how close a ball event is to touching it.

A racket contact, a bounce, and a net collision are all trajectory discontinuities. In pure
2D a ball passing OVER the net and a ball HITTING it both cross the same image line, so the
net cannot be identified from image position alone. What separates them is the ball's
position relative to the NET PLANE in 3D: a net collision happens at the plane, at or below
cord height, and loses most of the ball's energy.

This projects the net plane through the per-frame camera into an image band (cord top down
to the ground line) and measures where a candidate sits relative to it. Height above the
band is signed: negative means the trajectory point projects BELOW the cord, i.e. in the
region where a ball must either be through the net or have hit it.

Court frame follows cv/pipeline/court.py: x across the baseline (0..10.97 m), y along the
court (0..23.77 m), z up from the surface.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

COURT_W = 10.97
COURT_L = 23.77
NET_Y = COURT_L / 2.0
NET_HEIGHT_CENTRE = 0.914
NET_HEIGHT_POST = 1.07
# Posts stand 0.914 m outside the doubles sideline.
POST_OFFSET = 0.914

# Coordinate spaces. The camera matrices project to NATIVE image pixels (1920x1080), while
# ball tracks, labels and event markers use the canonical ARTIFACT space (960x540). These
# were compared directly once, which produced a queue of confident nonsense: a 540-space
# ball landed inside the native-space net band by numeric coincidence. The space is now an
# explicit argument everywhere and is never inferred.
NATIVE_SPACE = "native"
ARTIFACT_SPACE = "artifact"
NATIVE_SIZE = (1920.0, 1080.0)
ARTIFACT_SIZE = (960.0, 540.0)
_ARTIFACT_SCALE = np.array([ARTIFACT_SIZE[0] / NATIVE_SIZE[0], ARTIFACT_SIZE[1] / NATIVE_SIZE[1]])

__all__ = [
    "NetBand",
    "net_height_at",
    "net_band",
    "candidate_net_geometry",
    "NATIVE_SPACE",
    "ARTIFACT_SPACE",
]


def net_height_at(x: float) -> float:
    """Cord height above the surface, interpolating centre sag to post height."""
    centre = COURT_W / 2.0
    half_span = centre + POST_OFFSET
    ratio = min(abs(x - centre) / half_span, 1.0)
    return NET_HEIGHT_CENTRE + (NET_HEIGHT_POST - NET_HEIGHT_CENTRE) * ratio


@dataclass
class NetBand:
    """Projected net: image polyline for the cord and for the ground line beneath it."""

    xs: np.ndarray          # court x samples (m)
    cord: np.ndarray        # (n, 2) image points at cord height
    base: np.ndarray        # (n, 2) image points at ground level
    ok: bool = True
    space: str = NATIVE_SPACE

    def image_polygon(self) -> np.ndarray:
        return np.vstack([self.cord, self.base[::-1]])


def _project(P: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Project (n, 3) court points through a 3x4 camera to (n, 2) image points."""
    homogeneous = np.hstack([points, np.ones((len(points), 1))])
    projected = homogeneous @ P.T
    w = projected[:, 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        image = projected[:, :2] / w
    image[np.abs(w[:, 0]) < 1e-9] = np.nan
    return image


def net_band(
    P: np.ndarray,
    samples: int = 41,
    space: str = NATIVE_SPACE,
) -> NetBand:
    """Sample the net plane across its width and project the cord and base lines.

    `space` declares the coordinate space of the RESULT. The camera projects to native
    image pixels, so asking for "artifact" scales the projection down to the 960x540
    convention that ball tracks and labels use. Mixing the two silently produces
    plausible-looking nonsense, so the space is always explicit and never inferred.
    """
    xs = np.linspace(-POST_OFFSET, COURT_W + POST_OFFSET, samples)
    cord_points = np.stack([xs, np.full_like(xs, NET_Y), [net_height_at(x) for x in xs]], axis=1)
    base_points = np.stack([xs, np.full_like(xs, NET_Y), np.zeros_like(xs)], axis=1)
    cord = _project(P, cord_points)
    base = _project(P, base_points)
    if space == ARTIFACT_SPACE:
        cord = cord * _ARTIFACT_SCALE
        base = base * _ARTIFACT_SCALE
    elif space != NATIVE_SPACE:
        raise ValueError(f"unknown coordinate space: {space}")
    ok = bool(np.isfinite(cord).all() and np.isfinite(base).all())
    return NetBand(xs=xs, cord=cord, base=base, ok=ok, space=space)


def _interp_column(band_x: np.ndarray, band_y: np.ndarray, x: float) -> float:
    order = np.argsort(band_x)
    return float(np.interp(x, band_x[order], band_y[order], left=np.nan, right=np.nan))


def candidate_net_geometry(
    P: np.ndarray | None,
    image_x: float,
    image_y: float,
    space: str = ARTIFACT_SPACE,
) -> dict:
    """Where an image-space event sits relative to the projected net band.

    Returns, all in the artifact image space:
      net_dx_px            horizontal distance outside the net's projected span (0 if within)
      net_cord_y           image row of the cord at this column
      net_base_y           image row of the ground line at this column
      net_band_height_px   cord-to-ground height in pixels at this column (a scale reference)
      net_height_px        signed pixels ABOVE the cord (negative = below cord level)
      net_height_ratio     net_height_px normalised by the band height; 0 at the cord,
                           1 one net-height above it, negative below the cord
      on_net_plane         True when the point sits within the span and near the band

    `space` declares the coordinate space of (image_x, image_y) and MUST match how the
    caller obtained them; ball tracks and refined anchors are in artifact space.
    """
    empty = {
        "net_dx_px": np.nan, "net_cord_y": np.nan, "net_base_y": np.nan,
        "net_band_height_px": np.nan, "net_height_px": np.nan,
        "net_height_ratio": np.nan, "on_net_plane": False,
    }
    if P is None or not np.isfinite(image_x) or not np.isfinite(image_y):
        return empty

    band = net_band(P, space=space)
    if not band.ok:
        return empty

    left, right = float(np.nanmin(band.cord[:, 0])), float(np.nanmax(band.cord[:, 0]))
    dx = max(left - image_x, 0.0) + max(image_x - right, 0.0)

    cord_y = _interp_column(band.cord[:, 0], band.cord[:, 1], image_x)
    base_y = _interp_column(band.base[:, 0], band.base[:, 1], image_x)
    if not np.isfinite(cord_y) or not np.isfinite(base_y):
        return {**empty, "net_dx_px": dx}

    band_height = base_y - cord_y  # image y grows downward, so base sits below the cord
    height_px = cord_y - image_y   # positive when the ball is above the cord
    ratio = height_px / band_height if abs(band_height) > 1e-6 else np.nan
    return {
        "net_dx_px": dx,
        "net_cord_y": cord_y,
        "net_base_y": base_y,
        "net_band_height_px": float(band_height),
        "net_height_px": float(height_px),
        "net_height_ratio": float(ratio),
        # Within the horizontal span, and vertically anywhere from just under the ground
        # line to roughly one net-height above the cord -- the region a collision can occupy.
        "on_net_plane": bool(dx <= 0.0 and -0.35 <= ratio <= 1.0),
    }
