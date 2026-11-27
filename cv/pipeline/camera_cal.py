"""Upgrade a ground-plane homography to a full camera projection matrix.

The per-point homographies map the COURT PLANE (z=0) to the image — enough for player feet
and bounce points, but the ball flies above the plane, so fitting 3D flight arcs needs the
full projection P = K [R | t].

The reusable joint-camera interface in this module also fits a fixed ITF court across
many views: one optical centre and radial k1, with smooth per-frame pan/tilt/focal.
It accepts label points or automatic point-to-line observations; callers retain the
provenance boundary between those two evidence types.

Classic plane-based self-calibration: for the ground plane, H ~ K [r1 r2 t]. Assuming
square pixels, zero skew, principal point at the image center, the two constraints
(K^-1 h1) . (K^-1 h2) = 0 and |K^-1 h1| = |K^-1 h2| give the focal length; then
r1, r2, t follow and r3 = r1 x r2.

Court frame: x across (0..10.97), y along (0..23.77), z up (meters). Validation: project
the NET (a 3D feature the homography cannot express): tape at 1.07 m at the posts
(x = -0.914, 11.89), 0.914 m at the center, along y = 11.885.

    .venv/bin/python cv/pipeline/camera_cal.py --out data/processed/rg2025f --frames-dir rally_frames_25
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Iterable

import cv2
import numpy as np
from scipy.optimize import least_squares

from cv.pipeline.provenance import file_record
from cv.pipeline.run_manifest import StageRun

W_IMG, H_IMG = 960, 540  # analysis frame size
COURT_W, COURT_L = 10.97, 23.77
NET_Y = COURT_L / 2
SERVICE_FROM_NET = 6.40
NET_POST_X = (-0.914, COURT_W + 0.914)  # posts sit 0.914 m outside the doubles lines
NET_H_POST, NET_H_CENTER = 1.07, 0.914
SINGLES_INSET = 1.37  # doubles alley width; singles sidelines at 1.37 and COURT_W - 1.37
# In a singles match on a doubles court the tape is carried at 1.07 m by singles sticks
# 0.914 m outside the singles sidelines, not by the doubles posts. Modelling the sag out
# to the posts puts the cord about 6 cm low where the sticks actually hold it.
NET_STICK_X = (
    SINGLES_INSET - 0.914,
    COURT_W - SINGLES_INSET + 0.914,
)
NET_SUPPORT = "singles_sticks"
TAPE_MEASUREMENTS = ("hough_top", "connected_pixels")


def net_source_is_tape_top(source: str) -> bool:
    """Whether a cord observation claims a top boundary rather than a mesh centre."""
    return source in {
        "observed_connected_tape_top_envelope",
        "observed_connected_tape_pixels_top",
        "observed_for_residual_only",
        TAPE_PROFILE_SOURCE,
        TAPE_EXTENT_SOURCE,
        TAPE_VERIFY_SOURCE,
    }


def net_support_half_span(support: str = NET_SUPPORT) -> float:
    """Half-width from the centre to whatever holds the tape at ``NET_H_POST``."""
    if support == "doubles_posts":
        return COURT_W / 2.0 + abs(NET_POST_X[0])
    return COURT_W / 2.0 - NET_STICK_X[0]


def net_height_at_x(court_x: float, support: str = NET_SUPPORT) -> float:
    """Regulation tape height at a court x, sagging from the support to the centre.

    Beyond the support the cord runs level between two 1.07 m tie points, so it is held
    at ``NET_H_POST`` rather than continuing to rise.
    """
    half_span = net_support_half_span(support)
    normalized = np.clip(abs(court_x - COURT_W / 2.0) / half_span, 0.0, 1.0)
    return float(NET_H_CENTER + (NET_H_POST - NET_H_CENTER) * normalized**2)


def fit_net_top_envelope(
    candidates: list[tuple[float, float, tuple[int, int, int, int]]],
    visible_left: float,
    visible_right: float,
) -> np.ndarray | None:
    """Fit the upper supported boundary of a connected net-tape line group.

    Hough commonly emits many nearly horizontal lines across the full thickness of the tape and
    upper mesh. Averaging those lines biases the physical cord downward. The regulation height is
    measured at the top of the cord, so fit a low image-y envelope while requiring support across
    the visible span.
    """

    if visible_right <= visible_left or not candidates:
        return None

    def line_y(candidate, image_x: float) -> float:
        _mean_y, _negative_overlap, (x1, y1, x2, y2) = candidate
        ratio = (image_x - float(x1)) / max(float(x2 - x1), 1.0)
        return float(y1) + ratio * float(y2 - y1)

    probe_x = np.linspace(visible_left, visible_right, 65)
    supported_x = []
    top_y = []
    horizontal_slack = max(3.0, 0.006 * (visible_right - visible_left))
    for image_x in probe_x:
        values = [
            line_y(candidate, image_x)
            for candidate in candidates
            if float(candidate[2][0]) - horizontal_slack
            <= image_x
            <= float(candidate[2][2]) + horizontal_slack
        ]
        if values:
            supported_x.append(float(image_x))
            top_y.append(float(np.quantile(values, 0.10)))
    if len(supported_x) < 12:
        return None
    supported_x_array = np.asarray(supported_x, dtype=float)
    top_y_array = np.asarray(top_y, dtype=float)
    if np.ptp(supported_x_array) < 0.45 * (visible_right - visible_left):
        return None
    coefficients = np.polyfit(supported_x_array, top_y_array, 2)
    for _ in range(3):
        residual = np.abs(np.polyval(coefficients, supported_x_array) - top_y_array)
        cutoff = max(3.0, float(np.median(residual)) * 2.5)
        inliers = residual <= cutoff
        if int(np.count_nonzero(inliers)) < 8:
            break
        coefficients = np.polyfit(supported_x_array[inliers], top_y_array[inliers], 2)
    return coefficients


def fit_connected_net_lines(
    candidates: list[tuple[float, float, tuple[int, int, int, int]]],
) -> np.ndarray | None:
    """Legacy robust centreline fit used only when a supported top envelope is unavailable."""

    fit_x = []
    fit_y = []
    for _mean_y, _negative_overlap, (x1, y1, x2, y2) in candidates:
        segment_x = np.linspace(float(x1), float(x2), max(3, round((x2 - x1) / 30)))
        ratio = (segment_x - float(x1)) / max(float(x2 - x1), 1.0)
        segment_y = float(y1) + ratio * float(y2 - y1)
        fit_x.extend(segment_x.tolist())
        fit_y.extend(segment_y.tolist())
    if len(fit_x) < 3:
        return None
    fit_x_array = np.asarray(fit_x, dtype=float)
    fit_y_array = np.asarray(fit_y, dtype=float)
    degree = 2 if np.ptp(fit_x_array) >= 1.0 and len(candidates) >= 2 else 1
    coefficients = np.polyfit(fit_x_array, fit_y_array, degree)
    for _ in range(3):
        residual = np.abs(np.polyval(coefficients, fit_x_array) - fit_y_array)
        inliers = residual <= max(5.0, float(np.median(residual)) * 2.5)
        if int(np.count_nonzero(inliers)) < degree + 2:
            break
        coefficients = np.polyfit(fit_x_array[inliers], fit_y_array[inliers], degree)
    return coefficients


def _fit_visible_net_tape_top(
    image: np.ndarray,
    proposal: np.ndarray,
    visible_left: float,
    visible_right: float,
    service_segments: np.ndarray,
) -> tuple[np.ndarray, float, float] | None:
    """Measure a connected white tape boundary inside a line-based proposal.

    Long mesh edges can vastly outnumber short curved tape edges in Hough output.
    Their percentile envelope locates a search region, but is not itself evidence
    of the tape. Require actual broad, horizontally connected bright pixels and
    keep only their supported top boundary. No physical height is used here.
    """
    height, width = image.shape[:2]
    span = visible_right - visible_left
    if span <= 0 or not np.isfinite(proposal).all():
        return None
    xs = np.arange(max(0, int(np.ceil(visible_left))), min(width, int(visible_right) + 1))
    if len(xs) < 12:
        return None
    proposed_y = np.polyval(proposal, xs)
    radius = max(6.0, 0.025 * height)
    y0 = max(0, int(np.floor(np.min(proposed_y) - radius)))
    y1 = min(height, int(np.ceil(np.max(proposed_y) + radius + 1)))
    if y1 <= y0:
        return None
    ys = np.arange(y0, y1)[:, None]
    pixels = image[y0:y1, xs].astype(np.float32)
    minimum = pixels.min(axis=2)
    maximum = pixels.max(axis=2)
    mask = (
        (minimum >= 100.0)
        & (maximum - minimum <= 0.25 * maximum + 15.0)
        & (np.abs(ys - proposed_y[None, :]) <= radius)
    )
    # Painted service lines can enter the search region at a shallow camera view.
    # Their ground-plane location is already observed independently of net height.
    for start, end in (service_segments[:2], service_segments[2:]):
        dx = float(end[0] - start[0])
        if abs(dx) < 1e-6:
            continue
        line_y = start[1] + (xs - start[0]) * (end[1] - start[1]) / dx
        mask &= np.abs(ys - line_y[None, :]) > 0.012 * height
    # Remove vertical centre straps, crossing sidelines and isolated bright ball
    # pixels. The tape may curve gradually or be interrupted by a player.
    horizontal = np.ones((1, max(5, round(0.01 * span))), dtype=np.uint8)
    opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, horizontal)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(opened, 8)
    components = [
        index
        for index in range(1, count)
        if stats[index, cv2.CC_STAT_WIDTH] >= 0.12 * span
        and stats[index, cv2.CC_STAT_AREA] / max(stats[index, cv2.CC_STAT_WIDTH], 1)
        >= max(1.5, 0.0015 * height)
    ]
    if not components:
        return None
    supported = np.isin(labels, components)
    columns = supported.any(axis=0)
    sample_x = xs[columns].astype(float)
    sample_y = y0 + np.argmax(supported, axis=0)[columns].astype(float) - 0.5
    minimum_support = max(12, int(np.ceil(0.45 * span)))
    if len(sample_x) < minimum_support or np.ptp(sample_x) < 0.45 * span:
        return None
    coefficients = np.polyfit(sample_x, sample_y, 2)
    for _ in range(4):
        residual = np.abs(np.polyval(coefficients, sample_x) - sample_y)
        cutoff = max(1.0, 0.0015 * height, 2.5 * float(np.median(residual)))
        inliers = residual <= cutoff
        if np.count_nonzero(inliers) < minimum_support:
            return None
        coefficients = np.polyfit(sample_x[inliers], sample_y[inliers], 2)
    residual = np.abs(np.polyval(coefficients, sample_x) - sample_y)
    inliers = residual <= max(1.0, 0.0015 * height, 2.5 * float(np.median(residual)))
    if (
        np.count_nonzero(inliers) < minimum_support
        or np.ptp(sample_x[inliers]) < 0.45 * span
        or float(np.quantile(residual[inliers], 0.9)) > max(2.0, 0.003 * height)
    ):
        return None
    return coefficients, float(sample_x[inliers].min()), float(sample_x[inliers].max())


def h_to_projection(H: np.ndarray, w: int = W_IMG, h: int = H_IMG):
    """Return (P 3x4, K, R, t, f) from a ground-plane homography, or None if degenerate."""
    cx, cy = w / 2.0, h / 2.0
    h1, h2 = H[:, 0], H[:, 1]
    # with K = diag(f, f, 1) shifted by (cx, cy):  K^-1 [u v w]^T = [(u - cx w)/f, (v - cy w)/f, w]
    a1 = np.array([h1[0] - cx * h1[2], h1[1] - cy * h1[2], h1[2]])
    a2 = np.array([h2[0] - cx * h2[2], h2[1] - cy * h2[2], h2[2]])
    # orthogonality: (a1x a2x + a1y a2y)/f^2 + a1z a2z = 0  ->  f^2 = -(a1x a2x + a1y a2y)/(a1z a2z)
    num_o = a1[0] * a2[0] + a1[1] * a2[1]
    den_o = a1[2] * a2[2]
    # equal norm: (|a1xy|^2 - |a2xy|^2)/f^2 + (a1z^2 - a2z^2) = 0
    num_e = (a1[0] ** 2 + a1[1] ** 2) - (a2[0] ** 2 + a2[1] ** 2)
    den_e = a1[2] ** 2 - a2[2] ** 2
    cands = []
    if den_o != 0 and -num_o / den_o > 0:
        cands.append(-num_o / den_o)
    if den_e != 0 and -num_e / den_e > 0:
        cands.append(-num_e / den_e)
    if not cands:
        return None
    f = float(np.sqrt(np.mean(cands)))
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    Kinv = np.linalg.inv(K)
    r1 = Kinv @ H[:, 0]
    lam = 1.0 / np.linalg.norm(r1)
    # sign: camera must be on the positive side (t_z > 0 for points in front)
    r1 = r1 * lam
    r2 = (Kinv @ H[:, 1]) * lam
    t = (Kinv @ H[:, 2]) * lam
    if t[2] < 0:
        r1, r2, t = -r1, -r2, -t
    r3 = np.cross(r1, r2)
    Rm = np.stack([r1, r2, r3], axis=1)
    # orthonormalize via SVD (H noise makes R slightly non-orthogonal)
    U, _, Vt = np.linalg.svd(Rm)
    Rm = U @ Vt
    P = K @ np.hstack([Rm, t.reshape(3, 1)])
    return P, K, Rm, t, f


def h_to_projection_fixed_f(H: np.ndarray, f: float, w: int = W_IMG, h: int = H_IMG):
    """Build P from H with a GIVEN focal length (telephoto cameras are near-affine, so f
    is unobservable from one homography's orthogonality; we measure it via the net)."""
    cx, cy = w / 2.0, h / 2.0
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    Kinv = np.linalg.inv(K)
    r1 = Kinv @ H[:, 0]
    lam = 1.0 / np.linalg.norm(r1)
    r1, r2, t = r1 * lam, (Kinv @ H[:, 1]) * lam, (Kinv @ H[:, 2]) * lam
    if t[2] < 0:
        r1, r2, t = -r1, -r2, -t
    r3 = np.cross(r1, r2)
    Rm = np.stack([r1, r2, r3], axis=1)
    U, _, Vt = np.linalg.svd(Rm)
    Rm = U @ Vt
    return K @ np.hstack([Rm, t.reshape(3, 1)])


def measure_net_band(
    img: np.ndarray,
    H: np.ndarray,
    *,
    prefer_top_envelope: bool = True,
    support: str = NET_SUPPORT,
    tape_measurement: str = "hough_top",
    tape_extent: bool = False,
    extent_evidence: dict | None = None,
):
    """Measure visible net-top samples and map them to physical net coordinates.

    Searches above the H-projected net ground line for the bright tape. Each returned
    observation is ``(court_x, net_height_m, image_x, ground_y, top_y)``. Visible tape
    segment endpoints must not be treated as regulation post positions. The optional
    ``connected_pixels`` method measures the native white boundary inside a Hough
    proposal; the default retains the historical Hough envelope.
    """
    if tape_measurement not in TAPE_MEASUREMENTS:
        raise ValueError(f"unknown tape measurement {tape_measurement!r}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pts = np.float32([[NET_POST_X[0], NET_Y], [COURT_W / 2, NET_Y], [NET_POST_X[1], NET_Y]])
    gnd = cv2.perspectiveTransform(pts.reshape(1, -1, 2), H)[0]
    court = cv2.perspectiveTransform(
        np.float32([[0.0, NET_Y], [COURT_W, NET_Y]]).reshape(1, -1, 2),
        H,
    )[0]
    left, right = sorted((float(court[0, 0]), float(court[1, 0])))
    span = max(right - left, 1.0)
    ground_y = float(np.mean(court[:, 1]))
    edges = cv2.Canny(gray, 80, 180)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180.0,
        threshold=max(40, round(0.04 * span)),
        minLineLength=max(60, round(0.12 * span)),
        maxLineGap=max(12, round(0.04 * span)),
    )
    tape_candidates = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4) if lines is not None else []:
        if x1 > x2:
            x1, x2, y1, y2 = x2, x1, y2, y1
        overlap = max(0.0, min(float(x2), right) - max(float(x1), left))
        slope = abs(float(y2 - y1)) / max(float(x2 - x1), 1.0)
        mean_y = 0.5 * (float(y1) + float(y2))
        height_fraction = (ground_y - mean_y) / img.shape[0]
        if overlap >= 0.12 * span and slope <= 0.10 and 0.035 <= height_fraction <= 0.115:
            tape_candidates.append((mean_y, -overlap, (x1, y1, x2, y2)))
    if tape_candidates:
        service_points = cv2.perspectiveTransform(
            np.float32(
                [
                    [
                        [0.0, NET_Y - SERVICE_FROM_NET],
                        [COURT_W, NET_Y - SERVICE_FROM_NET],
                        [0.0, NET_Y + SERVICE_FROM_NET],
                        [COURT_W, NET_Y + SERVICE_FROM_NET],
                    ]
                ]
            ),
            H,
        )[0]

        def service_distance(candidate) -> float:
            mean_y, _negative_overlap, (x1, _y1, x2, _y2) = candidate
            image_x = 0.5 * (x1 + x2)
            distances = []
            for start, end in (service_points[:2], service_points[2:]):
                ratio = (image_x - start[0]) / max(end[0] - start[0], 1e-6)
                distances.append(abs(mean_y - (start[1] + ratio * (end[1] - start[1]))))
            return min(distances)

        if tape_extent:
            # Default-off (TENNIS_CAMERA_NET_TAPE_EXTENT): a tape that projects onto a service
            # line is measured beyond the service line's ends instead of being rejected.
            beyond = measure_tape_beyond_service_line(
                img, H, tape_candidates, support=support, evidence=extent_evidence
            )
            if beyond is not None:
                if extent_evidence is not None:
                    extent_evidence["used"] = True
                return beyond
        # Reject known painted court lines before selecting the upper edge of the net mesh.
        tape_candidates = [
            candidate
            for candidate in tape_candidates
            if service_distance(candidate) > 0.012 * img.shape[0]
        ]
        if not tape_candidates:
            return None

        def line_y(candidate, image_x: float) -> float:
            _mean_y, _negative_overlap, (x1, y1, x2, y2) = candidate
            ratio = (image_x - float(x1)) / max(float(x2 - x1), 1.0)
            return float(y1) + ratio * float(y2 - y1)

        def compatible(first, second) -> bool:
            first_line, second_line = first[2], second[2]
            overlap_left = max(float(first_line[0]), float(second_line[0]))
            overlap_right = min(float(first_line[2]), float(second_line[2]))
            if overlap_right >= overlap_left:
                probe = np.linspace(overlap_left, overlap_right, 3)
                delta = np.median([abs(line_y(first, x) - line_y(second, x)) for x in probe])
                return bool(delta <= 8.0)
            if first_line[2] < second_line[0]:
                gap = float(second_line[0] - first_line[2])
                boundary_x = 0.5 * float(first_line[2] + second_line[0])
            else:
                gap = float(first_line[0] - second_line[2])
                boundary_x = 0.5 * float(second_line[2] + first_line[0])
            return (
                gap <= 0.15 * span
                and abs(line_y(first, boundary_x) - line_y(second, boundary_x)) <= 12.0
            )

        groups = []
        for seed in tape_candidates:
            group = [seed]
            changed = True
            while changed:
                changed = False
                for candidate in tape_candidates:
                    if candidate in group:
                        continue
                    if any(compatible(candidate, member) for member in group):
                        group.append(candidate)
                        changed = True
            groups.append(group)

        def group_score(group) -> tuple[float, float, float]:
            covered_left = min(max(float(row[2][0]), left) for row in group)
            covered_right = max(min(float(row[2][2]), right) for row in group)
            support = sum(-float(row[1]) for row in group)
            return covered_right - covered_left, support, -float(np.mean([row[0] for row in group]))

        group_scores = [(group_score(group), group) for group in groups]
        widest = max(score[0] for score, _group in group_scores)
        near_full_coverage = [
            (score, group) for score, group in group_scores if score[0] >= 0.95 * widest
        ]
        selected = max(
            near_full_coverage,
            key=lambda item: (item[0][2], item[0][1]),
        )[1]
        visible_left = max(min(float(row[2][0]) for row in selected), left)
        visible_right = min(max(float(row[2][2]) for row in selected), right)
        if visible_right - visible_left < 0.35 * span:
            return None

        coefficients = (
            fit_net_top_envelope(selected, visible_left, visible_right)
            if prefer_top_envelope
            else None
        )
        if coefficients is None:
            coefficients = fit_connected_net_lines(selected)
        if coefficients is None:
            return None
        if prefer_top_envelope and tape_measurement == "connected_pixels":
            measured = _fit_visible_net_tape_top(
                img, coefficients, visible_left, visible_right, service_points
            )
            if measured is None:
                return None
            coefficients, visible_left, visible_right = measured
        sample_xs = np.linspace(visible_left, visible_right, 9)
        sample_ys = np.polyval(coefficients, sample_xs).tolist()
        ground_rows = np.interp(
            sample_xs,
            np.sort(court[:, 0]),
            court[np.argsort(court[:, 0]), 1],
        )
        image_to_court = np.linalg.inv(H)
        ground_pixels = [
            [sample_x, ground_row]
            for sample_x, ground_row in zip(sample_xs, ground_rows, strict=True)
        ]
        court_points = cv2.perspectiveTransform(
            np.float32([ground_pixels]),
            image_to_court,
        )[0]
        return [
            (
                float(court_point[0]),
                net_height_at_x(float(court_point[0]), support),
                float(sample_x),
                float(ground_row),
                sample_y,
            )
            for court_point, sample_x, ground_row, sample_y in zip(
                court_points,
                sample_xs,
                ground_rows,
                sample_ys,
                strict=True,
            )
        ]

    if prefer_top_envelope and tape_measurement == "connected_pixels":
        # Isolated bright columns do not establish a connected tape boundary.
        return None

    search_height = max(60, round(0.12 * img.shape[0]))
    out = []
    for (court_x, _), (gx, gy) in zip(pts, gnd, strict=True):
        xi, yi = int(round(gx)), int(round(gy))
        if not (10 <= xi < img.shape[1] - 10 and 30 <= yi < img.shape[0] - 5):
            continue
        col = gray[max(0, yi - search_height) : yi + 3, max(0, xi - 2) : xi + 3].mean(axis=1)
        # net band = bright run just above ground; find its top edge scanning upward
        bright = col > np.percentile(col, 70) + 5
        # walk up from the bottom until bright run ends
        j = len(col) - 1
        while j > 0 and not bright[j]:
            j -= 1
        top = j
        while top > 0 and bright[top]:
            top -= 1
        h_px = (len(col) - 1) - top
        if 0.008 * img.shape[0] <= h_px <= 0.12 * img.shape[0]:
            court_x = float(court_x)
            out.append(
                (
                    court_x,
                    net_height_at_x(court_x, support),
                    float(gx),
                    float(gy),
                    float(gy - h_px),
                )
            )
    return out if len(out) >= 2 else None


#: Model-shaped tape search (camera-washington-20261102). At Washington (a low main camera) the
#: far service line projects onto the net tape, so ``measure_net_band``'s service-line rejection
#: removes the real tape's Hough segments and the group left is net-mesh diagonals: a slanted
#: cord, refused on net residual. Here the tape top is searched as ONE curve of the physical
#: cord's shape: at each court x along the net its height above the projected net ground line is
#: ``k * (1 + t * u) * s(x) * z(x)``, where ``s`` is the local horizontal image scale (px/m)
#: along the net, ``z`` the regulation cord height, ``u`` in [-1, 1] across the court and ``k``
#: the vertical-to-horizontal scale ratio. A curve scores the median, over every visible column,
#: of a thin-bright-band response (the tape: brighter than both the scene above and the mesh
#: below) near its row; a mesh diagonal covers only part of the span along that shape, a long
#: one-sided edge (a wall base) has no darker side below, and a service line stops at the singles
#: lines, so the curve must also be supported in the doubles alleys.
TAPE_PROFILE_SOURCE = "observed_tape_profile_top"
TAPE_PROFILE_HEIGHT_FRACTION = (0.02, 0.15)  # centre tape height above ground, of image height
TAPE_PROFILE_TILT = np.linspace(-0.15, 0.15, 31)
TAPE_PROFILE_BAND_FRACTION = 0.055  # tape thickness over the centre net height (5 cm / 91.4 cm)
TAPE_PROFILE_BAND_PX = (2, 8)  # tape thickness bounds in px
TAPE_PROFILE_SLACK_PX = 2  # the located curve may miss the real edge by this much per column
TAPE_PROFILE_MIN_EDGE = 12.0  # band response (grey levels) of a supported column
TAPE_PROFILE_MIN_SUPPORT = 0.6  # share of visible columns supported, overall and in the alleys
TAPE_PROFILE_MIN_VISIBLE = 0.35  # share of the court width at the net inside the picture
TAPE_PROFILE_MIN_SAMPLES = 6  # of the nine samples, each the median of its supported columns


def tape_band_response(gray: np.ndarray, band: int, *, one_sided: bool = False) -> np.ndarray:
    """Per pixel: mean of rows y+1..y+band minus the brighter of the ``band`` rows above y+1 and
    the ``band`` rows below the band (a bright band whose top edge is at row y). ``one_sided``
    compares with the rows above only (the top edge itself, whatever the band's thickness)."""
    height = gray.shape[0]
    box = cv2.blur(gray, (1, band), anchor=(0, 0))  # mean of rows y..y+band-1
    out = np.full_like(gray, -255.0)
    lo, hi = band + 1, height - 2 * band - 1
    inside = box[lo + 1 : hi + 1]
    above = box[lo - band : hi - band]
    below = box[lo + band + 1 : hi + band + 1]
    out[lo:hi] = inside - (above if one_sided else np.maximum(above, below))
    return out


def measure_net_band_profile(
    img: np.ndarray,
    H: np.ndarray,
    *,
    support: str = NET_SUPPORT,
    evidence: dict | None = None,
    span: tuple[float, float] = (0.0, COURT_W),
):
    """Measure the tape top with a cord-shaped search across the whole net (no Hough grouping).

    ``H`` maps court to image. Two steps:

    1. Locate: among curves of the physical cord's shape (see the constants above), the one whose
       columns best show a thin bright band (the tape) within ``TAPE_PROFILE_SLACK_PX`` rows, by
       the median over all visible columns. It must be supported across the court and in the
       doubles alleys, where a far service line that projects onto the tape (a low camera,
       Washington) does not continue.
    2. Measure: in each supported column the strongest top edge within the slack of the curve;
       each of nine samples across the visible doubles width is the median of its supported
       columns, so the samples are measured pixels, not the model curve.

    Returns ``measure_net_band``'s format ``(court_x, net_height_m, image_x, ground_y, top_y)``
    or None. ``evidence`` (optional dict) receives the scores.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    height, width = gray.shape
    court_x = np.linspace(span[0], span[1], 161)
    ground = cv2.perspectiveTransform(
        np.float32([np.c_[court_x, np.full_like(court_x, NET_Y)]]), np.asarray(H, float)
    )[0].astype(float)
    if not np.isfinite(ground).all():
        return None
    inside = (ground[:, 0] >= 10) & (ground[:, 0] < width - 10) & (ground[:, 1] < height)
    if inside.mean() < TAPE_PROFILE_MIN_VISIBLE:
        return None
    scale = np.linalg.norm(np.gradient(ground, court_x, axis=0), axis=1)
    cord = np.asarray([net_height_at_x(float(x), support) for x in court_x])
    unit = scale * cord  # tape height in px per unit k
    centre = len(court_x) // 2
    low, high = (fraction * height for fraction in TAPE_PROFILE_HEIGHT_FRACTION)
    heights = np.arange(math.floor(low), math.ceil(high) + 1, 1.0)
    ks = heights / max(unit[centre], 1e-6)
    u = (court_x - COURT_W / 2.0) / (COURT_W / 2.0)
    xs = np.round(ground[inside, 0]).astype(int)
    alley = ((court_x < SINGLES_INSET) | (court_x > COURT_W - SINGLES_INSET))[inside]
    rows = (
        ground[None, None, inside, 1]
        - ks[:, None, None]
        * (1.0 + TAPE_PROFILE_TILT[None, :, None] * u[None, None, inside])
        * unit[None, None, inside]
    )
    slack = np.ones((2 * TAPE_PROFILE_SLACK_PX + 1, 1), np.uint8)
    responses = {
        band: tape_band_response(gray, band)
        for band in range(TAPE_PROFILE_BAND_PX[0], TAPE_PROFILE_BAND_PX[1] + 1)
    }
    loose = {band: cv2.dilate(response, slack) for band, response in responses.items()}
    band_of_height = np.clip(
        np.round(TAPE_PROFILE_BAND_FRACTION * heights), *TAPE_PROFILE_BAND_PX
    ).astype(int)
    yi = np.round(rows).astype(int)
    margin = 2 * TAPE_PROFILE_BAND_PX[1] + 2 + TAPE_PROFILE_SLACK_PX
    valid = (yi >= margin) & (yi < height - margin)
    values = np.stack(
        [
            loose[int(band_of_height[index])][np.clip(yi[index], 0, height - 1), xs[None, :]]
            for index in range(len(heights))
        ]
    )
    values = np.where(valid, values, -255.0)
    score = np.minimum(
        np.median(values, axis=2),
        np.median(values[..., alley], axis=2) if alley.any() else -255.0,
    )
    best_k, best_t = np.unravel_index(int(np.argmax(score)), score.shape)
    best = float(score[best_k, best_t])
    supported = values[best_k, best_t] >= TAPE_PROFILE_MIN_EDGE
    support_all = float(np.mean(supported))
    support_alley = float(np.mean(supported[alley])) if alley.any() else 0.0
    found = {
        "edge_median": round(best, 2),
        "support": round(support_all, 3),
        "alley_support": round(support_alley, 3),
        "centre_height_px": float(heights[best_k]),
        "tilt": round(float(TAPE_PROFILE_TILT[best_t]), 3),
    }
    if evidence is not None:
        evidence.update(found)
    if best < TAPE_PROFILE_MIN_EDGE or min(support_all, support_alley) < TAPE_PROFILE_MIN_SUPPORT:
        return None
    # Measure: the strongest top edge within the slack of the located curve, in each column
    # whose band response supports the curve.
    raw = tape_band_response(gray, int(band_of_height[best_k]), one_sided=True)
    located = yi[best_k, best_t]
    offsets = np.arange(-TAPE_PROFILE_SLACK_PX, TAPE_PROFILE_SLACK_PX + 1)
    window = raw[np.clip(located[None, :] + offsets[:, None], 0, height - 1), xs[None, :]]
    # Row y is the last row above the band; the tape's top boundary lies between y and y + 1.
    measured = located + offsets[np.argmax(window, axis=0)] + 0.5
    column_ok = values[best_k, best_t] >= TAPE_PROFILE_MIN_EDGE
    visible_x = court_x[inside]
    ground_inside = ground[inside]
    edges = np.linspace(visible_x[0], visible_x[-1], 10)
    observations = []
    for left_edge, right_edge in zip(edges[:-1], edges[1:], strict=True):
        members = (visible_x >= left_edge) & (visible_x <= right_edge) & column_ok
        span = (visible_x >= left_edge) & (visible_x <= right_edge)
        if members.sum() < max(2, 0.5 * span.sum()):
            continue
        x = float(np.median(visible_x[members]))
        observations.append(
            (
                x,
                net_height_at_x(x, support),
                float(np.interp(x, visible_x, ground_inside[:, 0])),
                float(np.interp(x, visible_x, ground_inside[:, 1])),
                float(np.median(measured[members])),
            )
        )
    if evidence is not None:
        evidence["samples"] = len(observations)
    return observations if len(observations) >= TAPE_PROFILE_MIN_SAMPLES else None


#: Rescue route (``TENNIS_CAMERA_TAPE_RESCUE=off|profile``, default ``off``). With ``profile``, a
#: point that the ordinary Hough route leaves without a direct camera (no observation, no focal,
#: or refused by the direct qualification) is measured once more with
#: :func:`measure_net_band_profile` on the same anchor frame. The net alone constrains focal
#: weakly (a 1 px tape bias moves the net-solved focal several-fold; a first version that solved
#: focal from the profile tape accepted 10 m cameras whose 2 m poles drew 1.5x a player's height),
#: so the rescued camera takes its focal from the ground homography's own square-pixel
#: self-calibration (:func:`intrinsic_projection_from_ground`) and the measured tape is an
#: independent witness: the camera is accepted only if the tape reprojects within the unchanged
#: direct-camera net residual (8 px), the ground checks pass, and the implied camera distance is
#: plausible (:func:`focal_geometry_check`, whatever ``TENNIS_CAMERA_FOCAL_CHECK`` says). It never
#: touches a point the Hough route already qualifies.
TAPE_RESCUE_ENV = "TENNIS_CAMERA_TAPE_RESCUE"
TAPE_RESCUE_MODES = ("off", "profile", "witnessed")


def tape_rescue_mode() -> str:
    mode = os.environ.get(TAPE_RESCUE_ENV, "off").strip().lower() or "off"
    if mode not in TAPE_RESCUE_MODES:
        raise ValueError(f"{TAPE_RESCUE_ENV} must be one of {TAPE_RESCUE_MODES}, not {mode!r}")
    return mode


def rescue_projection_from_tape_profile(
    image: np.ndarray,
    homography: np.ndarray,
    *,
    w: int,
    h: int,
    support: str = NET_SUPPORT,
) -> tuple[np.ndarray | None, list | None, dict]:
    """Rescue route for one point: (projection or None, observations, evidence)."""
    profile: dict = {}
    observations = measure_net_band_profile(image, homography, support=support, evidence=profile)
    evidence: dict = {"profile": profile}
    if observations is None:
        return None, None, {**evidence, "reason": "no_profile_tape"}
    solved = intrinsic_projection_from_ground(homography, w=w, h=h)
    if solved is None:
        return None, observations, {**evidence, "reason": "no_homography_focal"}
    projection, focal = solved
    check = focal_geometry_check(homography, focal)
    evidence["focal_px"] = float(focal)
    evidence["focal_check"] = check
    if not check["plausible"]:
        return None, observations, {**evidence, "reason": "focal_implausible"}
    ground_residual, net_residual = calibration_residuals(
        projection, homography, observations, support
    )
    consistency = net_reprojection_check(projection, homography)
    evidence.update(
        {
            "ground_residual_px": float(ground_residual),
            "net_residual_px": float(net_residual) if np.isfinite(net_residual) else None,
            "ground_check_px": float(consistency["ground_err_px"]),
            "minimum_net_height_px": float(min(consistency["net_px"])),
        }
    )
    accepted = (
        consistency["ground_err_px"] <= 0.5
        and ground_residual <= 0.5
        and np.isfinite(net_residual)
        and net_residual <= 8.0
        and min(consistency["net_px"]) >= 3
    )
    evidence["reason"] = "direct" if accepted else "tape_witness_rejected"
    return (projection if accepted else None), observations, evidence


# ``TENNIS_CAMERA_TAPE_RESCUE=witnessed`` (camera-anchor-witness-20261102): ``profile`` plus two
# checks on the rescue's own anchor frame, both independent of the court solver and of the
# rescue's nine tape samples. camera-washington's blind read found rescued cameras wrong mostly
# because the anchor sat a few px to one band off the paint (the Hough refusal used to hide weak
# anchors) or the cord left the tape at one end (the 8 px RMS tolerates it). Pre-registration:
# cv/experiments/camera_anchor_witness/PREREG.md; thresholds set on development cases only.
#: Eight painted ground lines (court metres). The net is excluded, and so is the far service line:
#: at a low camera it projects onto the net tape (Washington), so its peak is the tape.
WITNESS_LINES_M = (
    ("near_baseline", (0.0, 0.0), (COURT_W, 0.0)),
    ("far_baseline", (0.0, COURT_L), (COURT_W, COURT_L)),
    ("left_doubles", (0.0, 0.0), (0.0, COURT_L)),
    ("right_doubles", (COURT_W, 0.0), (COURT_W, COURT_L)),
    ("left_singles", (SINGLES_INSET, 0.0), (SINGLES_INSET, COURT_L)),
    ("right_singles", (COURT_W - SINGLES_INSET, 0.0), (COURT_W - SINGLES_INSET, COURT_L)),
    ("near_service", (SINGLES_INSET, NET_Y - 6.40), (COURT_W - SINGLES_INSET, NET_Y - 6.40)),
    ("centre_service", (COURT_W / 2, NET_Y - 6.40), (COURT_W / 2, NET_Y + 6.40)),
)
WITNESS_LINE_SAMPLES = 32
WITNESS_REACH_PX = 12.0  # paint search half-width at 1080 rows
WITNESS_RESPONSE_MIN = 12.0  # camera_alignment_audit.RESP_MIN
WITNESS_HALF_SUPPORT = 0.5
WITNESS_MIN_HALVES = 8
WITNESS_CORD_REACH_PX = 6.0  # cord-end tape search half-width at 1080 rows
WITNESS_CORD_SUPPORT = 0.4
WITNESS_CORD_ENDS_M = ((0.0, 2.74), (COURT_W - 2.74, COURT_W))
#: Frozen on development cases (PREREG threshold rule; FROZEN.json in the lane's artifacts).
WITNESS_ANCHOR_STATISTIC = "half"
WITNESS_ANCHOR_MAX_PX = 3.5
WITNESS_CORD_MAX_PX = 4.5


def painted_line_response(image: np.ndarray) -> np.ndarray:
    """White top-hat gated by low saturation (same as ``camera_alignment_audit.line_response``;
    the structuring element scales with picture height, 15 px at 1080)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    k = max(5, int(round(15 * image.shape[0] / 1080)))
    response = cv2.morphologyEx(
        gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    ).astype(np.float32)
    response[hsv[..., 1] > 110] = 0.0
    return cv2.GaussianBlur(response, (0, 0), 1.2)


def _profile_peak(values: np.ndarray, offsets: np.ndarray, minimum: float) -> float | None:
    j = int(np.argmax(values))
    if values[j] < minimum:
        return None
    shift = 0.0
    if 0 < j < len(values) - 1:
        denom = values[j - 1] - 2 * values[j] + values[j + 1]
        if abs(denom) > 1e-6:
            shift = float(np.clip(0.5 * (values[j - 1] - values[j + 1]) / denom, -0.5, 0.5))
    return float(offsets[j] + shift * (offsets[1] - offsets[0]))


def anchor_paint_residual(image: np.ndarray, homography: np.ndarray) -> dict:
    """Per painted ground line half: median signed offset (px at 1080 rows) from the model line
    to the strongest painted-line response within ``WITNESS_REACH_PX`` along its normal.

    ``homography`` maps court -> image. Returns the per-half offsets, ``half`` (max |offset| over
    measured halves), ``line`` (same over whole lines) and ``measured_halves``.
    """
    height, width = image.shape[:2]
    scale = height / 1080.0
    response = painted_line_response(image)
    reach = WITNESS_REACH_PX * scale
    offsets = np.arange(-math.ceil(reach), math.ceil(reach) + 1, 1.0)
    margin = 10.0
    homography = np.asarray(homography, float)
    halves: dict[str, float | None] = {}
    lines: dict[str, float | None] = {}
    for name, a, b in WITNESS_LINES_M:
        t = np.linspace(0.0, 1.0, WITNESS_LINE_SAMPLES)
        court = np.c_[a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
        pixels = cv2.perspectiveTransform(np.float32([court]), homography)[0].astype(float)
        found: list[list[float]] = [[], []]
        seen = [0, 0]
        for i in range(len(pixels)):
            p = pixels[i]
            tangent = pixels[min(i + 1, len(pixels) - 1)] - pixels[max(i - 1, 0)]
            norm = float(np.hypot(*tangent))
            if not np.isfinite(p).all() or norm < 1e-6:
                continue
            normal = np.array([-tangent[1], tangent[0]]) / norm
            ends = p[None, :] + np.array([[-reach], [reach]]) * normal[None, :]
            if not (
                (ends[:, 0] >= margin).all()
                and (ends[:, 0] < width - margin).all()
                and (ends[:, 1] >= margin).all()
                and (ends[:, 1] < height - margin).all()
            ):
                continue
            half = 0 if i < len(pixels) // 2 else 1
            seen[half] += 1
            xs = (p[0] + offsets * normal[0]).astype(np.float32)
            ys = (p[1] + offsets * normal[1]).astype(np.float32)
            values = cv2.remap(
                response, xs[None, :], ys[None, :], cv2.INTER_LINEAR, borderValue=0.0
            )[0]
            peak = _profile_peak(values, offsets, WITNESS_RESPONSE_MIN)
            if peak is not None:
                found[half].append(peak / scale)
        for half in (0, 1):
            ok = seen[half] and len(found[half]) >= WITNESS_HALF_SUPPORT * seen[half]
            halves[f"{name}:{half}"] = float(np.median(found[half])) if ok and found[half] else None
        both = found[0] + found[1]
        lines[name] = (
            float(np.median(both))
            if sum(seen) and len(both) >= WITNESS_HALF_SUPPORT * sum(seen)
            else None
        )
    measured = [abs(v) for v in halves.values() if v is not None]
    measured_lines = [abs(v) for v in lines.values() if v is not None]
    return {
        "halves": {k: (None if v is None else round(v, 2)) for k, v in halves.items()},
        "lines": {k: (None if v is None else round(v, 2)) for k, v in lines.items()},
        "measured_halves": len(measured),
        "half": round(max(measured), 2) if measured else None,
        "line": round(max(measured_lines), 2) if measured_lines else None,
    }


def cord_end_offsets(image: np.ndarray, P: np.ndarray, support: str = NET_SUPPORT) -> dict:
    """Signed offset (px at 1080 rows) from the projected cord to the tape's top edge in each
    outer quarter of the net, searched ``WITNESS_CORD_REACH_PX`` around the cord per column with
    :func:`tape_band_response`; ``None`` for an end in the picture without enough support,
    ``"outside"`` for an end not in the picture."""
    height, width = image.shape[:2]
    scale = height / 1080.0
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0)
    centre = project(
        P,
        [[COURT_W / 2, NET_Y, 0.0], [COURT_W / 2, NET_Y, net_height_at_x(COURT_W / 2, support)]],
    )
    centre_px = float(abs(centre[0, 1] - centre[1, 1]))
    band = int(np.clip(round(TAPE_PROFILE_BAND_FRACTION * centre_px), *TAPE_PROFILE_BAND_PX))
    response = tape_band_response(gray, band)
    reach = int(math.ceil(WITNESS_CORD_REACH_PX * scale))
    out: dict = {"band_px": band}
    for side, (lo, hi) in zip(("left", "right"), WITNESS_CORD_ENDS_M, strict=True):
        court_x = np.linspace(lo, hi, 80)
        cord = project(
            P,
            np.c_[
                court_x,
                np.full_like(court_x, NET_Y),
                [net_height_at_x(float(x), support) for x in court_x],
            ],
        )
        order = np.argsort(cord[:, 0])
        cord = cord[order]
        columns = np.arange(math.ceil(cord[0, 0]), math.floor(cord[-1, 0]) + 1)
        columns = columns[(columns >= 10) & (columns < width - 10)]
        if not len(columns):
            out[side] = "outside"
            continue
        rows = np.interp(columns, cord[:, 0], cord[:, 1])
        inside = (rows - reach - 1 >= 2 * band + 2) & (rows + reach + 1 < height - 2 * band - 2)
        if inside.mean() < 0.5:
            out[side] = "outside"
            continue
        columns, rows = columns[inside], rows[inside]
        found = []
        for x, y in zip(columns, rows, strict=True):
            # row r scores a band whose top boundary is at r + 0.5
            candidates = np.arange(int(round(y - 0.5)) - reach, int(round(y - 0.5)) + reach + 1)
            values = response[candidates, int(x)]
            j = int(np.argmax(values))
            if values[j] >= TAPE_PROFILE_MIN_EDGE:
                found.append(candidates[j] + 0.5 - y)
        out[f"{side}_support"] = round(len(found) / len(columns), 3)
        out[side] = (
            round(float(np.median(found)) / scale, 2)
            if len(found) >= WITNESS_CORD_SUPPORT * len(columns)
            else None
        )
    return out


def rescue_witness(
    image: np.ndarray,
    homography: np.ndarray,
    P: np.ndarray,
    *,
    support: str = NET_SUPPORT,
    anchor_max_px: float | None = None,
    cord_max_px: float | None = None,
    statistic: str | None = None,
) -> tuple[bool, dict]:
    """The ``witnessed`` checks for one rescued camera: (passed, evidence)."""
    anchor_max_px = WITNESS_ANCHOR_MAX_PX if anchor_max_px is None else anchor_max_px
    cord_max_px = WITNESS_CORD_MAX_PX if cord_max_px is None else cord_max_px
    statistic = WITNESS_ANCHOR_STATISTIC if statistic is None else statistic
    anchor = anchor_paint_residual(image, homography)
    cord = cord_end_offsets(image, P, support)
    value = anchor[statistic]
    anchor_ok = (
        anchor["measured_halves"] >= WITNESS_MIN_HALVES
        and value is not None
        and value <= anchor_max_px
    )
    ends = [cord[side] for side in ("left", "right") if cord[side] != "outside"]
    cord_ok = bool(ends) and all(e is not None and abs(e) <= cord_max_px for e in ends)
    reason = (
        "passed" if anchor_ok and cord_ok else ("anchor_paint" if not anchor_ok else "cord_end")
    )
    return anchor_ok and cord_ok, {
        "anchor": anchor,
        "cord": cord,
        "thresholds": {"statistic": statistic, "anchor_px": anchor_max_px, "cord_px": cord_max_px},
        "reason": reason,
    }


#: RESEARCH-ONLY (camera-collapse reopen R1, 2026-11-11): the kept rescue route is
#: ``TENNIS_CAMERA_TAPE_RESCUE=witnessed``. This switch (and ``TENNIS_CAMERA_NET_TAPE_WITNESS``)
#: is not equivalent to it (different points rescued on Swiatek-Inglis, Shelton-Humbert,
#: Nakashima-Bautista Agut) and carries no downstream evidence; do not put it in a run pin.
#:
#: ``TENNIS_CAMERA_NET_TAPE_EXTENT=off|on|verify|extent_verify`` (camera-collapse-20261111,
#: default ``off``; flags-closeout REPORT_R2 §4 items 1-2). In a high camera far behind the
#: baseline the net tape projects onto the far service line, so ``measure_net_band``'s
#: painted-line rejection deletes the real tape and the back wall / far baseline is measured
#: instead (Moutet-Hijikata, Starodubtseva-Frech; 11 of 12 sampled fallback-heavy matches).
#:
#: ``on`` (item 1, *extent*): a near-service-line Hough candidate is kept when it runs past the
#: service line's image ends (the tape runs post to post, 12.8 m; the service line stops at the
#: singles lines, 8.23 m) and lies near the tape the ground-homography intrinsic camera predicts.
#: The tape is then measured only in the columns beyond the service line's ends, and those
#: samples witness the intrinsic camera through the unchanged direct gate (net residual <= 8 px,
#: plus a plausible camera distance). ``extent_solve`` solves focal from the samples instead
#: (R2's literal wording; ill-conditioned in these views, kept for comparison).
#: ``verify`` (item 2): a point the Hough route leaves without a direct camera takes the
#: intrinsic-ground camera when its projected cord lands on an observed tape edge within the
#: direct gate (8 px) over most of the visible net and of its alleys, its distance is plausible
#: and it reprojects within 8 px. ``extent_verify`` runs both. A point the default route
#: qualifies is never changed.
NET_TAPE_EXTENT_ENV = "TENNIS_CAMERA_NET_TAPE_EXTENT"
NET_TAPE_EXTENT_MODES = ("off", "on", "extent_solve", "verify", "extent_verify")
TAPE_EXTENT_SOURCE = "observed_tape_beyond_service_line"
TAPE_VERIFY_SOURCE = "verified_intrinsic_tape"
TAPE_GAP_FACTOR = 3.0
TAPE_EXTENT_PREDICTION_PX = 12.0  # candidate to intrinsic-predicted tape, at 1080 rows
TAPE_EXTENT_MARGIN_PX = 8.0  # columns this far past the service line's image ends, at 1080
TAPE_EXTENT_SLACK_PX = 3.0  # tape edge search around the candidate line, at 1080
TAPE_EXTENT_MIN_SAMPLES = 4
TAPE_VERIFY_REACH_PX = 8.0  # the direct gate
TAPE_VERIFY_MIN_SUPPORT = 0.6  # of visible cord columns, overall and beyond the singles lines


#: ``TENNIS_CAMERA_RESCUE_SHARED=include|exclude`` (camera-collapse-20261111, default
#: ``include`` = unchanged). With ``exclude`` a point camera certified by a rescue route (tape
#: profile, extent or verify) keeps its own camera but is left out of match-wide estimates: the
#: shared-net / intrinsic fallback cameras of the other points (built as with the rescue off),
#: the shared camera centre and the match rig prior. camera-anchor-witness found that rescued cameras
#: moving the shared centre lost Hawk-Eye-matched strikes on clips they never touched (897 -> 878).
RESCUE_SHARED_ENV = "TENNIS_CAMERA_RESCUE_SHARED"


#: ``TENNIS_CAMERA_RESCUE_SHARED=exclude``: the point cameras as with the rescue off, written next
#: to ``camera_P_per_point.npz`` when a rescue route certified any camera. The expansion expands
#: it too and the shared centre fits on it, so a rescue changes only its own points.
UNRESCUED_POINT_CAMERA = "camera_P_per_point_unrescued_v1.npz"


def write_point_cameras(
    path,
    Ps: dict,
    sources: dict,
    ancestry: dict,
    direct_pts: set,
    net_observations: dict,
    net_observation_sources: dict,
    reference_frames: dict,
    homographies: dict,
    net_support: str,
) -> list[int]:
    """Write one ``camera_P_per_point.npz``-shaped file; returns the ordered points."""
    ordered = sorted(Ps)
    residuals = {
        point: calibration_residuals(
            Ps[point],
            homographies[point],
            net_observations.get(point),
            net_support,
        )
        for point in ordered
    }
    reliable = {
        point: (
            sources[point] == "direct"
            and residuals[point][0] <= 4.0
            and np.isfinite(residuals[point][1])
            and residuals[point][1] <= 8.0
        )
        for point in ordered
    }
    confidence = {
        point: (
            float(np.exp(-residuals[point][0] / 4.0 - residuals[point][1] / 8.0))
            if reliable[point]
            else 0.25
            if "fallback" in sources[point]
            else 0.0
        )
        for point in ordered
    }
    net_cord_xy = np.full((len(ordered), 9, 2), np.nan, dtype=float)
    net_cord_valid = np.zeros(len(ordered), dtype=bool)
    for index, point in enumerate(ordered):
        observations = net_observations.get(point)
        if not observations:
            continue
        observed = np.asarray([[row[2], row[4]] for row in observations], dtype=float)
        if observed.shape != (9, 2) or not np.isfinite(observed).all():
            continue
        net_cord_xy[index] = observed
        net_cord_valid[index] = net_source_is_tape_top(
            net_observation_sources.get(point, "unavailable")
        )
    np.savez_compressed(
        path,
        pts=np.array(ordered),
        P=np.stack([Ps[p] for p in ordered]),
        source=np.array([sources[p] for p in ordered]),
        direct_pts=np.array(sorted(direct_pts)),
        reliable=np.array([reliable[p] for p in ordered], dtype=bool),
        ground_residual_px=np.array([residuals[p][0] for p in ordered], dtype=float),
        net_residual_px=np.array([residuals[p][1] for p in ordered], dtype=float),
        confidence=np.array([confidence[p] for p in ordered], dtype=float),
        fallback_ancestry=np.array([json.dumps(ancestry[p]) for p in ordered]),
        frame_scope=np.repeat("point_static", len(ordered)),
        reference_frame=np.array([reference_frames.get(p, "") for p in ordered]),
        net_cord_xy=net_cord_xy,
        net_cord_valid=net_cord_valid,
        net_cord_source=np.array(
            [net_observation_sources.get(point, "unavailable") for point in ordered]
        ),
    )
    return ordered


def rescued_net_sources() -> frozenset[str]:
    return frozenset({TAPE_PROFILE_SOURCE, TAPE_EXTENT_SOURCE, TAPE_VERIFY_SOURCE})


def rescue_shared_mode() -> str:
    mode = os.environ.get(RESCUE_SHARED_ENV, "include").strip().lower() or "include"
    if mode not in ("include", "exclude"):
        raise ValueError(f"{RESCUE_SHARED_ENV} must be include or exclude, not {mode!r}")
    return mode


NET_TAPE_WITNESS_ENV = "TENNIS_CAMERA_NET_TAPE_WITNESS"


def net_tape_witness_mode() -> str:
    """``on`` adds :func:`rescue_witness` to every camera ``TENNIS_CAMERA_NET_TAPE_EXTENT`` adds.

    Research-only, like ``TENNIS_CAMERA_NET_TAPE_EXTENT``: the kept route is
    ``TENNIS_CAMERA_TAPE_RESCUE=witnessed`` (camera-collapse reopen R1).
    """
    mode = os.environ.get(NET_TAPE_WITNESS_ENV, "off").strip().lower() or "off"
    if mode not in ("off", "on"):
        raise ValueError(f"{NET_TAPE_WITNESS_ENV} must be off or on, not {mode!r}")
    return mode


def net_tape_extent_mode() -> str:
    mode = os.environ.get(NET_TAPE_EXTENT_ENV, "off").strip().lower() or "off"
    if mode not in NET_TAPE_EXTENT_MODES:
        raise ValueError(
            f"{NET_TAPE_EXTENT_ENV} must be one of {NET_TAPE_EXTENT_MODES}, not {mode!r}"
        )
    return mode


def _cord_points(P: np.ndarray, court_x: np.ndarray, support: str) -> np.ndarray:
    return project(
        P,
        np.c_[
            court_x,
            np.full_like(court_x, NET_Y),
            [net_height_at_x(float(x), support) for x in court_x],
        ],
    )


def measure_tape_beyond_service_line(
    img: np.ndarray,
    H: np.ndarray,
    candidates: list,
    *,
    support: str = NET_SUPPORT,
    evidence: dict | None = None,
) -> list | None:
    """Extent route for ``measure_net_band``: tape samples outside a coinciding service line.

    ``candidates`` are ``measure_net_band``'s windowed Hough candidates ``(mean_y, -overlap,
    (x1, y1, x2, y2))``. Returns observations in ``measure_net_band``'s format, or None when no
    service line coincides with a long candidate near the predicted tape (the caller then runs
    its default route unchanged).
    """
    height, width = img.shape[:2]
    scale = height / 1080.0
    solved = intrinsic_projection_from_ground(H, w=width, h=height)
    if solved is None:
        return None
    predicted, _ = solved
    band = 0.012 * height
    lines = []
    for depth in (NET_Y - SERVICE_FROM_NET, NET_Y + SERVICE_FROM_NET):
        ends = cv2.perspectiveTransform(
            np.float32([[[SINGLES_INSET, depth], [COURT_W - SINGLES_INSET, depth]]]), H
        )[0].astype(float)
        lines.append(ends[np.argsort(ends[:, 0])])
    cord_x = np.linspace(NET_POST_X[0], NET_POST_X[1], 321)
    cord = _cord_points(predicted, cord_x, support)
    if not np.isfinite(cord).all():
        return None
    order = np.argsort(cord[:, 0])

    def predicted_row(x: float) -> float:
        return float(np.interp(x, cord[order, 0], cord[order, 1]))

    def line_row(ends: np.ndarray, x: float) -> float:
        ratio = (x - ends[0, 0]) / max(ends[1, 0] - ends[0, 0], 1e-6)
        return float(ends[0, 1] + ratio * (ends[1, 1] - ends[0, 1]))

    margin = TAPE_EXTENT_MARGIN_PX * scale
    kept = []
    span = None
    for mean_y, _negative_overlap, (x1, y1, x2, y2) in candidates:
        mid = 0.5 * (x1 + x2)
        for ends in lines:
            if abs(mean_y - line_row(ends, mid)) > band:
                continue
            past = x1 < ends[0, 0] - margin or x2 > ends[1, 0] + margin
            near = abs(mean_y - predicted_row(mid)) <= TAPE_EXTENT_PREDICTION_PX * scale
            if past and near:
                kept.append((x1, y1, x2, y2))
                span = (
                    ends
                    if span is None or ends[1, 0] - ends[0, 0] > span[1, 0] - span[0, 0]
                    else span
                )
    if evidence is not None:
        evidence["extent_candidates"] = len(kept)
    if not kept:
        return None

    def kept_row(x: float) -> float:
        covering = [s for s in kept if s[0] <= x <= s[2]]
        if not covering:
            covering = [min(kept, key=lambda s: min(abs(x - s[0]), abs(x - s[2])))]
        rows = [s[1] + (x - s[0]) / max(s[2] - s[0], 1.0) * (s[3] - s[1]) for s in covering]
        return float(np.median(rows))

    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0)
    centre = project(predicted, [[COURT_W / 2, NET_Y, 0.0], [COURT_W / 2, NET_Y, NET_H_CENTER]])
    tape_band = int(
        np.clip(
            round(TAPE_PROFILE_BAND_FRACTION * abs(centre[0, 1] - centre[1, 1])),
            *TAPE_PROFILE_BAND_PX,
        )
    )
    response = tape_band_response(gray, tape_band, one_sided=True)
    slack = int(math.ceil(TAPE_EXTENT_SLACK_PX * scale))
    ground = cv2.perspectiveTransform(np.float32([np.c_[cord_x, np.full_like(cord_x, NET_Y)]]), H)[
        0
    ].astype(float)
    sides: list[list[tuple[float, float, float, float]]] = [[], []]
    for x_court, (u, _v), (gu, gv) in zip(cord_x, cord, ground, strict=True):
        if not (10 <= u < width - 10):
            continue
        if span[0, 0] - margin <= u <= span[1, 0] + margin:
            continue
        row = kept_row(float(u))
        lo, hi = int(round(row)) - slack, int(round(row)) + slack
        if lo < 2 * tape_band + 2 or hi >= height - 2 * tape_band - 2:
            continue
        values = response[lo : hi + 1, int(round(u))]
        j = int(np.argmax(values))
        side = 0 if u < span[0, 0] else 1
        sides[side].append(
            (
                float(x_court),
                float(u),
                float(gv),
                lo + j + 0.5 if values[j] >= TAPE_PROFILE_MIN_EDGE else np.nan,
            )
        )
    observations = []
    for columns in sides:
        if not columns:
            continue
        for chunk in np.array_split(np.asarray(columns, float), max(1, min(5, len(columns) // 4))):
            ok = np.isfinite(chunk[:, 3])
            if ok.sum() < max(2, 0.5 * len(chunk)):
                continue
            x_court = float(np.median(chunk[ok, 0]))
            observations.append(
                (
                    x_court,
                    net_height_at_x(x_court, support),
                    float(np.median(chunk[ok, 1])),
                    float(np.median(chunk[ok, 2])),
                    float(np.median(chunk[ok, 3])),
                )
            )
    if evidence is not None:
        evidence["extent_samples"] = len(observations)
    if len(observations) < TAPE_EXTENT_MIN_SAMPLES or not all(sides):
        return None
    return sorted(observations, key=lambda row: row[2])


def verify_projection_on_tape(
    image: np.ndarray,
    homography: np.ndarray,
    *,
    w: int,
    h: int,
    support: str = NET_SUPPORT,
) -> tuple[np.ndarray | None, list | None, dict]:
    """``verify`` route for one point: (projection or None, observations, evidence).

    The intrinsic-ground camera is accepted when its projected cord lands on an observed tape
    edge (``tape_band_response`` >= ``TAPE_PROFILE_MIN_EDGE``) within ``TAPE_VERIFY_REACH_PX``
    on at least ``TAPE_VERIFY_MIN_SUPPORT`` of the visible cord columns, overall and beyond the
    singles lines (where a coinciding service line does not continue), the implied camera
    distance is plausible, and the found edges reproject within the direct gate (8 px).
    """
    solved = intrinsic_projection_from_ground(homography, w=w, h=h)
    if solved is None:
        return None, None, {"reason": "no_homography_focal"}
    P, focal = solved
    evidence: dict = {"focal_px": float(focal)}
    check = focal_geometry_check(homography, focal)
    evidence["focal_check"] = check
    if not check["plausible"]:
        return None, None, {**evidence, "reason": "focal_implausible"}
    height, width = image.shape[:2]
    scale = height / 1080.0
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0)
    centre = project(P, [[COURT_W / 2, NET_Y, 0.0], [COURT_W / 2, NET_Y, NET_H_CENTER]])
    band = int(
        np.clip(
            round(TAPE_PROFILE_BAND_FRACTION * abs(centre[0, 1] - centre[1, 1])),
            *TAPE_PROFILE_BAND_PX,
        )
    )
    response = tape_band_response(gray, band)
    reach = int(math.ceil(TAPE_VERIFY_REACH_PX * scale))
    court_x = np.linspace(NET_POST_X[0], NET_POST_X[1], 181)
    cord = _cord_points(P, court_x, support)
    ground = cv2.perspectiveTransform(
        np.float32([np.c_[court_x, np.full_like(court_x, NET_Y)]]), homography
    )[0].astype(float)
    rows = []
    for x, (u, v), (_gu, gv) in zip(court_x, cord, ground, strict=True):
        col = int(round(u))
        if not (10 <= col < width - 10):
            continue
        if not (2 * band + reach + 4 <= v < height - 2 * band - reach - 4):
            continue
        candidates = np.arange(int(round(v - 0.5)) - reach, int(round(v - 0.5)) + reach + 1)
        values = response[candidates, col]
        j = int(np.argmax(values))
        found = candidates[j] + 0.5 if values[j] >= TAPE_PROFILE_MIN_EDGE else np.nan
        outer = x < SINGLES_INSET or x > COURT_W - SINGLES_INSET
        rows.append((float(x), float(u), float(gv), found, outer))
    if not rows:
        return None, None, {**evidence, "reason": "cord_outside_picture"}
    table = np.asarray([r[:4] for r in rows], float)
    outer = np.asarray([r[4] for r in rows], bool)
    supported = np.isfinite(table[:, 3])
    evidence["support"] = round(float(supported.mean()), 3)
    evidence["outer_support"] = round(float(supported[outer].mean()), 3) if outer.any() else 0.0
    if (
        evidence["support"] < TAPE_VERIFY_MIN_SUPPORT
        or evidence["outer_support"] < TAPE_VERIFY_MIN_SUPPORT
    ):
        return None, None, {**evidence, "reason": "tape_not_on_cord"}
    observations = []
    for chunk in np.array_split(table, 9):
        ok = np.isfinite(chunk[:, 3])
        if ok.sum() < max(2, 0.5 * len(chunk)):
            continue
        x = float(np.median(chunk[ok, 0]))
        observations.append(
            (
                x,
                net_height_at_x(x, support),
                float(np.median(chunk[ok, 1])),
                float(np.median(chunk[ok, 2])),
                float(np.median(chunk[ok, 3])),
            )
        )
    ground_residual, net_residual = calibration_residuals(P, homography, observations, support)
    consistency = net_reprojection_check(P, homography)
    evidence.update(
        {
            "samples": len(observations),
            "ground_residual_px": float(ground_residual),
            "net_residual_px": float(net_residual) if np.isfinite(net_residual) else None,
        }
    )
    accepted = (
        len(observations) >= TAPE_PROFILE_MIN_SAMPLES
        and consistency["ground_err_px"] <= 0.5
        and ground_residual <= 0.5
        and np.isfinite(net_residual)
        and net_residual <= 8.0
        and min(consistency["net_px"]) >= 3
    )
    evidence["reason"] = "direct" if accepted else "verify_rejected"
    return (P if accepted else None), observations, evidence


def solve_f_from_net(
    H: np.ndarray,
    net_obs,
    w: int = W_IMG,
    h: int = H_IMG,
    support: str = NET_SUPPORT,
) -> float | None:
    """Solve focal length by matching the physical cord curve to observed tape pixels.

    Tape pixels do not share image x with their ground-plane foot, so assigning each observed
    image column to a court x through ``H`` biases the inferred perspective. Match the two curves
    without fixed point correspondences instead.
    """

    def err(f):
        P = fixed_f_projection_from_ground(H, f, w=w, h=h)
        residuals = net_observation_residuals(P, net_obs, support=support)
        return float(np.mean(np.square(residuals))) if len(residuals) else float("inf")

    fs = np.geomspace(400, 40000, 120)
    errs = [err(f) for f in fs]
    i = int(np.argmin(errs))
    if i in (0, len(fs) - 1):
        return None
    # local refine
    lo, hi = fs[max(0, i - 1)], fs[min(len(fs) - 1, i + 1)]
    fs2 = np.linspace(lo, hi, 60)
    return float(fs2[int(np.argmin([err(f) for f in fs2]))])


def net_observation_residuals(
    P: np.ndarray,
    net_obs: list[tuple[float, float, float, float, float]],
    support: str = NET_SUPPORT,
) -> np.ndarray:
    """Symmetric image-space residuals between observed tape and a physical cord projection."""
    observed = np.asarray([[row[2], row[4]] for row in net_obs], dtype=float)
    if len(observed) < 2 or not np.isfinite(observed).all():
        return np.asarray([], dtype=float)
    court_x = np.linspace(NET_POST_X[0], NET_POST_X[1], 161)
    physical = project(
        P,
        np.stack(
            [
                court_x,
                np.full_like(court_x, NET_Y),
                [net_height_at_x(float(x), support) for x in court_x],
            ],
            axis=1,
        ),
    )
    physical = physical[np.isfinite(physical).all(axis=1)]
    if not len(physical):
        return np.asarray([], dtype=float)
    observed_to_physical = np.sqrt(
        np.min(np.sum((observed[:, None, :] - physical[None, :, :]) ** 2, axis=2), axis=1)
    )
    observed_order = np.argsort(observed[:, 0])
    observed_sorted = observed[observed_order]
    within = physical[
        (physical[:, 0] >= observed_sorted[0, 0]) & (physical[:, 0] <= observed_sorted[-1, 0])
    ]
    spacing = np.diff(observed_sorted[:, 0])
    if len(spacing) >= 2:
        # Observations in separate runs (the extent route measures the tape only beyond a
        # coinciding service line) are not interpolated across the unobserved gap. Uniform
        # samples (the Hough route's nine) never have a gap this wide.
        wide = spacing > TAPE_GAP_FACTOR * max(float(np.median(spacing)), 1.0)
        for left_x, right_x in zip(
            observed_sorted[:-1, 0][wide], observed_sorted[1:, 0][wide], strict=True
        ):
            within = within[(within[:, 0] <= left_x) | (within[:, 0] >= right_x)]
    if not len(within):
        return observed_to_physical
    observed_y = np.interp(within[:, 0], observed_sorted[:, 0], observed_sorted[:, 1])
    physical_to_observed = np.abs(within[:, 1] - observed_y)
    stride = max(1, len(physical_to_observed) // max(len(observed), 1))
    return np.concatenate([observed_to_physical, physical_to_observed[::stride]])


def project(P: np.ndarray, X) -> np.ndarray:
    X = np.asarray(X, float).reshape(-1, 3)
    Xh = np.hstack([X, np.ones((len(X), 1))])
    uvw = (P @ Xh.T).T
    return uvw[:, :2] / uvw[:, 2:3]


def calibration_residuals(
    P: np.ndarray,
    H: np.ndarray,
    net_obs: list[tuple[float, float, float, float, float]] | None,
    support: str = NET_SUPPORT,
) -> tuple[float, float]:
    """Return ground-plane and observed net-top RMS reprojection residuals."""
    court_points = np.array(
        [[x, y] for x in np.linspace(0.0, COURT_W, 5) for y in np.linspace(0.0, COURT_L, 7)],
        dtype=np.float32,
    )
    expected_ground = cv2.perspectiveTransform(court_points[None, ...], H)[0]
    projected_ground = project(P, np.c_[court_points, np.zeros(len(court_points))])
    ground_rms = float(np.sqrt(np.mean(np.sum((expected_ground - projected_ground) ** 2, axis=1))))
    if not net_obs:
        return ground_rms, float("nan")
    errors = net_observation_residuals(P, net_obs, support=support)
    return ground_rms, float(np.sqrt(np.mean(np.square(errors))))


def net_reprojection_check(P: np.ndarray, H: np.ndarray) -> dict:
    """Consistency numbers: ground points must match H; net top must sit above the
    net's ground line by a plausible pixel height."""
    gpts = np.array([[2, 5, 0], [9, 20, 0], [5.5, NET_Y, 0]])
    via_P = project(P, gpts)
    via_H = cv2.perspectiveTransform(gpts[:, :2].reshape(1, -1, 2).astype(np.float32), H)[0]
    ground_err = float(np.abs(via_P - via_H).max())
    net_ground = project(
        P, [[NET_POST_X[0], NET_Y, 0], [COURT_W / 2, NET_Y, 0], [NET_POST_X[1], NET_Y, 0]]
    )
    net_top = project(
        P,
        [
            [NET_POST_X[0], NET_Y, NET_H_POST],
            [COURT_W / 2, NET_Y, NET_H_CENTER],
            [NET_POST_X[1], NET_Y, NET_H_POST],
        ],
    )
    net_px = (net_ground - net_top)[:, 1]  # image-vertical extent of the net
    return {"ground_err_px": ground_err, "net_px": net_px.round(1).tolist()}


def shared_vertical_column(direct: dict[int, np.ndarray], homographies: dict[int, np.ndarray]):
    """Estimate the projection's vertical column in a homography-normalized scale.

    Broadcast play footage uses one camera family. Direct net measurements pin the otherwise
    unobservable vertical column on a subset of points; their robust median supplies that column
    for points where the net-band detector fails, while each point retains its own exact ground
    homography.
    """
    columns = []
    for pt, P in direct.items():
        H = homographies[pt]
        ground = P[:, [0, 1, 3]]
        scale = float(np.sum(H * ground) / np.sum(ground * ground))
        columns.append(scale * P[:, 2] / H[2, 2])
    if not columns:
        raise ValueError("no direct projections from which to estimate vertical column")
    return np.median(np.stack(columns), axis=0)


def projection_from_ground(H: np.ndarray, vertical_column: np.ndarray) -> np.ndarray:
    Hn = H / H[2, 2]
    return np.column_stack([Hn[:, 0], Hn[:, 1], vertical_column, Hn[:, 2]])


def intrinsic_projection_from_ground(
    H: np.ndarray,
    w: int = W_IMG,
    h: int = H_IMG,
) -> tuple[np.ndarray, float] | None:
    """Preserve ``H`` exactly while borrowing only vertical scale from self-calibration."""
    solved = h_to_projection(H, w=w, h=h)
    if solved is None:
        return None
    raw_projection, _, _, _, focal = solved
    if not 400.0 <= focal <= 40000.0:
        return None
    ground = raw_projection[:, [0, 1, 3]]
    scale = float(np.sum(H * ground) / np.sum(ground * ground))
    vertical = scale * raw_projection[:, 2] / H[2, 2]
    projection = projection_from_ground(H, vertical)
    check = net_reprojection_check(projection, H)
    if check["ground_err_px"] > 0.1:
        return None
    if not all(3.0 <= height <= 200.0 for height in check["net_px"]):
        return None
    return projection, focal


def fixed_f_projection_from_ground(
    H: np.ndarray,
    focal: float,
    w: int = W_IMG,
    h: int = H_IMG,
) -> np.ndarray:
    """Preserve the ground homography while using a measured focal for height scale."""
    raw_projection = h_to_projection_fixed_f(H, focal, w=w, h=h)
    ground = raw_projection[:, [0, 1, 3]]
    scale = float(np.sum(H * ground) / np.sum(ground * ground))
    vertical = scale * raw_projection[:, 2] / H[2, 2]
    return projection_from_ground(H, vertical)


def draw_projection_audit(img: np.ndarray, P: np.ndarray, label: str) -> np.ndarray:
    """Draw physical-height references that make bad vertical projections easy to spot."""
    out = img.copy()
    from cv.viz.net_overlay_geometry import singles_net_points

    world = singles_net_points()
    net_top = project(P, world)
    cv2.polylines(out, [np.rint(net_top).astype(np.int32)], False, (0, 255, 255), 2)
    # Singles sticks and the centre strap, never doubles-width flat tape.
    for x in (*NET_STICK_X, COURT_W / 2):
        pole = project(P, [[x, NET_Y, 0], [x, NET_Y, net_height_at_x(x)]])
        cv2.line(out, tuple(np.int32(pole[0])), tuple(np.int32(pole[1])), (0, 0, 255), 2)

    # Two-metre poles at the service-line centres exercise the vertical column away from the net.
    for y in (NET_Y - 6.40, NET_Y + 6.40):
        pole = project(P, [[COURT_W / 2, y, 0], [COURT_W / 2, y, 2]])
        cv2.line(out, tuple(np.int32(pole[0])), tuple(np.int32(pole[1])), (255, 0, 255), 2)
    cv2.rectangle(out, (0, 0), (300, 28), (0, 0, 0), -1)
    cv2.putText(out, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return out


def write_audit_montage(
    out_dir: str,
    frames_dir: str,
    projections: dict[int, np.ndarray],
    direct_pts: set[int],
    count: int,
    seed: int,
) -> str | None:
    available = []
    for pt in sorted(projections):
        frames = sorted(glob.glob(os.path.join(out_dir, frames_dir, f"pt{pt:04d}", "f_*.jpg")))
        if frames:
            available.append((pt, frames[len(frames) // 2]))
    if not available:
        return None
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(available), size=min(count, len(available)), replace=False)
    panels = []
    for idx in chosen:
        pt, frame_path = available[int(idx)]
        img = cv2.imread(frame_path)
        source = "direct" if pt in direct_pts else "fallback"
        audited = draw_projection_audit(img, projections[pt], f"pt{pt:04d} | {source}")
        panels.append(cv2.resize(audited, (480, 270), interpolation=cv2.INTER_AREA))
    cols = 3
    blank = np.zeros_like(panels[0])
    while len(panels) % cols:
        panels.append(blank)
    montage = np.vstack([np.hstack(panels[i : i + cols]) for i in range(0, len(panels), cols)])
    path = os.path.join(out_dir, f"camera_projection_audit_n{len(chosen)}_seed{seed}.jpg")
    cv2.imwrite(path, montage)
    return path


#: Geometry check on a direct camera's net-solved focal (default ``log`` since 2026-11-02). The focal and the
#: projected doubles width at the net imply the camera's distance to the net
#: (focal * COURT_W / width_px); a 33k px focal on a ~1000 px court puts the camera ~360 m away.
#: ``log`` records the check in the evidence and camera_focal_check_v1.json without changing any
#: decision; ``refuse`` also refuses the direct camera. ``off``: not computed (the default before 2026-11-02).
FOCAL_CHECK_ENV = "TENNIS_CAMERA_FOCAL_CHECK"
FOCAL_CHECK_MODES = ("off", "log", "refuse")
FOCAL_CHECK_DISTANCE_M = (5.0, 200.0)
FOCAL_CHECK_DEFAULT = "log"


def focal_check_mode() -> str:
    mode = (
        os.environ.get(FOCAL_CHECK_ENV, FOCAL_CHECK_DEFAULT).strip().lower() or FOCAL_CHECK_DEFAULT
    )
    if mode not in FOCAL_CHECK_MODES:
        raise ValueError(f"{FOCAL_CHECK_ENV} must be one of {FOCAL_CHECK_MODES}, not {mode!r}")
    return mode


def focal_geometry_check(homography: np.ndarray, focal: float) -> dict:
    """Camera distance to the net implied by ``focal`` and the court's projected width there."""
    ends = cv2.perspectiveTransform(
        np.float32([[[0.0, NET_Y], [COURT_W, NET_Y]]]), np.asarray(homography, float)
    )[0]
    width_px = float(np.linalg.norm(ends[1] - ends[0]))
    distance = float(focal) * COURT_W / width_px if width_px > 0 else float("inf")
    low, high = FOCAL_CHECK_DISTANCE_M
    return {
        "focal_px": float(focal),
        "net_width_px": round(width_px, 1),
        "implied_distance_m": round(distance, 1),
        "plausible": bool(low <= distance <= high),
    }


def direct_projection_from_net(
    homography: np.ndarray,
    observations: list | None,
    focal: float | None,
    *,
    w: int,
    h: int,
    support: str = NET_SUPPORT,
) -> tuple[np.ndarray | None, dict]:
    """Apply the ordinary direct-camera qualification to observed ground and net.

    ``homography`` maps court to image. This is the same qualification used by the
    camera producer; fallback projections never qualify an automatic anchor.
    """
    if observations is None or focal is None:
        return None, {"reliable": False, "reason": "missing_net_or_focal"}
    mode = focal_check_mode()
    check_focal = focal_geometry_check(homography, focal) if mode != "off" else None
    if mode == "refuse" and not check_focal["plausible"]:
        return None, {
            "reliable": False,
            "reason": "direct_focal_implausible",
            "focal_px": float(focal),
            "focal_check": check_focal,
        }
    projection = fixed_f_projection_from_ground(homography, focal, w=w, h=h)
    ground_residual, net_residual = calibration_residuals(
        projection, homography, observations, support
    )
    check = net_reprojection_check(projection, homography)
    accepted = not (
        check["ground_err_px"] > 0.5
        or ground_residual > 0.5
        or not np.isfinite(net_residual)
        or net_residual > 8.0
        or not (3 <= min(check["net_px"]))
    )
    evidence = {
        "reliable": bool(accepted),
        "reason": "direct" if accepted else "direct_calibration_rejected",
        "ground_residual_px": float(ground_residual),
        "net_residual_px": float(net_residual) if np.isfinite(net_residual) else None,
        "ground_check_px": float(check["ground_err_px"]),
        "minimum_net_height_px": float(min(check["net_px"])),
        "focal_px": float(focal),
        "net_support": support,
        **({"focal_check": check_focal} if check_focal is not None else {}),
    }
    return (projection if accepted else None), evidence


def measure_point_net(
    job: tuple[int, np.ndarray, str | None, int, int, str],
    *,
    tape_measurement: str = "hough_top",
) -> tuple[int, str | None, list | None, float | None, str]:
    point, homography, path, image_width, image_height, support = job
    if path is None:
        return point, None, None, None, "unavailable"
    image = cv2.imread(path)
    if image is None:
        return point, None, None, None, "unavailable"
    result = _measure_point_net_default(
        point, homography, path, image, image_width, image_height, support, tape_measurement
    )
    mode = net_tape_extent_mode()
    if mode not in ("on", "extent_solve", "extent_verify"):
        return result
    _, _, observations, focal, _ = result
    if focal is not None:
        projection, _ = direct_projection_from_net(
            homography, observations, focal, w=image_width, h=image_height, support=support
        )
        if projection is not None:
            return result  # the default route qualifies; the extent route never replaces it
    extent: dict = {}
    beyond = measure_net_band(
        image,
        homography,
        support=support,
        tape_measurement=tape_measurement,
        tape_extent=True,
        extent_evidence=extent,
    )
    if beyond is None or not extent.get("used"):
        return result
    if mode == "extent_solve":
        # R2 §4 item 1 literally: focal solved from the extent samples. Kept for comparison
        # only: in these high far views the tape height moves ~2 px between f = 690 and
        # 1,070 px while a 4 m height above the net moves 14%, so the solve is ill-conditioned.
        beyond_focal = solve_f_from_net(homography, beyond, w=image_width, h=image_height)
    else:
        # The extent samples witness the ground-homography intrinsic camera (its focal from
        # square-pixel self-calibration); the direct gate then checks them within 8 px.
        solved = intrinsic_projection_from_ground(homography, w=image_width, h=image_height)
        beyond_focal = (
            solved[1]
            if solved is not None and focal_geometry_check(homography, solved[1])["plausible"]
            else None
        )
    if beyond_focal is None:
        return result
    return point, os.path.basename(path), beyond, beyond_focal, TAPE_EXTENT_SOURCE


def _measure_point_net_default(
    point: int,
    homography: np.ndarray,
    path: str,
    image: np.ndarray,
    image_width: int,
    image_height: int,
    support: str,
    tape_measurement: str,
) -> tuple[int, str | None, list | None, float | None, str]:
    observations = measure_net_band(
        image, homography, support=support, tape_measurement=tape_measurement
    )
    if observations is None:
        return point, os.path.basename(path), None, None, "unavailable"
    focal = solve_f_from_net(
        homography,
        observations,
        w=image_width,
        h=image_height,
    )
    source = (
        "observed_connected_tape_pixels_top"
        if tape_measurement == "connected_pixels"
        else "observed_connected_tape_top_envelope"
    )
    if focal is None:
        legacy_observations = measure_net_band(
            image,
            homography,
            prefer_top_envelope=False,
            support=support,
            tape_measurement=tape_measurement,
        )
        legacy_focal = (
            solve_f_from_net(
                homography,
                legacy_observations,
                w=image_width,
                h=image_height,
                support=support,
            )
            if legacy_observations is not None
            else None
        )
        if legacy_focal is not None:
            observations = legacy_observations
            focal = legacy_focal
            source = "hough_net_centerline_fallback"
    return point, os.path.basename(path), observations, focal, source


IMAGE_SIZE_NATIVE = (1920, 1080)
ITF_LANDMARKS = {
    "near_left_doubles": (0.0, 0.0, 0.0),
    "near_right_doubles": (COURT_W, 0.0, 0.0),
    "far_left_doubles": (0.0, COURT_L, 0.0),
    "far_right_doubles": (COURT_W, COURT_L, 0.0),
    "near_left_service": (1.37, NET_Y - SERVICE_FROM_NET, 0.0),
    "near_right_service": (COURT_W - 1.37, NET_Y - SERVICE_FROM_NET, 0.0),
    "far_left_service": (1.37, NET_Y + SERVICE_FROM_NET, 0.0),
    "far_right_service": (COURT_W - 1.37, NET_Y + SERVICE_FROM_NET, 0.0),
    "net_center_top": (COURT_W / 2.0, NET_Y, NET_H_CENTER),
    "net_left_singles_stick_top": (NET_STICK_X[0], NET_Y, NET_H_POST),
    "net_right_singles_stick_top": (NET_STICK_X[1], NET_Y, NET_H_POST),
}


NET_TAPE_THICKNESS_M = 0.05  # published white band depth; its centre sits half that low
# Additive court/net targets that the twelve-frame landmark addendum clicks. Post
# tops/bases stay out: those clicks follow a padded silhouette, not certified bare
# post geometry, so they carry an unmodeled nuisance depth.
ADDENDUM_LANDMARKS = {
    "near_left_singles": (SINGLES_INSET, 0.0, 0.0),
    "near_right_singles": (COURT_W - SINGLES_INSET, 0.0, 0.0),
    "far_left_singles": (SINGLES_INSET, COURT_L, 0.0),
    "far_right_singles": (COURT_W - SINGLES_INSET, COURT_L, 0.0),
    "near_center_mark": (COURT_W / 2.0, 0.0, 0.0),
    "far_center_mark": (COURT_W / 2.0, COURT_L, 0.0),
    "near_service_t": (COURT_W / 2.0, NET_Y - SERVICE_FROM_NET, 0.0),
    "far_service_t": (COURT_W / 2.0, NET_Y + SERVICE_FROM_NET, 0.0),
    "net_band_center": (COURT_W / 2.0, NET_Y, NET_H_CENTER),
    "net_band_left_end": (NET_POST_X[0], NET_Y, NET_H_POST),
    "net_band_right_end": (NET_POST_X[1], NET_Y, NET_H_POST),
}
COURT_LANDMARKS = ITF_LANDMARKS | ADDENDUM_LANDMARKS
# Unit court-plane directions from each line's ITF measurement edge into its paint.
# ITF measures court dimensions to the OUTSIDE of the baselines, sidelines and
# service lines, so a paint-centre click sits half a line width inward along every
# line it lies on. The centre service line and the baseline centre marks are
# measured at their own centres and therefore contribute no offset.
LANDMARK_PAINT_NORMALS = {
    "near_left_doubles": (("baseline", (0.0, 1.0)), ("doubles_sideline", (1.0, 0.0))),
    "near_right_doubles": (("baseline", (0.0, 1.0)), ("doubles_sideline", (-1.0, 0.0))),
    "far_left_doubles": (("baseline", (0.0, -1.0)), ("doubles_sideline", (1.0, 0.0))),
    "far_right_doubles": (("baseline", (0.0, -1.0)), ("doubles_sideline", (-1.0, 0.0))),
    "near_left_singles": (("baseline", (0.0, 1.0)), ("singles_sideline", (1.0, 0.0))),
    "near_right_singles": (("baseline", (0.0, 1.0)), ("singles_sideline", (-1.0, 0.0))),
    "far_left_singles": (("baseline", (0.0, -1.0)), ("singles_sideline", (1.0, 0.0))),
    "far_right_singles": (("baseline", (0.0, -1.0)), ("singles_sideline", (-1.0, 0.0))),
    "near_center_mark": (("baseline", (0.0, 1.0)),),
    "far_center_mark": (("baseline", (0.0, -1.0)),),
    "near_left_service": (("service_line", (0.0, 1.0)), ("singles_sideline", (1.0, 0.0))),
    "near_right_service": (("service_line", (0.0, 1.0)), ("singles_sideline", (-1.0, 0.0))),
    "far_left_service": (("service_line", (0.0, -1.0)), ("singles_sideline", (1.0, 0.0))),
    "far_right_service": (("service_line", (0.0, -1.0)), ("singles_sideline", (-1.0, 0.0))),
    "near_service_t": (("service_line", (0.0, 1.0)),),
    "far_service_t": (("service_line", (0.0, -1.0)),),
}
LINE_CONVENTIONS = ("itf_outside_edge_v1", "painted_line_center_v1")


def landmark_world_convention(
    landmark: str,
    convention: str,
    *,
    edge_offset_m: float = 0.025,
    service_line_extra_m: float = 0.025,
) -> np.ndarray:
    """Place one clicked target under the line convention its own file declares.

    ``painted_line_center_v1`` clicks the paint centre axis, so every measured
    line contributes ``edge_offset_m`` along its inward normal. ``itf_outside_edge_v1``
    clicks the measurement edge and contributes nothing, except that the historical
    six-frame files were always solved with the service line at its paint centre;
    ``service_line_extra_m`` retains that exact prior geometry rather than silently
    re-defining the arm this comparison is measured against.
    """
    if landmark not in COURT_LANDMARKS:
        raise ValueError(f"unknown court landmark {landmark!r}")
    if convention not in LINE_CONVENTIONS:
        raise ValueError(f"unknown line convention {convention!r}")
    for value in (edge_offset_m, service_line_extra_m):
        if not np.isfinite(value) or not -0.05 <= value <= 0.10:
            raise ValueError("finite line offsets within +-0.05..0.10 m required")
    point = np.asarray(COURT_LANDMARKS[landmark], dtype=float).copy()
    if convention == "painted_line_center_v1":
        for _, normal in LANDMARK_PAINT_NORMALS.get(landmark, ()):
            point[:2] += edge_offset_m * np.asarray(normal, dtype=float)
        if landmark.startswith("net_band_"):
            point[2] -= NET_TAPE_THICKNESS_M / 2.0
    else:
        for line, normal in LANDMARK_PAINT_NORMALS.get(landmark, ()):
            if line == "service_line":
                point[:2] += service_line_extra_m * np.asarray(normal, dtype=float)
    return point


@dataclass(frozen=True)
class CameraObservation:
    """One independent image observation of a fixed court point."""

    frame: int
    landmark: str
    world: np.ndarray
    pixel: np.ndarray
    normal: np.ndarray | None = None
    residual_transform: np.ndarray | None = None
    weight: float = 1.0


@dataclass(frozen=True)
class JointCameraSolution:
    """One fixed rig and the pan/tilt/focal state at each observed frame."""

    center: np.ndarray
    k1: float
    dist_center: np.ndarray
    view_parameters: dict[int, tuple[float, float, float]]
    projections: dict[int, np.ndarray]
    success: bool
    cost: float
    optimality: float
    evaluations: int
    observation_count: int
    loss: str = "soft_l1"


def landmark_world(landmark: str, service_line_width_m: float = 0.0) -> np.ndarray:
    """Return a fixed ITF point, retaining the labeler's service-edge rule."""
    if landmark not in ITF_LANDMARKS:
        raise ValueError(f"unknown court landmark {landmark!r}")
    if not np.isfinite(service_line_width_m) or not 0.0 <= service_line_width_m <= 0.05:
        raise ValueError("service line width must be finite and in [0, 0.05] m")
    point = np.asarray(ITF_LANDMARKS[landmark], dtype=float).copy()
    if landmark.startswith("near_") and landmark.endswith("_service"):
        point[1] += service_line_width_m / 2.0
    elif landmark.startswith("far_") and landmark.endswith("_service"):
        point[1] -= service_line_width_m / 2.0
    return point


def joint_projection_matrix(
    center: np.ndarray,
    yaw: float,
    tilt: float,
    focal: float,
    image_size: tuple[int, int],
) -> np.ndarray:
    """Build ``K R [I|-C]`` for a level pan/tilt head with image y pointing down."""
    width, height = image_size
    forward = np.asarray(
        [
            math.cos(tilt) * math.cos(yaw),
            math.cos(tilt) * math.sin(yaw),
            math.sin(tilt),
        ],
        dtype=float,
    )
    right = np.cross(forward, np.asarray([0.0, 0.0, 1.0]))
    norm = float(np.linalg.norm(right))
    if norm <= 1e-9:
        raise ValueError("camera optical axis is parallel to world up")
    right /= norm
    down = np.cross(forward, right)
    down /= np.linalg.norm(down)
    rotation = np.stack((right, down, forward))
    intrinsic = np.asarray(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    return intrinsic @ np.column_stack((rotation, -rotation @ np.asarray(center, dtype=float)))


def _project_distorted(
    projection: np.ndarray, k1: float, center: np.ndarray, world: np.ndarray
) -> np.ndarray:
    # Lazy import avoids camera_project's compatibility import of this module.
    from cv.pipeline.camera_project import project_distorted

    return project_distorted(projection, k1, center, world)


def _view_from_projection(projection: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    matrix = np.asarray(projection, dtype=float)
    if matrix.shape != (3, 4) or not np.isfinite(matrix).all():
        raise ValueError("finite 3x4 initial projection required")
    intrinsic, rotation, center_h, *_ = cv2.decomposeProjectionMatrix(matrix)
    center = (center_h[:3] / center_h[3]).reshape(3)
    forward = rotation[2]
    yaw = float(math.atan2(forward[1], forward[0]))
    tilt = float(math.asin(np.clip(forward[2], -1.0, 1.0)))
    focal = float(intrinsic[0, 0] / intrinsic[2, 2])
    if not np.isfinite(center).all() or center[2] <= 0.0 or not 200.0 <= focal <= 80000.0:
        raise ValueError("initial projection has no usable physical decomposition")
    return center, yaw, tilt, focal


def _initial_joint_parameters(
    frames: list[int],
    initial_projections: dict[int, np.ndarray],
    initial_solution: JointCameraSolution | None,
) -> np.ndarray:
    if initial_solution is not None:
        if not set(frames) <= set(initial_solution.view_parameters):
            raise ValueError("warm-start solution does not cover every fitted frame")
        values = [*np.asarray(initial_solution.center, dtype=float), initial_solution.k1]
        for frame in frames:
            yaw, tilt, focal = initial_solution.view_parameters[frame]
            values.extend((yaw, tilt, math.log(focal)))
        return np.asarray(values, dtype=float)
    decomposed = {frame: _view_from_projection(initial_projections[frame]) for frame in frames}
    center = np.median(np.stack([row[0] for row in decomposed.values()]), axis=0)
    values = [*center, 0.0]
    for frame in frames:
        _, yaw, tilt, focal = decomposed[frame]
        values.extend((yaw, tilt, math.log(focal)))
    return np.asarray(values, dtype=float)


def fit_joint_camera(
    observations: Iterable[CameraObservation],
    initial_projections: dict[int, np.ndarray],
    *,
    image_size: tuple[int, int] = IMAGE_SIZE_NATIVE,
    initial_solution: JointCameraSolution | None = None,
    maximum_evaluations: int = 600,
    smoothness_weight: float = 0.02,
    fixed_k1: float | None = None,
) -> JointCameraSolution:
    """Fit one rigid court, optical centre/shared k1, and smooth frame views.

    Point observations contribute two residuals. Automatic line samples with a
    ``normal`` contribute only their measured point-to-line component.
    """
    rows = list(observations)
    if not rows:
        raise ValueError("at least one camera observation required")
    frames = sorted({int(row.frame) for row in rows})
    if set(frames) != set(initial_projections):
        raise ValueError("exactly one initial projection per observed frame required")
    if not 0.0 <= smoothness_weight <= 1.0:
        raise ValueError("smoothness weight must be in [0, 1]")
    if fixed_k1 is not None and not np.isfinite(fixed_k1):
        raise ValueError("fixed k1 must be finite")
    for row in rows:
        world = np.asarray(row.world, dtype=float)
        pixel = np.asarray(row.pixel, dtype=float)
        normal = None if row.normal is None else np.asarray(row.normal, dtype=float)
        transform = (
            None
            if row.residual_transform is None
            else np.asarray(row.residual_transform, dtype=float)
        )
        if (
            world.shape != (3,)
            or pixel.shape != (2,)
            or not np.isfinite(world).all()
            or not np.isfinite(pixel).all()
            or not np.isfinite(row.weight)
            or row.weight <= 0.0
            or (normal is not None and (normal.shape != (2,) or not np.isfinite(normal).all()))
            or (
                transform is not None
                and (transform.shape != (2, 2) or not np.isfinite(transform).all())
            )
        ):
            raise ValueError("finite world/pixel observation and positive weight required")

    width, height = image_size
    dist_center = np.asarray([width / 2.0, height / 2.0], dtype=float)
    radial_scale_sq = float(np.sum(np.square(dist_center)))
    initial = _initial_joint_parameters(frames, initial_projections, initial_solution)
    initial[3] *= radial_scale_sq
    lower = np.asarray(
        [-100.0, -1000.0, 0.5, -0.12] + [-np.inf, -1.50, math.log(400.0)] * len(frames),
        dtype=float,
    )
    upper = np.asarray(
        [100.0, 1000.0, 100.0, 0.12] + [np.inf, 0.50, math.log(40000.0)] * len(frames),
        dtype=float,
    )
    initial = np.maximum(lower + 1e-9, np.minimum(upper - 1e-9, initial))
    frame_index = {frame: index for index, frame in enumerate(frames)}

    def views(parameters: np.ndarray) -> dict[int, tuple[float, float, float]]:
        return {
            frame: (
                float(parameters[4 + 3 * index]),
                float(parameters[5 + 3 * index]),
                float(math.exp(parameters[6 + 3 * index])),
            )
            for frame, index in frame_index.items()
        }

    def residual(parameters: np.ndarray) -> np.ndarray:
        center = parameters[:3]
        k1 = float(parameters[3] / radial_scale_sq) if fixed_k1 is None else float(fixed_k1)
        view = views(parameters)
        projections = {
            frame: joint_projection_matrix(center, *state, image_size)
            for frame, state in view.items()
        }
        values: list[float] = []
        for row in rows:
            predicted = _project_distorted(
                projections[int(row.frame)],
                k1,
                dist_center,
                np.asarray(row.world, dtype=float)[None, :],
            )[0]
            difference = (predicted - np.asarray(row.pixel, dtype=float)) * math.sqrt(row.weight)
            if row.normal is None:
                if row.residual_transform is not None:
                    difference = np.asarray(row.residual_transform, dtype=float) @ difference
                values.extend(difference.tolist())
            else:
                normal = np.asarray(row.normal, dtype=float)
                normal /= max(float(np.linalg.norm(normal)), 1e-12)
                values.append(float(difference @ normal))
        values.append(float(parameters[3] / (1e-6 if fixed_k1 is not None else 0.20)))
        if smoothness_weight and len(frames) >= 3:
            states = [view[frame] for frame in frames]
            for index in range(1, len(frames) - 1):
                left_dt = max(frames[index] - frames[index - 1], 1)
                right_dt = max(frames[index + 1] - frames[index], 1)
                local_focal = states[index][2]
                for component, scale in enumerate((local_focal, local_focal, 0.5 * local_focal)):
                    left = (states[index][component] - states[index - 1][component]) / left_dt
                    right = (states[index + 1][component] - states[index][component]) / right_dt
                    values.append(float((right - left) * scale * smoothness_weight))
        return np.asarray(values, dtype=float)

    solved = least_squares(
        residual,
        initial,
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=2.0,
        x_scale="jac",
        max_nfev=maximum_evaluations,
        ftol=1e-9,
        xtol=1e-9,
        gtol=1e-9,
    )
    fitted_views = views(solved.x)
    fitted_center = np.asarray(solved.x[:3], dtype=float)
    projections = {
        frame: joint_projection_matrix(fitted_center, *state, image_size)
        for frame, state in fitted_views.items()
    }
    k1 = float(solved.x[3] / radial_scale_sq) if fixed_k1 is None else float(fixed_k1)
    physically_valid = bool(
        solved.success
        and np.isfinite(solved.x).all()
        and fitted_center[2] > 0.0
        and all(np.isfinite(matrix).all() for matrix in projections.values())
    )
    return JointCameraSolution(
        center=fitted_center,
        k1=k1,
        dist_center=dist_center,
        view_parameters=fitted_views,
        projections=projections,
        success=physically_valid,
        cost=float(solved.cost),
        optimality=float(solved.optimality),
        evaluations=int(solved.nfev),
        observation_count=len(rows),
    )


def project_joint_camera(
    solution: JointCameraSolution, frame: int, world: np.ndarray
) -> np.ndarray:
    """Project world points through a fitted view and its shared radial model."""
    if frame not in solution.projections:
        raise ValueError(f"joint camera has no view for frame {frame}")
    return _project_distorted(
        solution.projections[frame],
        solution.k1,
        solution.dist_center,
        np.asarray(world, dtype=float),
    )


def backproject_plane(
    projection: np.ndarray,
    pixel: np.ndarray,
    plane_height_m: float,
    *,
    k1: float = 0.0,
    dist_center: np.ndarray | None = None,
) -> np.ndarray:
    """Intersect an imaged pixel ray with a horizontal world plane."""
    from cv.pipeline.camera_project import undistort_points

    matrix = np.asarray(projection, dtype=float)
    point = np.asarray(pixel, dtype=float).reshape(1, 2)
    if matrix.shape != (3, 4) or not np.isfinite(matrix).all() or not np.isfinite(point).all():
        raise ValueError("finite projection and pixel required")
    if not np.isfinite(plane_height_m):
        raise ValueError("finite plane height required")
    if dist_center is None:
        dist_center = np.zeros(2, dtype=float)
    undistorted = undistort_points(point, k1, dist_center)[0]
    plane = matrix[:, [0, 1, 3]].copy()
    plane[:, 2] += matrix[:, 2] * plane_height_m
    world_h = np.linalg.solve(plane, np.asarray([undistorted[0], undistorted[1], 1.0]))
    if abs(world_h[2]) <= 1e-12:
        raise ValueError("image ray is parallel to requested plane")
    xy = world_h[:2] / world_h[2]
    return np.asarray([xy[0], xy[1], plane_height_m], dtype=float)


def metric_error_for_pixel_residual(
    projection: np.ndarray,
    world: np.ndarray,
    pixel_residual: np.ndarray,
    *,
    plane_height_m: float,
    k1: float = 0.0,
    dist_center: np.ndarray | None = None,
) -> float:
    """Convert an observed image residual to horizontal metres at a chosen height."""
    if dist_center is None:
        dist_center = np.zeros(2, dtype=float)
    target = np.asarray(world, dtype=float).copy()
    target[2] = plane_height_m
    predicted = _project_distorted(projection, k1, dist_center, target[None, :])[0]
    reconstructed = backproject_plane(
        projection,
        predicted + np.asarray(pixel_residual, dtype=float),
        plane_height_m,
        k1=k1,
        dist_center=dist_center,
    )
    return float(np.linalg.norm(reconstructed[:2] - target[:2]))


def pixel_to_plane_residual_transform(
    projection: np.ndarray,
    pixel: np.ndarray,
    plane_height_m: float,
    *,
    k1: float = 0.0,
    dist_center: np.ndarray | None = None,
    reference_metres_per_pixel: float = 0.02,
) -> np.ndarray:
    """Linearize pixel residuals into court-plane metres for robust fitting."""
    if not np.isfinite(reference_metres_per_pixel) or reference_metres_per_pixel <= 0.0:
        raise ValueError("positive reference metre scale required")
    point = np.asarray(pixel, dtype=float)
    columns = []
    for delta in (np.asarray([0.5, 0.0]), np.asarray([0.0, 0.5])):
        plus = backproject_plane(
            projection, point + delta, plane_height_m, k1=k1, dist_center=dist_center
        )
        minus = backproject_plane(
            projection, point - delta, plane_height_m, k1=k1, dist_center=dist_center
        )
        columns.append(plus[:2] - minus[:2])
    return np.column_stack(columns) / reference_metres_per_pixel


def joint_camera_manifest(solution: JointCameraSolution) -> dict:
    """JSON-safe rig metadata for provenance-bearing camera artifacts."""
    return {
        "model": "joint_rigid_itf_fixed_center_pan_tilt_zoom_shared_k1_v1",
        "camera_center_m": solution.center.tolist(),
        "shared_k1_pixel_inverse_squared": solution.k1,
        "distortion_center_px": solution.dist_center.tolist(),
        "views": {
            str(frame): {"pan_rad": state[0], "tilt_rad": state[1], "focal_px": state[2]}
            for frame, state in sorted(solution.view_parameters.items())
        },
        "optimizer": {
            "success": solution.success,
            "cost": solution.cost,
            "optimality": solution.optimality,
            "evaluations": solution.evaluations,
            "observations": solution.observation_count,
            "loss": solution.loss,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames-dir", default="rally_frames_25")
    ap.add_argument(
        "--rep-frames",
        default="",
        help="optional JSON {ptXXXX: frame_name} of known play frames (full_court.py); "
        "net measurement uses these instead of the arbitrary clip-middle frame",
    )
    ap.add_argument(
        "--allow-reviewed-reference-frames",
        action="store_true",
        help="required acknowledgement that --rep-frames makes this a diagnostic run",
    )
    ap.add_argument(
        "--net-support",
        choices=("singles_sticks", "doubles_posts"),
        default=NET_SUPPORT,
        help="what carries the tape at 1.07 m; singles sticks is the singles-match truth",
    )
    ap.add_argument(
        "--net-frame",
        choices=("court_anchor", "clip_middle"),
        default="court_anchor",
        help="frame the net is measured on; court_anchor matches the court homography",
    )
    ap.add_argument(
        "--tape-measurement",
        choices=TAPE_MEASUREMENTS,
        default="hough_top",
        help="optional native connected-pixel tape evidence; hough_top preserves the existing method",
    )
    ap.add_argument("--overlay", action="store_true", help="write a net-overlay debug frame")
    ap.add_argument("--audit", type=int, default=0, help="write a random projection-audit montage")
    ap.add_argument("--seed", type=int, default=20260715)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    if args.rep_frames and not args.allow_reviewed_reference_frames:
        raise ValueError(
            "--rep-frames is reviewed input; pass --allow-reviewed-reference-frames "
            "for an explicitly diagnostic run"
        )
    stage_run = StageRun(
        args.out,
        "camera_calibration",
        args,
        mode="diagnostic" if args.rep_frames else "automatic",
        reviewed_inputs=(
            [
                {
                    **file_record(os.path.join(args.out, args.rep_frames)),
                    "type": "reviewed_camera_reference_frames",
                }
            ]
            if args.rep_frames
            else []
        ),
    )
    rep_frames = {}
    if args.rep_frames:
        import json as _json

        with open(os.path.join(args.out, args.rep_frames)) as fh:
            rep_frames = _json.load(fh)

    # The court homography comes from one anchor frame; measuring the net on a different
    # frame mixes two camera poses into one calibration, so prefer the anchor.
    anchor_frames: dict[str, str] = {}
    evidence_path = os.path.join(args.out, "court_topology_evidence_v1.json")
    if args.net_frame == "court_anchor" and os.path.exists(evidence_path):
        with open(evidence_path) as handle:
            for row in json.load(handle).get("rows", []):
                if row.get("status") == "direct" and row.get("frame"):
                    anchor_frames[f"pt{int(row['point']):04d}"] = str(row["frame"])

    def clip_frame(pt: int):
        clip = os.path.join(args.out, args.frames_dir, f"pt{pt:04d}")
        rep = rep_frames.get(f"pt{pt:04d}")
        if rep:
            path = os.path.join(clip, rep)
            if os.path.exists(path):
                return path
        anchor = anchor_frames.get(f"pt{pt:04d}")
        if anchor:
            path = os.path.join(clip, anchor)
            if os.path.exists(path):
                return path
        fps_ = sorted(glob.glob(os.path.join(clip, "f_*.jpg")))
        return fps_[len(fps_) // 2] if fps_ else None

    d = np.load(os.path.join(args.out, "court_H_per_point.npz"))
    # stored H maps IMAGE -> COURT (see court.py homography()); the plane-calibration
    # convention needs COURT -> IMAGE, so invert once here.
    finite = [
        (int(point), np.linalg.inv(homography))
        for point, homography in zip(d["pts"], d["H"], strict=True)
        if np.isfinite(homography).all()
    ]
    if not finite:
        np.savez_compressed(
            os.path.join(args.out, "camera_P_per_point.npz"),
            pts=np.asarray([], dtype=np.int32),
            P=np.empty((0, 3, 4), dtype=float),
            source=np.asarray([], dtype=str),
            reliable=np.asarray([], dtype=bool),
            ground_residual_px=np.asarray([], dtype=float),
            net_residual_px=np.asarray([], dtype=float),
            confidence=np.asarray([], dtype=float),
            fallback_ancestry=np.asarray([], dtype=str),
            frame_scope=np.asarray([], dtype=str),
            reference_frame=np.asarray([], dtype=str),
            net_cord_xy=np.empty((0, 9, 2), dtype=float),
            net_cord_valid=np.asarray([], dtype=bool),
            net_cord_source=np.asarray([], dtype=str),
        )
        stage_run.finish(outputs={"direct": 0, "total": 0, "held_missing_court": len(d["pts"])})
        print("camera calibration held every point: no automatic court homographies")
        return 0
    pts = np.asarray([point for point, _ in finite], dtype=np.int32)
    Hs = np.stack([homography for _, homography in finite])
    image_width, image_height = W_IMG, H_IMG
    for point in pts.tolist():
        sample_path = clip_frame(point)
        sample = cv2.imread(sample_path) if sample_path is not None else None
        if sample is not None:
            image_height, image_width = sample.shape[:2]
            break
    # Stage 1: measure the net in a middle frame of each clip; solve f per point
    fs = []
    focal_by_point = {}
    focal_source_points = []
    net_observations = {}
    net_observation_sources = {}
    reference_frames = {}
    jobs = [
        (pt, H, clip_frame(pt), image_width, image_height, args.net_support)
        for pt, H in zip(pts.tolist(), Hs, strict=True)
    ]
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        measurements = list(
            pool.map(partial(measure_point_net, tape_measurement=args.tape_measurement), jobs)
        )
    for pt, reference_frame, obs, f, observation_source in measurements:
        if obs is None:
            continue
        net_observations[pt] = obs
        net_observation_sources[pt] = observation_source
        reference_frames[pt] = reference_frame
        if f is not None:
            fs.append(f)
            focal_source_points.append(pt)
            focal_by_point[pt] = f
    if fs:
        f_med = float(np.median(fs))
        print(
            f"net-based focal: median {f_med:.0f}px over {len(fs)} points "
            f"(IQR [{np.percentile(fs, 25):.0f},{np.percentile(fs, 75):.0f}])"
        )
    else:
        print("no net-based focal solutions; trying intrinsic ground-preserving fallback")
    # Stage 2: retain only ground-preserving physical cameras whose observed net tape
    # independently reprojects. A free DLT can fit the tape only by moving known court
    # geometry, which hides bad net detections and corrupts every downstream 3D anchor.
    Ps = {}
    focal_checks: dict[int, dict] = {}
    for pt, H in zip(pts.tolist(), Hs):
        obs = net_observations.get(pt)
        if obs is None:
            continue
        focal = focal_by_point.get(pt)
        if focal is None:
            continue
        P, _evidence = direct_projection_from_net(
            H, obs, focal, w=image_width, h=image_height, support=args.net_support
        )
        if "focal_check" in _evidence:
            focal_checks[pt] = {**_evidence["focal_check"], "direct": P is not None}
        if P is None:
            continue
        Ps[pt] = P
    # The observation state before any rescue route (RESCUE_SHARED=exclude's unrescued file).
    pre_rescue = (dict(net_observations), dict(net_observation_sources), dict(reference_frames))
    rescue_mode = tape_rescue_mode()
    rescued: dict[int, dict] = {}
    if rescue_mode in ("profile", "witnessed"):
        for pt, H in zip(pts.tolist(), Hs):
            if pt in Ps:
                continue
            path = clip_frame(pt)
            image = cv2.imread(path) if path is not None else None
            if image is None:
                rescued[pt] = {"reason": "unavailable", "direct": False}
                continue
            P, obs, evidence = rescue_projection_from_tape_profile(
                image, H, w=image_width, h=image_height, support=args.net_support
            )
            if P is not None and rescue_mode == "witnessed":
                passed, witness = rescue_witness(image, H, P, support=args.net_support)
                evidence = {**evidence, "witness": witness}
                if not passed:
                    evidence["reason"] = f"witness_refused_{witness['reason']}"
                    P = None
            rescued[pt] = {
                **evidence,
                "hough_route": net_observation_sources.get(pt, "unavailable"),
                "frame": os.path.basename(path),
                "direct": P is not None,
            }
            if P is None:
                continue
            Ps[pt] = P
            net_observations[pt] = obs
            net_observation_sources[pt] = TAPE_PROFILE_SOURCE
            reference_frames[pt] = os.path.basename(path)
        with open(os.path.join(args.out, "camera_tape_rescue_v1.json"), "w") as handle:
            json.dump(
                {
                    "schema": "camera_tape_rescue_v1",
                    "mode": rescue_mode,
                    "rescued": sorted(p for p, r in rescued.items() if r["direct"]),
                    "points": {str(p): r for p, r in sorted(rescued.items())},
                },
                handle,
                indent=1,
                default=float,
            )
        print(
            f"tape rescue ({rescue_mode}): {sum(r['direct'] for r in rescued.values())}/{len(rescued)} "
            "points without a Hough direct camera rescued"
        )
    extent_mode = net_tape_extent_mode()
    if extent_mode != "off":
        verified: dict[int, dict] = {}
        if extent_mode in ("verify", "extent_verify"):
            for pt, H in zip(pts.tolist(), Hs):
                if pt in Ps:
                    continue
                path = clip_frame(pt)
                image = cv2.imread(path) if path is not None else None
                if image is None:
                    verified[pt] = {"reason": "unavailable", "direct": False}
                    continue
                P, obs, evidence = verify_projection_on_tape(
                    image, H, w=image_width, h=image_height, support=args.net_support
                )
                verified[pt] = {
                    **evidence,
                    "hough_route": net_observation_sources.get(pt, "unavailable"),
                    "frame": os.path.basename(path),
                    "direct": P is not None,
                }
                if P is None:
                    continue
                Ps[pt] = P
                net_observations[pt] = obs
                net_observation_sources[pt] = TAPE_VERIFY_SOURCE
                reference_frames[pt] = os.path.basename(path)
        pre_witness_verified = sorted(p for p, r in verified.items() if r["direct"])
        witnessed: dict[int, dict] = {}
        if net_tape_witness_mode() == "on":
            # camera-anchor-witness's paint + cord-end witness on every camera this switch added:
            # the net cannot see a court registered an alley sideways (wrong-band fixtures).
            for pt, H in zip(pts.tolist(), Hs):
                if pt not in Ps or net_observation_sources.get(pt) not in (
                    TAPE_EXTENT_SOURCE,
                    TAPE_VERIFY_SOURCE,
                ):
                    continue
                path = clip_frame(pt)
                image = cv2.imread(path) if path is not None else None
                passed, witness = (
                    rescue_witness(image, H, Ps[pt], support=args.net_support)
                    if image is not None
                    else (False, {"reason": "unavailable"})
                )
                witnessed[pt] = {"passed": bool(passed), "reason": witness["reason"]}
                if not passed:
                    del Ps[pt]
                    net_observation_sources[pt] = f"witness_refused_{witness['reason']}"
                    if pt in verified:
                        # The receipt's directs are the cameras kept, not the pre-witness candidates.
                        verified[pt]["direct"] = False
                        verified[pt]["witness_refused"] = True
        extent_points = sorted(
            p for p in Ps if net_observation_sources.get(p) == TAPE_EXTENT_SOURCE
        )
        with open(os.path.join(args.out, "camera_net_tape_extent_v1.json"), "w") as handle:
            json.dump(
                {
                    "schema": "camera_net_tape_extent_v1",
                    "mode": extent_mode,
                    "extent_direct": extent_points,
                    "verified_direct": sorted(p for p, r in verified.items() if r["direct"]),
                    "pre_witness_verified_direct": pre_witness_verified,
                    "verify_points": {str(p): r for p, r in sorted(verified.items())},
                    "witness": net_tape_witness_mode(),
                    "witness_points": {str(p): r for p, r in sorted(witnessed.items())},
                },
                handle,
                indent=1,
                default=float,
            )
        print(
            f"net tape extent ({extent_mode}): {len(extent_points)} extent direct, "
            f"{sum(r['direct'] for r in verified.values())}/{len(verified)} verified "
            f"({len(pre_witness_verified)} before the witness)"
        )
    if focal_checks:
        implausible = sorted(p for p, c in focal_checks.items() if not c["plausible"])
        with open(os.path.join(args.out, "camera_focal_check_v1.json"), "w") as handle:
            json.dump(
                {
                    "schema": "camera_focal_check_v1",
                    "mode": focal_check_mode(),
                    "distance_m": list(FOCAL_CHECK_DISTANCE_M),
                    "points": {str(p): c for p, c in sorted(focal_checks.items())},
                },
                handle,
                indent=1,
            )
        print(
            f"focal check ({focal_check_mode()}): {len(implausible)}/{len(focal_checks)} "
            f"implausible (camera distance outside {FOCAL_CHECK_DISTANCE_M} m)"
        )
    # TENNIS_CAMERA_RESCUE_SHARED=exclude: a rescued camera changes only its own point. The
    # fallback cameras of every other point are built from the Hough-route directs alone (exactly
    # as with the rescue off) and the rescued cameras are laid back afterwards (camera-collapse
    # reopen R2: without this the shared vertical column moved all 56 Shelton-Humbert fallbacks).
    set_aside: dict[int, np.ndarray] = {}
    if rescue_shared_mode() == "exclude":
        set_aside = {
            p: Ps.pop(p)
            for p in sorted(Ps)
            if net_observation_sources.get(p) in rescued_net_sources()
        }
    direct_pts = set(Ps)
    direct_count = len(direct_pts)
    homographies = dict(zip(pts.tolist(), Hs))
    sources = {pt: "direct" for pt in direct_pts}
    ancestry = {pt: [] for pt in direct_pts}
    if direct_pts:
        vertical_column = shared_vertical_column(Ps, homographies)
        for pt, H in homographies.items():
            if pt not in Ps:
                Ps[pt] = projection_from_ground(H, vertical_column)
                sources[pt] = "shared_net_fallback"
                ancestry[pt] = [
                    "shared_vertical_column",
                    *[f"pt{source_pt:04d}" for source_pt in sorted(direct_pts)],
                ]
    elif fs:
        for pt, H in homographies.items():
            Ps[pt] = fixed_f_projection_from_ground(
                H,
                f_med,
                w=image_width,
                h=image_height,
            )
            sources[pt] = "shared_net_focal_fallback"
            ancestry[pt] = [
                "median_net_focal",
                *[f"pt{source_pt:04d}" for source_pt in sorted(focal_source_points)],
            ]
        print(
            f"net-focal fallback: {len(Ps)}/{len(homographies)} projections, "
            f"median focal {f_med:.0f}px"
        )
    else:
        focal_values = []
        for pt, H in homographies.items():
            solved = intrinsic_projection_from_ground(
                H,
                w=image_width,
                h=image_height,
            )
            if solved is None:
                continue
            Ps[pt], focal = solved
            focal_values.append(focal)
            sources[pt] = "intrinsic_fallback"
            ancestry[pt] = ["ground_homography_intrinsic_solve"]
        if not Ps:
            raise SystemExit("camera calibration failed: no net or intrinsic projection")
        vertical_column = shared_vertical_column(Ps, homographies)
        for pt, H in homographies.items():
            if pt not in Ps:
                Ps[pt] = projection_from_ground(H, vertical_column)
                sources[pt] = "shared_intrinsic_fallback"
                ancestry[pt] = [
                    "shared_intrinsic_vertical_column",
                    *[
                        f"pt{source_pt:04d}"
                        for source_pt in sorted(Ps)
                        if sources.get(source_pt) == "intrinsic_fallback"
                    ],
                ]
        print(
            "intrinsic fallback: "
            f"{len(Ps)}/{len(homographies)} projections, "
            f"median focal {np.median(focal_values):.0f}px"
        )
    unrescued = None
    if set_aside:
        unrescued = (
            dict(Ps),
            dict(sources),
            {p: list(a) for p, a in ancestry.items()},
            set(direct_pts),
        )
        Ps.update(set_aside)
        sources.update({p: "direct" for p in set_aside})
        ancestry.update({p: [] for p in set_aside})
        direct_pts |= set(set_aside)
        direct_count = len(direct_pts)
        print(f"rescue shared (exclude): {len(set_aside)} rescued cameras kept out of fallbacks")
    print(
        f"projections: {direct_count} direct net measurements + "
        f"{len(Ps) - direct_count} fallbacks = {len(Ps)}/{len(pts)}"
    )
    ordered = write_point_cameras(
        os.path.join(args.out, "camera_P_per_point.npz"),
        Ps,
        sources,
        ancestry,
        direct_pts,
        net_observations,
        net_observation_sources,
        reference_frames,
        homographies,
        args.net_support,
    )
    if unrescued is not None:
        # What every match-wide estimate reads under RESCUE_SHARED=exclude: the cameras exactly
        # as with the rescue off (rescued points keep the fallback they would have had).
        write_point_cameras(
            os.path.join(args.out, UNRESCUED_POINT_CAMERA),
            *unrescued,
            *pre_rescue,
            homographies,
            args.net_support,
        )
    if args.overlay and Ps:
        mid = sorted(Ps)[len(Ps) // 2]
        clip = os.path.join(args.out, args.frames_dir, f"pt{mid:04d}")
        fps_ = sorted(glob.glob(os.path.join(clip, "f_*.jpg")))
        if fps_:
            img = cv2.imread(fps_[len(fps_) // 2])
            P = Ps[mid]
            img = draw_projection_audit(img, P, f"pt{mid:04d} | singles net")
            out = os.path.join(args.out, f"camera_net_check_pt{mid:04d}.jpg")
            cv2.imwrite(out, img)
            print("overlay ->", out)
    audit_path = None
    if args.audit:
        audit_path = write_audit_montage(
            args.out, args.frames_dir, Ps, direct_pts, args.audit, args.seed
        )
        print("audit ->", audit_path)
    stage_run.fallbacks = [
        {
            "stage": "camera_calibration",
            "point": f"pt{point:04d}",
            "type": sources[point],
            "ancestry": ancestry[point],
        }
        for point in ordered
        if sources[point] != "direct"
    ]
    stage_run.finish(
        outputs={
            "projections": len(Ps),
            "direct_projections": direct_count,
            "fallback_projections": len(Ps) - direct_count,
            "requested_points": len(pts),
            "audit_samples": min(args.audit, len(Ps)),
            "tape_rescue": rescue_mode,
            "tape_rescued_points": sum(r["direct"] for r in rescued.values()),
            "audit_path": audit_path,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
