from __future__ import annotations

import cv2
import numpy as np
import pytest

import camera_cal as cc
import court_paint_refinement as cpr

# Moutet-Hijikata pt0140 (Rome 2025): a high camera in which the net tape projects onto the far
# service line (camera-collapse-20261111). Court -> image.
HIGH_VIEW = np.array(
    [
        [1.1196529411e02, 8.9425512473e01, 3.4152559944e02],
        [1.8241274582e-01, -9.0909225347e-01, 5.6899918582e02],
        [3.2032365843e-04, 9.3100090072e-02, 1.0000000000e00],
    ]
)


def _court_line(image, H, a, b, value=255, thickness=2):
    p = cv2.perspectiveTransform(np.float32([[a, b]]), H)[0]
    cv2.line(
        image,
        tuple(np.round(p[0]).astype(int)),
        tuple(np.round(p[1]).astype(int)),
        (value,) * 3,
        thickness,
    )


def _high_view_picture(*, tape: bool = True) -> np.ndarray:
    """Grey court, painted lines, a dark mesh under a white tape on the intrinsic camera's cord."""
    image = np.full((1080, 1920, 3), 90, np.uint8)
    H = HIGH_VIEW
    W, L, N = cc.COURT_W, cc.COURT_L, cc.NET_Y
    for a, b in (
        ((0, 0), (W, 0)),
        ((0, L), (W, L)),
        ((0, 0), (0, L)),
        ((W, 0), (W, L)),
        ((1.37, 0), (1.37, L)),
        ((W - 1.37, 0), (W - 1.37, L)),
        ((1.37, N - 6.4), (W - 1.37, N - 6.4)),
        ((1.37, N + 6.4), (W - 1.37, N + 6.4)),
        ((W / 2, N - 6.4), (W / 2, N + 6.4)),
    ):
        _court_line(image, H, a, b)
    P, _ = cc.intrinsic_projection_from_ground(H, w=1920, h=1080)
    xs = np.linspace(cc.NET_POST_X[0], cc.NET_POST_X[1], 400)
    cord = cc.project(P, np.c_[xs, np.full_like(xs, N), [cc.net_height_at_x(float(x)) for x in xs]])
    ground = cc.project(P, np.c_[xs, np.full_like(xs, N), np.zeros_like(xs)])
    for (u, v), (_gu, gv) in zip(cord, ground, strict=True):
        col = int(round(u))
        if 0 <= col < 1920:
            image[int(round(v)) + 4 : int(round(gv)), col] = 40  # mesh
            if tape:
                image[int(round(v)) : int(round(v)) + 4, col] = 245
    return image


def test_extent_mode_validation(monkeypatch) -> None:
    monkeypatch.setenv(cc.NET_TAPE_EXTENT_ENV, "bogus")
    with pytest.raises(ValueError):
        cc.net_tape_extent_mode()
    monkeypatch.delenv(cc.NET_TAPE_EXTENT_ENV)
    assert cc.net_tape_extent_mode() == "off"


def test_tape_on_service_line_is_measured_beyond_its_ends() -> None:
    image = _high_view_picture()
    H = HIGH_VIEW
    evidence: dict = {}
    beyond = cc.measure_net_band(image, H, tape_extent=True, extent_evidence=evidence)
    assert beyond is not None and evidence.get("used")
    P, focal = cc.intrinsic_projection_from_ground(H, w=1920, h=1080)
    service = cv2.perspectiveTransform(
        np.float32([[[1.37, cc.NET_Y + 6.4], [cc.COURT_W - 1.37, cc.NET_Y + 6.4]]]), H
    )[0]
    for _x, _z, u, _g, top in beyond:
        assert not (service[:, 0].min() <= u <= service[:, 0].max())
        cord = cc.project(P, [[_x, cc.NET_Y, cc.net_height_at_x(_x)]])[0]
        assert abs(top - cord[1]) <= 3.0
    projection, evidence = cc.direct_projection_from_net(H, beyond, focal, w=1920, h=1080)
    assert projection is not None, evidence


def test_verify_accepts_the_tape_and_refuses_without_it() -> None:
    P, _obs, evidence = cc.verify_projection_on_tape(
        _high_view_picture(), HIGH_VIEW, w=1920, h=1080
    )
    assert P is not None, evidence
    P, _obs, evidence = cc.verify_projection_on_tape(
        _high_view_picture(tape=False), HIGH_VIEW, w=1920, h=1080
    )
    assert P is None and evidence["reason"] == "tape_not_on_cord"


def test_gap_aware_net_residual_leaves_uniform_samples_unchanged() -> None:
    P, _ = cc.intrinsic_projection_from_ground(HIGH_VIEW, w=1920, h=1080)
    xs = np.linspace(0.0, cc.COURT_W, 9)
    cord = cc.project(P, np.c_[xs, np.full_like(xs, cc.NET_Y), [cc.net_height_at_x(x) for x in xs]])
    obs = [(x, 0.0, u, 0.0, v + 2.0) for x, (u, v) in zip(xs, cord, strict=True)]
    residuals = cc.net_observation_residuals(P, obs)
    assert len(residuals) > len(obs)  # the interpolated curve term is still there
    # Two separate runs (the extent route): the gap between them is not interpolated.
    split = obs[:2] + obs[-2:]
    gapped = cc.net_observation_residuals(P, split)
    assert gapped.max() < 3.5  # a bridged gap would add the cord sag (several px here)


def _paint_picture(*, far_baseline: str) -> np.ndarray:
    gray = np.full((1080, 1920), 90, np.uint8)
    H = HIGH_VIEW
    W, L, N = cc.COURT_W, cc.COURT_L, cc.NET_Y
    lines = [
        ((0, 0), (W, 0)),
        ((0, 0), (0, L)),
        ((W, 0), (W, L)),
        ((1.37, 0), (1.37, L)),
        ((W - 1.37, 0), (W - 1.37, L)),
        ((1.37, N - 6.4), (W - 1.37, N - 6.4)),
        ((1.37, N + 6.4), (W - 1.37, N + 6.4)),
        ((W / 2, N - 6.4), (W / 2, N + 6.4)),
    ]
    if far_baseline == "whole":
        lines.append(((0, L), (W, L)))
    elif far_baseline == "corners":
        lines += [((0, L), (1.37, L)), ((W - 1.37, L), (W, L))]
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for a, b in lines:
        _court_line(image, H, a, b)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _projection() -> np.ndarray:
    return cc.intrinsic_projection_from_ground(HIGH_VIEW, w=1920, h=1080)[0]


def test_far_corner_witness_accepts_worn_middle_only_when_on(monkeypatch) -> None:
    gray = _paint_picture(far_baseline="corners")
    P = _projection()
    monkeypatch.setenv(cpr.FAR_CORNER_ENV, "off")
    assert cpr.frame_on_paint(gray, P, 4) is False
    monkeypatch.setenv(cpr.FAR_CORNER_ENV, "on")
    assert cpr.frame_on_paint(gray, P, 4) is True
    # Fully worn far baseline: no corner paint, still off.
    assert cpr.frame_on_paint(_paint_picture(far_baseline="none"), P, 4) is False


def test_far_corner_witness_refuses_far_baseline_on_far_service(monkeypatch) -> None:
    gray = _paint_picture(far_baseline="corners")
    T = np.eye(4)
    T[1, 1] = (cc.NET_Y + 6.4) / cc.COURT_L  # model far baseline drawn on the far service line
    monkeypatch.setenv(cpr.FAR_CORNER_ENV, "on")
    assert cpr.frame_on_paint(gray, _projection() @ T, 4) is not True


def test_extent_never_replaces_a_qualifying_default_camera(tmp_path, monkeypatch) -> None:
    path = tmp_path / "f.jpg"
    cv2.imwrite(str(path), _high_view_picture())
    job = (1, HIGH_VIEW, str(path), 1920, 1080, cc.NET_SUPPORT)
    monkeypatch.setenv(cc.NET_TAPE_EXTENT_ENV, "off")
    off = cc.measure_point_net(job)
    monkeypatch.setenv(cc.NET_TAPE_EXTENT_ENV, "on")
    on = cc.measure_point_net(job)
    qualified = off[3] is not None and (
        cc.direct_projection_from_net(HIGH_VIEW, off[2], off[3], w=1920, h=1080)[0] is not None
    )
    if qualified:
        assert on[4] == off[4] and on[3] == off[3]
    else:
        assert on[4] == cc.TAPE_EXTENT_SOURCE
