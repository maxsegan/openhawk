import cv2
import numpy as np

from cv.pipeline import camera_continuation as cc


def _texture(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (270, 480), dtype=np.uint8)
    return cv2.resize(cv2.GaussianBlur(base, (0, 0), 1.2), (2400, 1350))


def _pan(dx: float) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def _scene(n: int, step: float):
    """Frames of a camera panning ``step`` px per frame over a static textured scene.

    Frame k shows the scene through image map T_k = pan(-k*step) (scene px -> image px), so the
    true image->court homography is H0 @ inv(T_k) with H0 the scene->court map."""
    world = _texture()
    h0 = np.array([[0.01, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 1.0]])
    frames, truth = {}, {}
    for k in range(n):
        t = _pan(-200 - k * step) @ _pan(0)
        frames[k] = cv2.warpPerspective(world, t, (1920, 1080))
        truth[k] = h0 @ np.linalg.inv(t)
    return frames, truth


def test_unsupported_runs_need_both_sides():
    assert cc.unsupported_runs(range(10), [1, 0, 0, 1, 1, 0, 1, 0, 0, 0]) == [(1, 2), (5, 5)]


def test_switch_default_off():
    assert not cc.enabled({})
    assert cc.enabled({cc.SWITCH: "on"})


def test_propagates_a_panning_camera():
    frames, truth = _scene(14, 6.0)
    res = cc.propagate_run(2, 11, truth[1], truth[12], frames.get, cc.Policy(), fps=50.0)
    assert res.accepted, res.record()
    for k in (2, 6, 11):
        assert cc.keypoint_error_px(res.homographies[k], truth[k]) < 3.0
    # A static carry of the near end would be far off by the middle of the run.
    assert cc.keypoint_error_px(truth[1], truth[6]) > 20.0


def test_refuses_cut_and_broken_chain_and_failed_witness():
    frames, truth = _scene(14, 6.0)
    policy = cc.Policy()
    cut = cc.propagate_run(
        2, 11, truth[1], truth[12], frames.get, policy, fps=50.0, cut_inside=True
    )
    assert not cut.accepted and cut.reason == "shot_boundary_inside"
    swapped = dict(frames)
    swapped[6] = _texture(seed=7)[:1080, :1920]  # a different picture: no frame-to-frame match
    broken = cc.propagate_run(2, 11, truth[1], truth[12], swapped.get, policy, fps=50.0)
    assert not broken.accepted and broken.reason == "pair_match_failed"
    refused = cc.propagate_run(
        2, 11, truth[1], truth[12], frames.get, policy, fps=50.0, witness=lambda k, h: k < 8
    )
    assert not refused.accepted and refused.reason == "witness_failed"
    assert not refused.homographies


def test_wrong_end_fails_closure():
    frames, truth = _scene(14, 6.0)
    wrong_far_end = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 3.0], [0.0, 0.0, 1.0]]) @ truth[12]
    res = cc.propagate_run(2, 11, truth[1], wrong_far_end, frames.get, cc.Policy(), fps=50.0)
    assert not res.accepted and res.reason == "closure_exceeded"


def test_continue_track_fills_a_bounded_run(monkeypatch):
    frames, truth = _scene(14, 6.0)
    bgr = {k: cv2.cvtColor(v, cv2.COLOR_GRAY2BGR) for k, v in frames.items()}
    monkeypatch.setattr(
        "cv.pipeline.court_topology.assess_court_image_support",
        lambda image, h: {"accepted": True},
    )
    per_frame = dict(truth)
    reliable = {k: k not in range(3, 9) for k in truth}
    source = {k: "registered" if reliable[k] else "registration_gap_abstention" for k in truth}
    record = cc.continue_track(
        list(range(14)), per_frame, reliable, source, fps=50.0, read=lambda k: bgr[k]
    )
    assert record["accepted_runs"] == 1 and record["frames_filled"] == 6
    assert all(reliable.values())
    assert source[5] == cc.SOURCE
    assert cc.keypoint_error_px(per_frame[5], truth[5]) < 3.0
