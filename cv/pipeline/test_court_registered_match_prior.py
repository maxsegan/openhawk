"""Registered prior proposals must survive real target lines and native metric checks."""

from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import pytest

from cv.pipeline import court
from cv.pipeline import court_topology_runner as runner


def _scene():
    rng = np.random.default_rng(20261023)
    image = np.full((540, 960, 3), (15, 65, 170), dtype=np.uint8)
    image = np.clip(
        image.astype(np.int16) + rng.integers(0, 10, image.shape, dtype=np.int16), 0, 255
    ).astype(np.uint8)
    # Static court texture gives SIFT features independently of the painted lines.
    for _ in range(600):
        x, y = rng.integers((150, 100), (800, 470))
        cv2.circle(image, (int(x), int(y)), 2, (8, 35, 90), -1)
    corners = np.float32([[165, 445], [795, 445], [330, 105], [630, 105]])
    world = np.float32(
        [[0, 0], [court.COURT_W, 0], [0, court.COURT_L], [court.COURT_W, court.COURT_L]]
    )
    homography = cv2.getPerspectiveTransform(corners, world)
    for start, end in court._court_model():
        pixels = cv2.perspectiveTransform(np.float32([[start, end]]), np.linalg.inv(homography))[0]
        cv2.line(
            image,
            tuple(np.rint(pixels[0]).astype(int)),
            tuple(np.rint(pixels[1]).astype(int)),
            (250, 250, 250),
            3,
        )
    return image, homography


def _frames(tmp_path, image):
    paths = []
    for index in range(1, 10):
        path = tmp_path / f"f_{index:04d}.png"
        cv2.imwrite(str(path), image)
        paths.append(path)
    return paths


def _inputs(tmp_path):
    cv2.setNumThreads(1)
    image, homography = _scene()
    reference = tmp_path / "reference.png"
    cv2.imwrite(str(reference), image)
    motion = np.array([[1.0, 0.0, 27.0], [0.0, 1.0, 7.0], [0.0, 0.0, 1.0]])
    target = cv2.warpPerspective(image, motion, (960, 540), borderMode=cv2.BORDER_REFLECT)
    return (
        _frames(tmp_path, target),
        [(1, homography, reference)],
        homography @ np.linalg.inv(motion),
    )


def test_registered_prior_recovers_pan_with_unchanged_strong_witnesses(tmp_path, monkeypatch):
    frames, references, expected = _inputs(tmp_path)
    assert runner.recover_anchor_from_match_prior(frames, 2, [(1, references[0][1])]) is None
    metric_calls = []

    def metric(anchor, path, **kwargs):
        metric_calls.append((path, kwargs))
        return {"reliable": True, "source": "test_native_metric"}

    monkeypatch.setattr(runner, "qualify_metric_anchor", metric)
    anchor = runner.recover_anchor_from_registered_match_prior(frames, 2, references)
    assert anchor is not None
    assert anchor.source == "registered_match_prior_consensus:pt0001"
    assert (
        anchor.refinement_evidence["support_frames"] == anchor.refinement_evidence["sampled_frames"]
    )
    assert anchor.refinement_evidence["consensus_topology_score"] >= 0.92
    assert (
        anchor.refinement_evidence["registration"]["registration_feature_mask"]
        == "court_observation_v1"
    )
    assert anchor.metric_evidence["reliable"]
    assert len(metric_calls) == 1
    world = np.float32([[[0, 0], [court.COURT_W, court.COURT_L], [5.485, 11.885]]])
    actual_px = cv2.perspectiveTransform(world, np.linalg.inv(anchor.homography))
    expected_px = cv2.perspectiveTransform(world, np.linalg.inv(expected))
    assert np.max(np.linalg.norm(actual_px - expected_px, axis=2)) < 1.0


def test_registered_prior_always_requires_native_metric_qualification(tmp_path, monkeypatch):
    frames, references, _ = _inputs(tmp_path)
    monkeypatch.setattr(runner, "qualify_metric_anchor", lambda *_a, **_k: {"reliable": False})
    attempts = []
    assert (
        runner.recover_anchor_from_registered_match_prior(frames, 2, references, attempts=attempts)
        is None
    )
    assert attempts[0]["error"] == "registered_match_prior_metric_rejected"


def test_registered_prior_rejects_a_one_frame_line_coincidence(tmp_path, monkeypatch):
    frames, references, _ = _inputs(tmp_path)
    for path in frames[1:]:
        cv2.imwrite(str(path), np.zeros((540, 960, 3), dtype=np.uint8))
    monkeypatch.setattr(
        runner, "qualify_metric_anchor", lambda *_a, **_k: pytest.fail("no target witness")
    )
    assert runner.recover_anchor_from_registered_match_prior(frames, 2, references) is None


@pytest.mark.parametrize("enabled", [False, True])
def test_registered_retry_is_opt_in_and_only_uses_original_standard_anchors(
    tmp_path, monkeypatch, enabled
):
    for point in (1, 2, 3):
        (tmp_path / "frames" / f"pt{point:04d}").mkdir(parents=True)

    def clip_result(clip, **_kwargs):
        point = int(clip.name[2:])
        if point == 3:
            return point, {"point": point, "status": "abstained"}, np.full((3, 3), np.nan), {}
        return (
            point,
            {
                "point": point,
                "status": "direct",
                "frame": "f_0001.jpg",
                "view_envelope": "wide" if point == 2 else "standard",
            },
            np.eye(3),
            {},
        )

    calls = []

    def retry(_frames, point, references, **_kwargs):
        calls.append((point, references))
        return None

    monkeypatch.setattr(
        runner, "ProcessPoolExecutor", lambda **_kwargs: ThreadPoolExecutor(max_workers=1)
    )
    monkeypatch.setattr(runner, "calibrate_clip", clip_result)
    monkeypatch.setattr(runner, "recover_anchor_from_match_prior", lambda *_a: None)
    monkeypatch.setattr(runner, "recover_anchor_from_registered_match_prior", retry)
    monkeypatch.setattr(runner.court, "draw_validation", lambda *_a: None)
    runner.calibrate_points(
        tmp_path, "frames", jobs=1, frame_track=False, registered_match_prior=enabled
    )
    assert len(calls) == int(enabled)
    if enabled:
        assert calls[0][0] == 3
        assert [(p, path) for p, _h, path in calls[0][1]] == [
            (1, tmp_path / "frames/pt0001/f_0001.jpg")
        ]
