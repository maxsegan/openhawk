import cv2
import numpy as np
import pytest

from cv.pipeline import court_band_repair as cbr
from cv.pipeline.play_camera_leakage import COURT_LINES


def _camera() -> np.ndarray:
    """An elevated broadcast-like image->court homography (court corners -> image points)."""
    court_pts = np.array([[0, 0], [10.97, 0], [10.97, 23.77], [0, 23.77]], np.float32)
    image_pts = np.array([[420, 900], [1500, 900], [1250, 300], [670, 300]], np.float32)
    return cv2.getPerspectiveTransform(image_pts, court_pts).astype(float)


def _paint(h: np.ndarray) -> np.ndarray:
    img = np.full((1080, 1920, 3), (60, 110, 40), np.uint8)
    inv = np.linalg.inv(h)
    for (x0, y0), (x1, y1) in COURT_LINES:
        p = np.array([[x0, y0, 1.0], [x1, y1, 1.0]]) @ inv.T
        q = (p[:, :2] / p[:, 2:]).astype(int)
        cv2.line(img, tuple(q[0]), tuple(q[1]), (235, 235, 235), 5)
    return img


def test_switch_default_paint():
    assert cbr.enabled({}) and cbr.paint_criterion({})
    assert cbr.enabled({cbr.SWITCH: "on"})
    assert not cbr.enabled({cbr.SWITCH: "off"})
    assert cbr.enabled({cbr.SWITCH: "paint"}) and cbr.paint_criterion({cbr.SWITCH: "paint"})
    assert not cbr.paint_criterion({cbr.SWITCH: "on"})
    # One policy, one switch: the former anchor-contest values are not a second spelling.
    for value in ("1", "true", "yes"):
        with pytest.raises(ValueError, match="must be one of"):
            cbr.enabled({cbr.SWITCH: value})


def test_repaired_reads_the_row_decision():
    assert cbr.repaired({"band_repair": {"decision": "repair"}})
    assert not cbr.repaired({"band_repair": {"decision": "keep"}})
    assert not cbr.repaired({})


def test_keeps_a_correct_camera():
    h = _camera()
    decision = cbr.decide([(_paint(h), h)] * 3)
    assert decision["decision"] == "keep"


def test_repairs_a_band_shifted_camera():
    truth = _camera()
    wrong = np.linalg.inv(cbr.remaps()["shift-5.5"]) @ truth  # the far baseline lands a band off
    img = _paint(truth)
    decision = cbr.decide([(img, wrong)] * 3)
    assert decision["decision"] == "repair", decision
    repaired = np.asarray(decision["remap"]) @ wrong
    assert np.allclose(repaired / repaired[2, 2], truth / truth[2, 2], atol=1e-6)


def test_apply_stacks():
    h = np.stack([_camera(), _camera()])
    out = cbr.apply(h, cbr.remaps()["shift+1.0"])
    assert np.allclose(out[1], cbr.remaps()["shift+1.0"] @ h[1])
