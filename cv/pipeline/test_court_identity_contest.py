"""Line-identity contest and match-consensus recovery switches (court_topology_runner)."""

from types import SimpleNamespace

import numpy as np
import pytest

from cv.pipeline import court_topology_runner as runner


def _court(shift_px: float = 0.0) -> np.ndarray:
    """An image->world homography whose court sits ``shift_px`` lower in a 1920 px picture."""
    image_to_world = np.array([[0.01, 0.0, -2.0], [0.0, -0.03, 30.0], [0.0, 0.0, 1.0]])
    return image_to_world @ np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -shift_px], [0.0, 0.0, 1.0]])


def test_switches_default_off_and_reject_unknown(monkeypatch):
    monkeypatch.delenv(runner.IDENTITY_CONTEST, raising=False)
    monkeypatch.delenv(runner.MATCH_CONSENSUS, raising=False)
    assert not runner.identity_contest_on() and not runner.match_consensus_on()
    monkeypatch.setenv(runner.IDENTITY_CONTEST, "yes")
    with pytest.raises(ValueError):
        runner.identity_contest_on()


@pytest.mark.parametrize(
    ("shift", "score", "replaced"),
    [
        (40.0, 0.90, True),  # different reading, better supported
        (40.0, 0.86, False),  # different reading, no better supported
        (2.0, 0.95, False),  # same reading, better alignment only
    ],
)
def test_identity_contest_replaces_only_a_better_different_reading(
    monkeypatch, shift, score, replaced
):
    original = SimpleNamespace(homography=_court(), topology_score=0.86, source="a")
    expanded = SimpleNamespace(homography=_court(shift), topology_score=score, source="b")
    monkeypatch.setattr(runner, "solve_court_h_topology_native", lambda *a, **k: expanded)
    chosen, evidence = runner._identity_contest(np.zeros((1080, 1920, 3)), original, "off")
    assert evidence["replaced"] is replaced
    assert chosen is (expanded if replaced else original)
    assert evidence["pool"] == runner.IDENTITY_CONTEST_POOL


def test_landmark_move_is_reported_at_the_540_scale():
    move = runner._landmark_move_px540(_court(20.0), _court(), 1920)
    assert move == pytest.approx(10.0, rel=0.05)
