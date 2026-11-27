"""TENNIS_SHOT_CUT_FLOOR: default-off absolute floor on the active-play shot-cut difference."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from cv.pipeline import broadcast_runner as br
from cv.pipeline.shot_segments import segment_shots


def test_switch_args(monkeypatch):
    monkeypatch.delenv(br.SHOT_CUT_FLOOR_SWITCH, raising=False)
    assert br.shot_cut_floor_args() == []
    for off in ("0", "off", ""):
        monkeypatch.setenv(br.SHOT_CUT_FLOOR_SWITCH, off)
        assert br.shot_cut_floor_args() == []
    monkeypatch.setenv(br.SHOT_CUT_FLOOR_SWITCH, "10")
    assert br.shot_cut_floor_args() == ["--shot-cut-floor", "10"]
    monkeypatch.setenv(br.SHOT_CUT_FLOOR_SWITCH, "-1")
    with pytest.raises(ValueError):
        br.shot_cut_floor_args()


def test_gate_command_carries_floor_only_when_set(monkeypatch, tmp_path):
    monkeypatch.delenv(br.SHOT_CUT_FLOOR_SWITCH, raising=False)
    off = br.point_gate_commands("python", tmp_path, tmp_path / "m.json")[0]
    assert "--shot-cut-floor" not in off
    monkeypatch.setenv(br.SHOT_CUT_FLOOR_SWITCH, "10")
    on = br.point_gate_commands("python", tmp_path, tmp_path / "m.json")[0]
    assert on[-2:] == ["--shot-cut-floor", "10"] and on[:-2] == off


def _clip(folder: Path, n: int = 240, pulse_every: int = 40) -> list[Path]:
    """One textured static wide shot with a faint brightness pulse every ``pulse_every`` frames
    (a keyframe-like flicker far below a real cut)."""
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.integers(0, 255, (360, 640), dtype=np.uint8), (3, 3), 0)
    paths = []
    for i in range(1, n + 1):
        img = base.astype(np.int16) + rng.integers(-1, 2, base.shape)
        if i % pulse_every == 1 and i > 1:  # a sampled frame (stride 4 from frame 1)
            img = img + 6
        path = folder / f"f_{i:04d}.jpg"
        cv2.imwrite(str(path), np.clip(img, 0, 255).astype(np.uint8))
        paths.append(path)
    return paths


def test_floor_withdraws_sub_floor_cuts(tmp_path):
    paths = _clip(tmp_path)
    plain = segment_shots(paths, fps=60.0, stride=4)
    floored = segment_shots(paths, fps=60.0, stride=4, minimum_cut_difference=10.0)
    assert sum(s["is_play_camera"] for s in plain.shots) > 3
    assert len(floored.shots) == 1 and floored.shots[0]["is_play_camera"]
