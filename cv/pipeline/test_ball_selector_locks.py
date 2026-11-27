from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from cv.pipeline import ball_selector_locks as bsl

BOX = (900.0, 140.0, 960.0, 250.0)  # far player, feet at y ~ 250


def test_switch_defaults_off(monkeypatch):
    monkeypatch.delenv(bsl.SWITCH, raising=False)
    assert bsl.enabled_rules() == frozenset()
    monkeypatch.setenv(bsl.SWITCH, "on")
    assert bsl.enabled_rules() == frozenset({"foot", "static"})
    monkeypatch.setenv(bsl.SWITCH, "foot")
    assert bsl.enabled_rules() == frozenset({"foot"})
    monkeypatch.setenv(bsl.SWITCH, "feet")
    with pytest.raises(ValueError):
        bsl.enabled_rules()


def test_shoe_chain_dropped_ball_elsewhere_kept():
    frames, points = [], []
    boxes = {}
    for f in range(10):
        boxes[f] = [BOX]
        frames.append(f)
        points.append((930.0 + f, 245.0))  # shoe moving with the player
        frames.append(f)
        points.append((1100.0 + 20 * f, 700.0 - 5 * f))  # real ball far away
    mask, dropped = bsl.foot_chain_mask(frames, points, boxes)
    assert len(dropped) == 1
    assert all(mask[i] for i in range(0, 20, 2))
    assert not any(mask[i] for i in range(1, 20, 2))


def test_ball_through_feet_joined_at_speed_kept():
    frames, points, boxes = [], [], {}
    path = [(860.0, 245.0), (870.0, 245.0), (880.0, 245.0)]
    path += [(890.0 + 8 * k, 246.0) for k in range(8)]  # slow roll through the foot region
    path += [(946.0 + 8 * k, 246.0) for k in range(1, 6)]
    for f, point in enumerate(path):
        boxes[f] = [BOX]
        frames.append(f)
        points.append(point)
    mask, dropped = bsl.foot_chain_mask(frames, points, boxes)
    assert dropped == [] and not any(mask)


def test_static_mark_dropped_unless_near_player():
    frames, points, boxes = [], [], {}
    for f in range(20):
        frames.append(f)
        points.append((400.0 + 0.3 * (f % 2), 600.0))  # court mark, jitter only
        frames.append(f)
        points.append((1000.0, 120.0))  # static, but above the player's head (toss)
        boxes[f] = [(980.0, 200.0, 1020.0, 300.0)]
    mask, dropped = bsl.static_chain_mask(frames, points, boxes, fps=25.0)
    assert len(dropped) == 1
    assert all(mask[i] for i in range(0, 40, 2))
    assert not any(mask[i] for i in range(1, 40, 2))


def test_static_needs_duration():
    frames = list(range(5))
    points = [(400.0, 600.0)] * 5
    mask, dropped = bsl.static_chain_mask(frames, points, {}, fps=25.0)
    assert dropped == [] and not any(mask)


def test_static_compensates_camera_pan():
    # A pure image translation per frame; the mark moves in the image but not on the court.
    homographies = {}
    frames, points = [], []
    for f in range(20):
        shift = 3.0 * f
        homographies[f] = np.array([[1.0, 0, shift], [0, 1.0, 0], [0, 0, 1.0]])
        frames.append(f)
        points.append((400.0 - shift, 600.0))
    mask, dropped = bsl.static_chain_mask(frames, points, {}, fps=25.0, homographies=homographies)
    assert len(dropped) == 1 and all(mask)


def _write(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_filter_streams_and_restore_strip(tmp_path):
    boxes = tmp_path / "player_boxes_25_native_sided_v1.csv"
    _write(
        boxes,
        [
            {
                "clip": "pt0001",
                "frame": f"f_{f:04d}.jpg",
                "x0_native": BOX[0],
                "y0_native": BOX[1],
                "x1_native": BOX[2],
                "y1_native": BOX[3],
            }
            for f in range(1, 11)
        ],
    )
    stream = "ball_candidates_wasb_native1080_sliding_k5_v1.csv"
    rows = []
    for f in range(1, 11):
        rows.append(
            {
                "clip": "pt0001",
                "frame": f"f_{f:04d}.jpg",
                "x_native": 930.0,
                "y_native": 245.0,
                "score": 0.9,
            }
        )
        rows.append(
            {
                "clip": "pt0001",
                "frame": f"f_{f:04d}.jpg",
                "x_native": 1100.0 + 20 * f,
                "y_native": 600.0,
                "score": 0.8,
            }
        )
    _write(tmp_path / stream, rows)
    report = bsl.filter_candidate_streams(
        tmp_path, [stream], boxes, tmp_path / "out", fps=25.0, rules=frozenset({"foot"})
    )
    assert report["dropped_rows"][stream] == 10
    with (tmp_path / "out" / stream).open() as handle:
        kept = list(csv.DictReader(handle))
    assert len(kept) == 10 and all(float(r["x_native"]) > 1000 for r in kept)
    json.dumps(report)
    track = tmp_path / "track.csv"
    _write(
        track,
        [
            {"clip": "pt0001", "frame": "f_0003.jpg", "x_native": 931.0, "y_native": 245.0},
            {"clip": "pt0001", "frame": "f_0004.jpg", "x_native": 1180.0, "y_native": 600.0},
        ],
    )
    assert bsl.drop_rows_on_chains(track, report) == 1
