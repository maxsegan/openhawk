"""Default-off guide-detour continuity (MotionConfig.guide_detour_continuity)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from cv.pipeline.ball_motion_tracker import Geometry, MotionConfig, Observation, track_clip

ON = replace(MotionConfig(), guide_detour_continuity=True)
PLAYER = (280.0, 240.0, 330.0, 330.0)


def obs(x: float, y: float, source: str, score: float = 0.85) -> Observation:
    return Observation(x, y, score, 0, (source,))


def ball(x: float) -> list[Observation]:
    return [obs(x, 100.0, "sliding_wasb"), obs(x + 1.0, 100.0, "sliding_tracknetv2")]


def scenario(guide_after: str) -> dict[int, list[Observation]]:
    """Ball moves right at 8 px/frame; from frame 4 the lock leaves it."""
    frames = {}
    for frame in range(1, 9):
        x = 100.0 + 8.0 * frame
        pool = ball(x)
        if frame < 4:
            pool.append(obs(x, 100.0, "coarse_lock", 0.7))
        elif guide_after == "player":
            pool.append(obs(300.0, 300.0, "coarse_lock", 0.4))
        frames[frame] = pool
    return frames


def geometry(frames) -> Geometry:
    return Geometry({("p", f): np.eye(3) for f in frames}, {}, "synthetic")


def xs(rows) -> dict[int, float]:
    return {int(r["frame"][2:6]): r["x"] * 2.0 for r in rows}


def test_off_follows_lock_onto_player_and_on_keeps_ball() -> None:
    frames = scenario("player")
    boxes = {f: [PLAYER] for f in frames}
    off, _ = track_clip("p", frames, geometry(frames), 25.0)
    on, proposals = track_clip("p", frames, geometry(frames), 25.0, ON, player_boxes=boxes)
    assert xs(off)[6] == 300.0
    assert abs(xs(on)[6] - (100.0 + 48.0)) < 2.0
    assert any(p["proposal"] == "guide_detour_continuity" for p in proposals)


def test_lock_jump_not_onto_player_still_restarts() -> None:
    frames = scenario("player")
    on, _ = track_clip("p", frames, geometry(frames), 25.0, ON, player_boxes={})
    assert xs(on)[6] == 300.0


def test_missing_lock_emits_strong_in_gate_ball_only_when_on() -> None:
    frames = scenario("none")
    off, _ = track_clip("p", frames, geometry(frames), 25.0)
    on, _ = track_clip("p", frames, geometry(frames), 25.0, ON, player_boxes={})
    assert max(xs(off)) == 3
    assert max(xs(on)) == 8


def test_weak_or_single_detector_continuation_is_not_used() -> None:
    frames = scenario("player")
    for frame in range(4, 9):
        frames[frame] = [o for o in frames[frame] if o.sources != ("sliding_tracknetv2",)]
    boxes = {f: [PLAYER] for f in frames}
    on, _ = track_clip("p", frames, geometry(frames), 25.0, ON, player_boxes=boxes)
    assert xs(on)[6] == 300.0


REPLACE = replace(MotionConfig(), guide_detour_replacement=True)


def test_replacement_only_keeps_ball_on_player_jump() -> None:
    frames = scenario("player")
    boxes = {f: [PLAYER] for f in frames}
    on, proposals = track_clip("p", frames, geometry(frames), 25.0, ON, player_boxes=boxes)
    part_a, part_a_proposals = track_clip(
        "p", frames, geometry(frames), 25.0, REPLACE, player_boxes=boxes
    )
    assert part_a == on
    assert part_a_proposals == proposals


def test_replacement_only_emits_nothing_without_lock_row() -> None:
    frames = scenario("none")
    off, _ = track_clip("p", frames, geometry(frames), 25.0)
    part_a, _ = track_clip("p", frames, geometry(frames), 25.0, REPLACE, player_boxes={})
    assert part_a == off
