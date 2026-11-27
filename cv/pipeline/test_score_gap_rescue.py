import numpy as np

from cv.pipeline.broadcast_runner import point_capture_switch_flags
from cv.pipeline.score_gap_rescue import rescue


def _row(t0, t1):
    return {"rally_t_start": t0, "rally_t_end": t1, "start_score": 0.9, "end_score": 0.9}


def test_rescues_only_empty_board_intervals_above_the_bar():
    times = np.arange(0.0, 120.0, 0.5)
    scores = np.zeros_like(times)
    scores[times == 45.0] = 0.6  # interval 40-60 holds no attempt: rescued
    scores[times == 85.0] = 0.2  # interval 80-100 has no attempt but a weak peak: left alone
    scores[times == 25.0] = 0.9  # interval 20-40 already holds an attempt
    attempts = [_row(22.0, 30.0)]
    merged, added = rescue(
        attempts, times, scores, np.array([20.0, 40.0, 60.0, 80.0, 100.0]), threshold=0.5
    )
    assert [a["rally_t_start"] for a in added] == [45.0]
    assert added[0]["rally_t_end"] == 60.0
    assert len(merged) == 2


def test_short_intervals_and_lead_are_respected():
    times = np.arange(0.0, 60.0, 0.5)
    scores = np.zeros_like(times)
    scores[times == 13.0] = 0.9  # inside the last LEAD seconds before the change at 14
    merged, added = rescue([], times, scores, np.array([5.0, 14.0, 18.0]), threshold=0.5)
    assert added == []


def test_switch_maps_to_flag():
    assert point_capture_switch_flags("serve_attempts", {"TENNIS_PC_SCORE_GAP_RESCUE": "0.5"}) == [
        "--score-gap-rescue",
        "0.5",
    ]
    assert point_capture_switch_flags("serve_attempts", {}) == []
