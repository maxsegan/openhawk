from cv.pipeline.clip_tail_extension import extend_clip_ends

SHOTS = [
    dict(t_start=0.0, t_end=10.0, view="play", play=0.99),
    dict(t_start=10.0, t_end=14.0, view="closeup", play=0.01),
    dict(t_start=14.0, t_end=25.0, view="play", play=0.99),
]


def attempt(t0, t1):
    return {"rally_t_start": t0, "rally_t_end": t1, "start_score": 0.9, "end_score": 0.9}


def test_off_is_identity():
    rows = [attempt(1.0, 9.7)]
    assert extend_clip_ends(rows, SHOTS, 0.0) == rows


def test_end_moves_to_cut_at_most():
    out = extend_clip_ends([attempt(1.0, 9.7), attempt(15.0, 18.0)], SHOTS, 0.6)
    assert out[0]["rally_t_end"] == 10.0 and out[0]["clip_tail_seconds"] == 0.3
    assert out[1]["rally_t_end"] == 18.6 and out[1]["rally_t_start"] == 15.0


def test_end_at_cut_or_in_closeup_unchanged():
    out = extend_clip_ends([attempt(1.0, 10.0), attempt(10.5, 12.0)], SHOTS, 0.6)
    assert out == [attempt(1.0, 10.0), attempt(10.5, 12.0)]


def test_capped_by_next_start():
    out = extend_clip_ends([attempt(15.0, 18.0), attempt(18.2, 22.0)], SHOTS, 0.6)
    assert out[0]["rally_t_end"] == 18.2


def test_runner_switch_flag():
    from cv.pipeline.broadcast_runner import point_capture_switch_flags as flags

    assert flags("serve_attempts", {}) == []
    assert flags("serve_attempts", {"TENNIS_PC_CLIP_TAIL": "0.6"}) == ["--clip-tail", "0.6"]
