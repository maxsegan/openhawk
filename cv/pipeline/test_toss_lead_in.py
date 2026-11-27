from cv.pipeline.toss_lead_in import extend_toss_starts

SHOTS = [
    dict(t_start=0.0, t_end=10.0, view="play", play=0.99),
    dict(t_start=10.0, t_end=14.0, view="closeup", play=0.01),
    dict(t_start=14.0, t_end=25.0, view="play", play=0.99),
    dict(t_start=25.0, t_end=30.0, view="replay", play=0.02),
    dict(t_start=30.0, t_end=40.0, view="play", play=0.99),
]


def attempt(t0, t1):
    return {"rally_t_start": t0, "rally_t_end": t1, "start_score": 0.9, "end_score": 0.9}


def test_off_is_identity():
    rows = [attempt(14.2, 20.0)]
    assert extend_toss_starts(rows, SHOTS, 0.0) == rows


def test_start_at_cut_from_closeup_moves_back():
    out = extend_toss_starts([attempt(1.0, 6.0), attempt(14.2, 20.0)], SHOTS, 2.0)
    assert out[1]["rally_t_start"] == 12.0
    assert out[1]["toss_lead_in_seconds"] == 2.2
    assert out[1]["rally_t_end"] == 20.0
    assert "toss_lead_in_seconds" not in out[0]


def test_lead_in_capped_by_previous_shot_and_previous_attempt():
    out = extend_toss_starts([attempt(1.0, 13.0), attempt(14.2, 20.0)], SHOTS, 5.0)
    assert out[1]["rally_t_start"] == 13.0  # previous attempt ended at 13.0
    out = extend_toss_starts([attempt(14.2, 20.0)], SHOTS, 9.0)
    assert out[0]["rally_t_start"] == 10.0  # close-up shot starts at 10.0


def test_moves_after_any_view_but_not_mid_shot():
    out = extend_toss_starts([attempt(30.2, 35.0), attempt(16.0, 20.0)], SHOTS, 2.0)
    assert [r["rally_t_start"] for r in out] == [16.0, 28.0]
    assert "toss_lead_in_seconds" not in out[0]


def test_runner_switch_flags_default_off():
    from cv.pipeline.broadcast_runner import point_capture_switch_flags as flags

    assert flags("serve_attempts", {}) == [] and flags("point_ledger", {}) == []
    assert flags("serve_attempts", {"TENNIS_PC_TOSS_LEADIN": "2"}) == ["--toss-lead-in", "2.0"]
    assert flags("point_ledger", {"TENNIS_PC_STALE_SCORE_BRIDGE": "on"}) == ["--stale-score-bridge"]


def test_runner_name_filter_flag():
    from cv.pipeline.broadcast_runner import point_capture_switch_flags as flags

    assert flags("score_state", {}) == []
    assert flags("score_state", {"TENNIS_PC_SCORE_NAME_FILTER": "on"}) == ["--drop-foreign-boards"]


def test_runner_start_flags():
    from cv.pipeline.broadcast_runner import point_capture_switch_flags as flags

    env = {
        "TENNIS_PC_MASKED_START_RESCUE": "on",
        "TENNIS_PC_ONSET_START": "0.4",
        "TENNIS_PC_QUIET_SPLIT": "5",
    }
    assert flags("serve_attempts", env) == [
        "--quiet-split", "5.0", "--masked-start-rescue", "--onset-start-threshold", "0.4",
    ]  # fmt: skip


def test_runner_mixed_windows_flag():
    from cv.pipeline.broadcast_runner import point_capture_switch_flags as flags

    assert flags("shot_views", {}) == []
    assert flags("shot_views", {"TENNIS_PC_MIXED_SHOT_WINDOWS": "on"}) == ["--mixed-shot-windows"]


def test_runner_points_only_boards_flag():
    from cv.pipeline.broadcast_runner import point_capture_switch_flags as flags

    env = {"TENNIS_PC_POINTS_ONLY_BOARDS": "on", "TENNIS_PC_SCORE_NAME_FILTER": "on"}
    assert flags("score_state", env) == ["--drop-foreign-boards", "--points-only-boards"]
