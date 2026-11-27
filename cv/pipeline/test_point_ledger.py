from cv.pipeline import point_ledger
from cv.pipeline.point_ledger import build_ledger


def score_rows(*times: float) -> list[dict]:
    return [
        {
            "t_start": str(time),
            "g1": str(index),
            "g2": "0",
            "p1": "0",
            "p2": "0",
            "sets1": "0",
            "sets2": "0",
        }
        for index, time in enumerate(times)
    ]


def peaks(*times: float) -> list[dict]:
    return [{"t": str(time), "z": "10"} for time in times]


def test_ledger_uses_score_transition_and_splits_quiet_attempts() -> None:
    segments = [{"t_start": "10", "t_end": "40"}]
    scores = [
        {"t_start": "0", "g1": "0", "g2": "0", "p1": "0", "p2": "0", "sets1": "", "sets2": ""},
        {"t_start": "24", "g1": "0", "g2": "0", "p1": "15", "p2": "0", "sets1": "", "sets2": ""},
    ]
    peaks = [{"t": "12", "z": "9"}, {"t": "16", "z": "8"}, {"t": "30", "z": "10"}]

    attempts, held = build_ledger(segments, scores, peaks, peak_z=5.0, quiet_gap_seconds=6.0)

    assert len(attempts) == 2
    assert attempts[0]["confidence"] == "high"
    assert attempts[0]["pt"] == 1
    assert attempts[1]["pt"] == 2
    assert not held


def test_ledger_suppresses_uncorroborated_quiet_gap() -> None:
    attempts, held = build_ledger(
        [{"t_start": "0", "t_end": "30"}],
        score_rows(),
        peaks(5.0, 15.0, 16.0),
        peak_z=5.0,
        quiet_gap_seconds=6.0,
    )

    assert len(attempts) == 1
    assert attempts[0]["rally_t_end"] == 30.0
    assert not held


def test_ledger_score_transition_corroborates_at_inclusive_window_edge() -> None:
    attempts, held = build_ledger(
        [{"t_start": "0", "t_end": "30"}],
        score_rows(0.0, 13.0),
        peaks(5.0, 15.0, 16.0),
        peak_z=5.0,
        quiet_gap_seconds=6.0,
    )

    assert len(attempts) == 2
    assert attempts[0]["rally_t_end"] == 10.0
    assert [row["reason"] for row in held] == ["no_impact_evidence"]


def test_ledger_play_camera_boundary_corroborates_at_inclusive_window_edge() -> None:
    attempts, held = build_ledger(
        [{"t_start": "0", "t_end": "20"}],
        score_rows(),
        peaks(0.0, 6.0),
        peak_z=5.0,
        quiet_gap_seconds=6.0,
    )

    assert len(attempts) == 2
    assert attempts[0]["rally_t_end"] == 3.0
    assert not held


def test_ledger_uses_edges_from_all_play_camera_segments() -> None:
    attempts, _ = build_ledger(
        [
            {"t_start": "0", "t_end": "30"},
            {"t_start": "13", "t_end": "14"},
        ],
        score_rows(),
        peaks(5.0, 15.0, 16.0),
        peak_z=5.0,
        quiet_gap_seconds=6.0,
    )

    first_segment_attempts = [row for row in attempts if row["segment_index"] == 0]
    assert len(first_segment_attempts) == 2
    assert first_segment_attempts[0]["rally_t_end"] == 10.0


def score_state_rows(*entries: tuple[float, str, str]) -> list[dict]:
    return [
        {
            "t": str(time),
            "server": "1",
            "sets_won_1": "0",
            "sets_won_2": "0",
            "set_number": "1",
            "games_1": "2",
            "games_2": "1",
            "points_1": p1,
            "points_2": p2,
            "completed_sets": "",
        }
        for time, p1, p2 in entries
    ]


def test_serve_mode_emits_one_row_per_attempt_with_the_score_it_was_played_on() -> None:
    from cv.pipeline.point_ledger import build_scored_ledger

    attempts = [
        {"rally_t_start": "10.0", "rally_t_end": "13.0"},
        {"rally_t_start": "25.0", "rally_t_end": "40.0"},
    ]
    peaks = [{"t": "10.4", "z": "9"}, {"t": "26.0", "z": "8"}, {"t": "31.0", "z": "7"}]
    scores = score_state_rows((0.0, "0", "0"), (44.0, "15", "0"))

    rows = build_scored_ledger(attempts, peaks, scores, peak_z=5.0)

    assert [row["pt"] for row in rows] == [1, 2]
    assert rows[0]["points_1"] == "0"
    assert rows[0]["impact_count"] == 1
    assert rows[0]["confidence"] == "provisional"
    assert rows[0]["outcome_hint"] == "fault_let_or_unscored"
    assert rows[1]["confidence"] == "high"
    assert rows[1]["outcome_hint"] == "point"
    assert rows[1]["score_transition_t"] == 44.0
    assert rows[1]["games_1"] == "2"


def test_serve_mode_without_a_score_decode_still_emits_attempts() -> None:
    from cv.pipeline.point_ledger import build_scored_ledger

    rows = build_scored_ledger([{"rally_t_start": "5.0", "rally_t_end": "9.0"}], [], [], peak_z=5.0)

    assert len(rows) == 1
    assert rows[0]["score_source"] == "none"
    assert rows[0]["server"] == ""
    assert rows[0]["first_impact_t"] == 5.0


def _decode_rows() -> list[dict]:
    rows = []
    for second in range(0, 60):
        points = "0" if second < 30 else "15"
        rows.append(
            {
                "t": str(float(second)),
                "server": "1",
                "sets_won_1": "0",
                "sets_won_2": "0",
                "set_number": "1",
                "games_1": "0",
                "games_2": "0",
                "points_1": points,
                "points_2": "0",
                "completed_sets": "",
                "score_confidence": "0.9",
                "read_age_seconds": "2.0" if second < 40 else "90.0",
            }
        )
    return rows


def test_the_attached_score_is_read_a_little_way_into_the_rally() -> None:
    """The board is redrawn after the serve, so the second of the serve can be stale."""
    from cv.pipeline.point_ledger import build_scored_ledger

    attempts = [{"rally_t_start": "28.0", "rally_t_end": "36.0"}]

    at_serve = build_scored_ledger(
        attempts, [], _decode_rows(), peak_z=5.0, attach_lookahead_seconds=0.0
    )
    into_rally = build_scored_ledger(
        attempts, [], _decode_rows(), peak_z=5.0, attach_lookahead_seconds=5.0
    )

    assert at_serve[0]["points_1"] == "0"
    assert into_rally[0]["points_1"] == "15"


def test_the_lookahead_never_runs_past_the_end_of_the_rally() -> None:
    from cv.pipeline.point_ledger import build_scored_ledger

    attempts = [{"rally_t_start": "28.0", "rally_t_end": "29.0"}]

    rows = build_scored_ledger(
        attempts, [], _decode_rows(), peak_z=5.0, attach_lookahead_seconds=20.0
    )

    assert rows[0]["points_1"] == "0"


def test_a_state_resting_on_a_stale_read_is_withheld_not_guessed() -> None:
    from cv.pipeline.point_ledger import build_scored_ledger

    attempts = [
        {"rally_t_start": "20.0", "rally_t_end": "24.0"},
        {"rally_t_start": "50.0", "rally_t_end": "54.0"},
    ]

    rows = build_scored_ledger(
        attempts,
        [],
        _decode_rows(),
        peak_z=5.0,
        attach_lookahead_seconds=5.0,
        max_read_age_seconds=15.0,
    )

    assert rows[0]["score_source"] == "score_grammar_v1"
    assert rows[1]["score_source"] == "abstained"
    assert rows[1]["games_1"] == ""
    assert rows[1]["points_1"] == ""
    assert rows[1]["score_confidence"] == ""


def test_a_low_confidence_state_is_withheld_too() -> None:
    from cv.pipeline.point_ledger import build_scored_ledger

    attempts = [{"rally_t_start": "20.0", "rally_t_end": "24.0"}]

    rows = build_scored_ledger(attempts, [], _decode_rows(), peak_z=5.0, min_confidence=0.95)

    assert rows[0]["score_source"] == "abstained"


def _emission(clip: str, frame: float, event_type: str = "contact") -> dict:
    return {"clip": clip, "frame": frame, "event_type": event_type, "abstain": False}


def test_attempt_gap_matches_the_fitters_own_shot_limit() -> None:
    from cv.pipeline.reconstruction import MAX_SHOT_SECONDS

    assert point_ledger.DEFAULT_ATTEMPT_GAP_SECONDS == MAX_SHOT_SECONDS


def test_split_disabled_keeps_one_attempt_carrying_the_point_id() -> None:
    attempts = point_ledger.split_point_attempts(
        "m__pt0001", [[0.0, 100.0], [200.0, 300.0]], [10.0, 250.0], fps=25.0, enabled=False
    )
    assert [row["attempt_id"] for row in attempts] == ["m__pt0001"]
    assert attempts[0]["parent_point"] == "m__pt0001"
    assert attempts[0]["active_spans"] == [[0.0, 100.0], [200.0, 300.0]]


def test_split_cuts_between_active_play_spans() -> None:
    attempts = point_ledger.split_point_attempts(
        "m__pt0001", [[0.0, 100.0], [200.0, 300.0]], [10.0, 250.0], fps=25.0, enabled=True
    )
    assert [row["attempt_id"] for row in attempts] == ["m__pt0001__a01", "m__pt0001__a02"]
    assert [row["parent_point"] for row in attempts] == ["m__pt0001"] * 2
    assert [row["active_spans"] for row in attempts] == [[[0.0, 100.0]], [[200.0, 300.0]]]
    assert attempts[1]["split_reasons"] == ["span_boundary"]


def test_split_cuts_midway_between_contacts_further_apart_than_the_shot_limit() -> None:
    attempts = point_ledger.split_point_attempts(
        "m__pt0001", [[0.0, 400.0]], [10.0, 40.0, 300.0, 330.0], fps=25.0, enabled=True
    )
    assert [row["active_spans"] for row in attempts] == [[[0.0, 170.0]], [[170.0, 400.0]]]
    assert [row["contact_frames"] for row in attempts] == [[10.0, 40.0], [300.0, 330.0]]
    assert attempts[1]["split_reasons"] == ["contact_gap"]


def test_split_leaves_an_ordinary_rally_whole() -> None:
    attempts = point_ledger.split_point_attempts(
        "m__pt0001", [[0.0, 200.0]], [10.0, 50.0, 90.0, 130.0], fps=25.0, enabled=True
    )
    assert [row["attempt_id"] for row in attempts] == ["m__pt0001"]
    assert attempts[0]["attempt_count"] == 1


def test_split_drops_a_span_with_no_contact_rather_than_emitting_dead_time() -> None:
    attempts = point_ledger.split_point_attempts(
        "m__pt0001",
        [[0.0, 100.0], [200.0, 300.0], [400.0, 500.0]],
        [10.0, 250.0],
        fps=25.0,
        enabled=True,
    )
    assert [row["active_spans"] for row in attempts] == [[[0.0, 100.0]], [[200.0, 300.0]]]


def test_split_without_any_contact_keeps_the_point_whole() -> None:
    attempts = point_ledger.split_point_attempts(
        "m__pt0001", [[0.0, 100.0]], [], fps=25.0, enabled=True
    )
    assert [row["attempt_id"] for row in attempts] == ["m__pt0001"]


def test_attempt_ledger_over_a_cohort_counts_attempts_not_points() -> None:
    active_play = {
        "m/pt0001": {"fps": 25.0, "active_spans": [[0.0, 100.0], [200.0, 300.0]]},
        "m/pt0002": {"fps": 25.0, "active_spans": [[0.0, 100.0]]},
    }
    emissions = [
        _emission("m__pt0001", 10.0),
        _emission("m__pt0001", 250.0),
        _emission("m__pt0001", 260.0, "bounce"),
        _emission("m__pt0002", 20.0),
    ]
    off = point_ledger.build_attempt_ledger(active_play, emissions, split_attempts=False)
    on = point_ledger.build_attempt_ledger(active_play, emissions, split_attempts=True)
    assert [row["attempt_id"] for row in off] == ["m__pt0001", "m__pt0002"]
    assert [row["attempt_id"] for row in on] == [
        "m__pt0001__a01",
        "m__pt0001__a02",
        "m__pt0002",
    ]
    assert {row["parent_point"] for row in on} == {"m__pt0001", "m__pt0002"}
    assert [row["contacts"] for row in on] == [1, 1, 1]


def test_attempt_ledger_ignores_abstained_contacts() -> None:
    active_play = {"m/pt0001": {"fps": 25.0, "active_spans": [[0.0, 400.0]]}}
    emissions = [
        _emission("m__pt0001", 10.0),
        {**_emission("m__pt0001", 300.0), "abstain": True},
    ]
    rows = point_ledger.build_attempt_ledger(active_play, emissions, split_attempts=True)
    assert [row["attempt_id"] for row in rows] == ["m__pt0001"]


def test_write_attempt_ledger_round_trips(tmp_path) -> None:
    active_play = {"m/pt0001": {"fps": 25.0, "active_spans": [[0.0, 100.0], [200.0, 300.0]]}}
    emissions = [_emission("m__pt0001", 10.0), _emission("m__pt0001", 250.0)]
    rows = point_ledger.build_attempt_ledger(active_play, emissions, split_attempts=True)
    output = tmp_path / "attempts.csv"
    point_ledger.write_attempt_ledger(output, rows)
    written = point_ledger.read_rows(output)
    assert [row["attempt_id"] for row in written] == ["m__pt0001__a01", "m__pt0001__a02"]
    assert written[1]["active_spans"] == "200:300"
    assert written[1]["split_reasons"] == "span_boundary"


def _attempt(start: float, end: float, **score) -> dict:
    row = {
        "pt": 1,
        "rally_t_start": start,
        "rally_t_end": end,
        "first_impact_t": start,
        "impact_count": 1,
        "score_transition_t": "",
        "confidence": "provisional",
        "outcome_hint": "fault_let_or_unscored",
    }
    row.update({column: "" for column in point_ledger.SCORE_COLUMNS})
    row.update(score)
    return row


def _served(start: float, end: float, points: tuple[str, str], **extra) -> dict:
    return _attempt(
        start,
        end,
        server="1",
        sets_won_1="0",
        sets_won_2="0",
        set_number="1",
        games_1="0",
        games_2="0",
        points_1=points[0],
        points_2=points[1],
        completed_sets="",
        **extra,
    )


def test_a_fault_and_its_second_serve_are_one_point() -> None:
    rows = [_served(10.0, 14.0, ("15", "0")), _served(24.0, 40.0, ("15", "0"))]
    assert point_ledger.group_attempts_into_points(rows) == [[0, 1]]


def test_a_moved_score_opens_a_new_point() -> None:
    rows = [_served(10.0, 14.0, ("15", "0")), _served(24.0, 40.0, ("30", "0"))]
    assert point_ledger.group_attempts_into_points(rows) == [[0], [1]]


def test_a_serve_after_the_continuation_gap_opens_a_new_point() -> None:
    rows = [_served(10.0, 14.0, ("15", "0")), _served(60.0, 70.0, ("15", "0"))]
    assert point_ledger.group_attempts_into_points(rows) == [[0], [1]]


def test_an_abstained_attempt_inherits_the_standing_state() -> None:
    rows = [
        _served(10.0, 14.0, ("15", "0")),
        _attempt(20.0, 30.0),
        _served(40.0, 50.0, ("30", "0")),
    ]
    assert point_ledger.group_attempts_into_points(rows) == [[0, 1], [2]]


def test_annotate_points_labels_every_row() -> None:
    rows = [_served(10.0, 14.0, ("15", "0")), _served(24.0, 40.0, ("15", "0"))]
    point_ledger.annotate_points(rows)
    assert [row["attempt_role"] for row in rows] == ["first_serve", "continuation"]
    assert [row["point_index"] for row in rows] == [1, 1]
    assert [row["attempts_in_point"] for row in rows] == [2, 2]


def test_collapse_to_points_runs_the_first_serve_to_the_last_end() -> None:
    rows = [
        _served(10.0, 14.0, ("15", "0")),
        _served(24.0, 40.0, ("15", "0"), score_transition_t=41.0),
    ]
    points = point_ledger.collapse_to_points(rows)
    assert len(points) == 1
    assert points[0]["rally_t_start"] == 10.0
    assert points[0]["rally_t_end"] == 40.0
    assert points[0]["impact_count"] == 2
    assert points[0]["confidence"] == "high"
    assert points[0]["outcome_hint"] == "point"
    assert "attempt_role" not in points[0]


def test_the_point_ledger_writes_the_point_columns(tmp_path) -> None:
    rows = [_served(10.0, 14.0, ("15", "0")), _served(24.0, 40.0, ("15", "0"))]
    point_ledger.annotate_points(rows)
    output = tmp_path / "ledger.csv"
    point_ledger.write_ledger(output, rows)
    written = point_ledger.read_rows(output)
    assert [row["point_index"] for row in written] == ["1", "1"]
    assert [row["attempt_role"] for row in written] == ["first_serve", "continuation"]


def _write_csv(path, fields, rows) -> None:
    import csv

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _serve_mode_inputs(tmp_path):
    attempts = tmp_path / "serve_attempts_v1.csv"
    _write_csv(
        attempts,
        ["rally_t_start", "rally_t_end"],
        [
            {"rally_t_start": 10.0, "rally_t_end": 14.0},
            {"rally_t_start": 24.0, "rally_t_end": 40.0},
            {"rally_t_start": 100.0, "rally_t_end": 120.0},
        ],
    )
    score_state = tmp_path / "score_state_v1.csv"
    _write_csv(
        score_state,
        ["t", *point_ledger.SCORE_COLUMNS],
        [
            {
                "t": 9.0,
                "server": "1",
                "sets_won_1": "0",
                "sets_won_2": "0",
                "set_number": "1",
                "games_1": "0",
                "games_2": "0",
                "points_1": "15",
                "points_2": "0",
                "completed_sets": "",
            },
            {
                "t": 95.0,
                "server": "1",
                "sets_won_1": "0",
                "sets_won_2": "0",
                "set_number": "1",
                "games_1": "0",
                "games_2": "0",
                "points_1": "30",
                "points_2": "0",
                "completed_sets": "",
            },
        ],
    )
    peaks = tmp_path / "serve_audio_peaks_v1.csv"
    _write_csv(peaks, ["t", "z"], [{"t": 11.0, "z": 9.0}, {"t": 101.0, "z": 9.0}])
    return attempts, score_state, peaks


def _run_point_ledger(monkeypatch, tmp_path, extra: list[str]) -> tuple[list[dict], dict]:
    import json
    import sys

    attempts, score_state, peaks = _serve_mode_inputs(tmp_path)
    output = tmp_path / "automatic_point_ledger_v1.csv"
    report = tmp_path / "automatic_point_ledger_v1.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "point_ledger",
            "--mode",
            "serve",
            "--attempts",
            str(attempts),
            "--score-state",
            str(score_state),
            "--serve-peaks",
            str(peaks),
            "--output",
            str(output),
            "--report",
            str(report),
            *extra,
        ],
    )
    point_ledger.main()
    return point_ledger.read_rows(output), json.loads(report.read_text())


def test_the_serve_ledger_groups_attempts_into_points_by_default(monkeypatch, tmp_path) -> None:
    rows, report = _run_point_ledger(monkeypatch, tmp_path, [])

    # one row per detected serve, which is the unit every downstream clip is cut for
    assert len(rows) == 3
    assert [row["point_index"] for row in rows] == ["1", "1", "2"]
    assert [row["attempt_role"] for row in rows] == [
        "first_serve",
        "continuation",
        "first_serve",
    ]
    assert [row["attempts_in_point"] for row in rows] == ["2", "2", "1"]
    assert report["attempts"] == 3
    assert report["score_points"] == 2
    assert report["continuation_attempts"] == 1
    assert report["multi_attempt_points"] == 1
    assert report["point_continuation_gap_seconds"] == 15.0


def test_a_shorter_continuation_gap_splits_the_second_serve_off(monkeypatch, tmp_path) -> None:
    rows, report = _run_point_ledger(monkeypatch, tmp_path, ["--point-continuation-gap", "5"])

    assert [row["point_index"] for row in rows] == ["1", "2", "3"]
    assert report["score_points"] == 3
    assert report["continuation_attempts"] == 0


def test_point_rows_are_still_available_behind_the_flag(monkeypatch, tmp_path) -> None:
    rows, report = _run_point_ledger(monkeypatch, tmp_path, ["--rows", "points"])

    assert len(rows) == 2
    assert [row["rally_t_start"] for row in rows] == ["10.0", "100.0"]
    assert rows[0]["rally_t_end"] == "40.0"
    assert "attempt_role" not in rows[0]
    assert report["rows"] == "points"


def _stale_rows() -> list[dict]:
    """Board read at t=10 (age 0), then hidden: age grows one second per second."""
    rows = []
    for second in range(0, 80):
        rows.append(
            {
                "t": str(float(second)), "server": "1", "sets_won_1": "0", "sets_won_2": "0",
                "set_number": "1", "games_1": "2", "games_2": "0", "points_1": "0",
                "points_2": "0", "completed_sets": "", "score_confidence": "1.0",
                "read_age_seconds": str(float(max(0, second - 10))),
            }
        )  # fmt: skip
    return rows


def test_stale_score_bridge_is_off_by_default_and_attaches_when_no_attempt_intervenes() -> None:
    from cv.pipeline.point_ledger import STALE_BRIDGE_SOURCE, build_scored_ledger

    attempts = [{"rally_t_start": "2.0", "rally_t_end": "6.0"},
                {"rally_t_start": "25.0", "rally_t_end": "31.0"}]  # fmt: skip
    off = build_scored_ledger(attempts, [], _stale_rows(), peak_z=5.0)
    assert off[1]["score_source"] == "abstained" and off[1]["games_1"] == ""
    on = build_scored_ledger(attempts, [], _stale_rows(), peak_z=5.0, stale_bridge_max_age=120.0)
    assert on[1]["score_source"] == STALE_BRIDGE_SOURCE
    assert (on[1]["games_1"], on[1]["points_1"]) == ("2", "0")
    assert on[0]["score_source"] == "score_grammar_v1"


def test_stale_score_bridge_refuses_when_an_attempt_lies_after_the_read() -> None:
    from cv.pipeline.point_ledger import build_scored_ledger

    attempts = [{"rally_t_start": "12.0", "rally_t_end": "16.0"},
                {"rally_t_start": "40.0", "rally_t_end": "46.0"}]  # fmt: skip
    on = build_scored_ledger(attempts, [], _stale_rows(), peak_z=5.0, stale_bridge_max_age=120.0)
    assert on[1]["score_source"] == "abstained"
    late = [{"rally_t_start": "70.0", "rally_t_end": "76.0"}]
    on = build_scored_ledger(late, [], _stale_rows(), peak_z=5.0, stale_bridge_max_age=30.0)
    assert on[0]["score_source"] == "abstained"  # older than the bridge's own limit


def _decoded(t: float, p1: str, p2: str, age: float = 0.0, games=(0, 0), server: int = 1) -> dict:
    return {"t": str(t), "server": str(server), "sets_won_1": "0", "sets_won_2": "0",
            "set_number": "1", "games_1": str(games[0]), "games_2": str(games[1]),
            "points_1": p1, "points_2": p2, "completed_sets": "",
            "score_confidence": "1.0", "read_age_seconds": str(age)}  # fmt: skip


def _abstained(start: float, end: float) -> dict:
    row = {"rally_t_start": str(start), "rally_t_end": str(end), "reasons": "serve_model",
           "score_source": "abstained"}  # fmt: skip
    row.update({column: "" for column in point_ledger.SCORE_COLUMNS})
    return row


def test_gap_fill_same_state_on_both_sides() -> None:
    # board seen at 0 s (15-0), hidden, seen again at 100 s still 15-0: the attempt at 40 s
    # was a fault, so it was played on 15-0
    scores = [_decoded(0, "15", "0")] + [_decoded(t, "15", "0", age=t) for t in range(1, 100)]
    scores.append(_decoded(100, "15", "0"))
    rows = [_abstained(40, 50)]
    assert point_ledger.fill_bracketed_gaps(rows, scores, attach_lookahead_seconds=3.0) == 1
    assert (rows[0]["points_1"], rows[0]["points_2"]) == ("15", "0")
    assert rows[0]["score_source"] == point_ledger.GAP_FILL_SOURCE


def test_gap_fill_counts_points_on_a_unique_path() -> None:
    # 15-0 before, 40-0 after: one player won both points; two attempts (two points) in between
    scores = [_decoded(0, "15", "0"), _decoded(200, "40", "0")]
    rows = [_abstained(40, 60), _abstained(120, 140)]
    assert point_ledger.fill_bracketed_gaps(rows, scores, attach_lookahead_seconds=3.0) == 2
    assert [(r["points_1"], r["points_2"]) for r in rows] == [("15", "0"), ("30", "0")]


def test_gap_fill_abstains_when_the_path_or_the_count_is_ambiguous() -> None:
    # 15-0 -> 30-15 can be won in either order; and a third attempt breaks the count
    rows = [_abstained(40, 60), _abstained(120, 140)]
    scores = [_decoded(0, "15", "0"), _decoded(200, "30", "15")]
    assert point_ledger.fill_bracketed_gaps(rows, scores, attach_lookahead_seconds=3.0) == 0
    rows = [_abstained(40, 60), _abstained(100, 110), _abstained(150, 160)]
    scores = [_decoded(0, "15", "0"), _decoded(200, "40", "0")]
    assert point_ledger.fill_bracketed_gaps(rows, scores, attach_lookahead_seconds=3.0) == 0


def test_gap_fill_abstains_on_repeated_deuce() -> None:
    # 40-40 before and after with an attempt ending in between: two points (Ad, back to deuce)
    # or a fault, so the state of the attempt is ambiguous
    scores = [_decoded(0, "40", "40"), _decoded(100, "40", "40")]
    rows = [_abstained(40, 50)]
    assert point_ledger.fill_bracketed_gaps(rows, scores, attach_lookahead_seconds=3.0) == 0


# Hawk-Eye play-by-play (hawkeye/play_by_play/<id>_pbp.csv), one character per point in order:
# the point winner and the server, as board rows (row 1 = the match's first server).  Both
# matches hold 7-6 tiebreaks; MS086's third (deciding) set ends in one.
HAWKEYE_TIEBREAK_MATCHES = {
    "atp_courtvision_2025_352_MS034": (
        "1211111212121211212112212112121121222111122221111212222122222221211221211222111122212121"
        "121222222212111122112121212211112211222121111212222122111211221221111222221112121112122222",
        "1111122222211111111112222222222222222111122221111222221111122221111111111222222222212211"
        "221122122222111122222222222211112222221111112222221111111111222221111222211111121122112211",
        ((6, 7), (6, 7)),
    ),
    "atp_courtvision_2026_403_MS086": (
        "2211112221211111222121121122221111221221112121221122212112121211221222212222112222211211"
        "2222111211222121211212211111221212112111222211212212111222211111212222211211111221111111"
        "2212211112221221221222221211121121212121222",
        "1111112222211112222221111122221111222221111122222222111111111111222221221122112222211111"
        "2222111112222221111112222221111111111112222211111111112222211112222221111111122222211112"
        "2222211112222211111122221111121122112211221",
        ((6, 7), (6, 4), (6, 7)),
    ),
}


def test_point_server_follows_hawkeye_through_tiebreaks(tmp_path) -> None:
    from cv.pipeline import score_grammar as sg

    rules = sg.MatchRules(best_of=3, deciding_tiebreak_target=7)
    for match, (winners, servers, final) in HAWKEYE_TIEBREAK_MATCHES.items():
        state = sg.ScoreState((), (0, 0), (0, 0), 1)
        rows, tiebreak = [], set()
        for index, (winner, server) in enumerate(zip(winners, servers, strict=True)):
            row = {"pt": index + 1, **state.as_columns()}
            rows.append(row)
            assert point_ledger.row_point_server(row) == server, (match, index)
            if state.in_tiebreak:
                tiebreak.add(index)
            state = sg.award_point(state, int(winner) - 1, rules)
        assert state.completed == final
        assert len(tiebreak) > 20
        # the game-server column alone misses about half the tiebreak serves and nothing else
        missed = {i for i, (r, s) in enumerate(zip(rows, servers)) if str(r["server"]) != s}
        assert missed < tiebreak and len(missed) >= len(tiebreak) // 2 - 1
        output = tmp_path / f"{match}.csv"
        point_ledger.write_ledger(output, rows)
        assert "".join(r["point_server"] for r in point_ledger.read_rows(output)) == servers


def test_point_server_column_is_blank_without_a_state_and_switchable(tmp_path, monkeypatch) -> None:
    rows = [{"pt": 1, "games_1": "", "server": ""}]
    point_ledger.write_ledger(tmp_path / "on.csv", rows)
    assert point_ledger.read_rows(tmp_path / "on.csv")[0]["point_server"] == ""
    monkeypatch.setenv(point_ledger.ENV_POINT_SERVER, "off")
    point_ledger.write_ledger(tmp_path / "off.csv", rows)
    assert "point_server" not in point_ledger.read_rows(tmp_path / "off.csv")[0]
