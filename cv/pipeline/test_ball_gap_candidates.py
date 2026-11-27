from cv.pipeline import automatic_ball_track as abt
from cv.pipeline.ball_gap_candidates import GapCandidateConfig, complete_clip

FIELDS = ["clip", "frame", "x", "y", "x_native", "y_native", "track_id", "score", "sources"]


def row(frame, x, y, sources="coarse_lock"):
    return dict(zip(FIELDS, ["c", f"f_{frame:04d}.jpg", x / 2, y / 2, x, y, 0, 0.5, sources]))


def test_measured_rows_never_move_and_only_agreeing_candidates_are_adopted():
    rows = [row(1, 100, 100), row(2, 110, 100), row(3, 120, 100), row(6, 150, 100)]
    status = {1: abt.VISIBLE, 2: abt.VISIBLE, 3: abt.DERIVED, 6: abt.VISIBLE}
    candidates = {
        ("c", 1): [(400.0, 400.0, 0.9, "sliding_wasb")],  # far from a measured row
        ("c", 3): [(122.0, 101.0, 0.3, "sliding_wasb")],  # agrees with the derived row
        ("c", 4): [(131.0, 100.0, 0.4, "sliding_wasb"), (132.0, 100.5, 0.4, "far_native_wasb")],
        ("c", 5): [(140.0, 100.0, 0.4, "sliding_wasb")],  # single stream: not filled
    }
    out, counts = complete_clip(rows, status, candidates, "c", GapCandidateConfig())
    # (rows move 10 px/frame, above the default 1.5 px/frame motion guard)
    by = {abt.native_frame(r["frame"]): r for r in out}
    assert by[1]["x_native"] == 100 and by[2]["x_native"] == 110 and by[6]["x_native"] == 150
    assert by[3]["x_native"] == 122.0 and by[3]["sources"].startswith("gap_candidate:promote")
    assert (
        by[4]["sources"].startswith("gap_candidate:fill") and "far_native_wasb" in by[4]["sources"]
    )
    assert 5 not in by
    assert counts == {"promoted": 1, "filled": 1, "derived_kept": 0}


def test_derived_row_without_candidate_is_kept_as_derived():
    rows = [row(1, 100, 100), row(2, 110, 100)]
    status = {1: abt.VISIBLE, 2: abt.DERIVED}
    out, counts = complete_clip(
        rows, status, {("c", 2): [(150.0, 100.0, 0.9, "s")]}, "c", GapCandidateConfig()
    )
    assert out[1]["sources"] == "coarse_lock" and counts["derived_kept"] == 1


def test_motion_guard_refuses_static_locks():
    rows = [row(1, 100, 100), row(2, 100.5, 100), row(4, 101, 100)]
    status = {1: abt.VISIBLE, 2: abt.VISIBLE, 4: abt.VISIBLE}
    cands = {("c", 3): [(100.8, 100.0, 0.4, "a"), (100.9, 100.0, 0.4, "b")]}
    _, moving = complete_clip(rows, status, cands, "c", GapCandidateConfig(min_motion_px=0.0))
    _, guarded = complete_clip(rows, status, cands, "c", GapCandidateConfig(min_motion_px=1.5))
    assert moving["filled"] == 1 and guarded["filled"] == 0
