import json

import pytest

from cv.pipeline import broadcast_source, cadence_gate_bypass, source_timebase
from cv.pipeline.point_validity import compose_point_gate

SWITCH = cadence_gate_bypass.SWITCH


def _held(reasons):
    return {
        "match_id": "match",
        "clip": "pt0001",
        "decision": "timing_hold",
        "reasons": reasons,
        "active_duplicate_rate": 0.22,
        "duplicate_frames": [4, 10],
    }


def _gate(cadence_row):
    active = {"match/pt0001": {"point_valid": True, "reasons": []}}
    tracking = [{"match_id": "match", "clip": "pt0001", "quality_risk": 0.0, "decision": "retain"}]
    report = compose_point_gate(
        active, tracking, maximum_invalid_fraction=None, frame_cadence_rows=[cadence_row]
    )
    return report["rows"][0]


def test_switch_is_off_by_default_and_strict(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    assert not cadence_gate_bypass.enabled()
    monkeypatch.setenv(SWITCH, "on")
    with pytest.raises(ValueError):
        cadence_gate_bypass.enabled()
    monkeypatch.setenv(SWITCH, "dev")
    assert cadence_gate_bypass.enabled()


def test_point_gate_releases_only_repeated_picture_holds(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    off = _gate(_held(["systematic_repeated_visual_frames"]))
    assert off["hard_timing_failure"] and off["decision"] == "hold"
    assert "cadence_gate_bypass" not in off

    monkeypatch.setenv(SWITCH, "dev")
    on = _gate(_held(["systematic_repeated_visual_frames"]))
    assert not on["hard_timing_failure"] and on["decision"] == "retain"
    assert on["frame_cadence_decision"] == "timing_hold"
    assert on["cadence_gate_bypass"]["timestamps"] == "native_unchanged"
    # A clock gap or epoch cut is not a repeated picture: still held.
    gap = _gate(_held(["systematic_repeated_visual_frames", "source_timestamp_gap"]))
    assert gap["hard_timing_failure"] and gap["decision"] == "hold"


def test_fully_held_reel_proceeds_only_under_bypass(tmp_path, monkeypatch):
    from argparse import Namespace

    from cv.pipeline.run_contacts_pipeline import Stage, accept_partial_timing_holds

    args = Namespace(out=str(tmp_path), match="match", allow_partial_timing_holds=True)
    monkeypatch.delenv("TENNIS_TIMING_HOLD_CONTEXT", raising=False)
    stage = Stage("frame_cadence", ["true"], [])
    (tmp_path / "frame_cadence_v1.json").write_text(json.dumps({"points": 6, "timing_holds": 6}))
    monkeypatch.delenv(SWITCH, raising=False)
    assert accept_partial_timing_holds(args, stage, 2) is None
    monkeypatch.setenv(SWITCH, "dev")
    disposition = accept_partial_timing_holds(args, stage, 2)
    assert disposition["timing_held_points"] == 6
    assert disposition["cadence_gate_bypass"]["fully_held_reel"] is True
    assert accept_partial_timing_holds(args, stage, 1) is None


def test_repeated_picture_rows_keep_frames_and_timestamps(tmp_path, monkeypatch):
    rows = [
        {"frame": frame, "status": "visible", "x1080": 10.0 * frame, "y1080": 5.0}
        for frame in range(1, 12)
    ]
    cadence = {"rows": [_held(["systematic_repeated_visual_frames"])]}
    (tmp_path / "frame_cadence_v1.json").write_text(json.dumps(cadence))
    monkeypatch.delenv(SWITCH, raising=False)
    same, receipt = cadence_gate_bypass.repeated_picture_rows_for_clip(rows, tmp_path, "pt0001")
    assert same is rows and receipt is None

    monkeypatch.setenv(SWITCH, "dev")
    out, receipt = cadence_gate_bypass.repeated_picture_rows_for_clip(rows, tmp_path, "pt0001")
    assert [row["frame"] for row in out] == list(range(1, 12))
    marked = [row["frame"] for row in out if row["status"] == "unsupported"]
    assert marked == [4, 10] and receipt["marked_frames"] == [4, 10]
    assert out[3]["x1080"] == 40.0 and out[3]["original_tracker_status"] == "visible"
    assert out[3]["native_image_support"] == cadence_gate_bypass.REPEATED_PICTURE
    # A timing-usable point is untouched even with the bypass on.
    usable = {**cadence["rows"][0], "decision": "timing_usable", "reasons": []}
    (tmp_path / "frame_cadence_v1.json").write_text(json.dumps({"rows": [usable]}))
    same, receipt = cadence_gate_bypass.repeated_picture_rows_for_clip(rows, tmp_path, "pt0001")
    assert same is rows and receipt is None


def test_source_cadence_never_heals_under_bypass(monkeypatch, tmp_path):
    healed = {
        "schema": "source_cadence_audit_v1",
        "decision": "healed",
        "action": "heal_regular_duplicate_cadence",
        "reason": "",
        "processing_fps": 25.0,
        "effective_unique_fps": 25.0,
    }
    monkeypatch.setattr(broadcast_source, "_source_cadence", lambda *a, **k: dict(healed))
    metadata = {"fps": 50.0}
    monkeypatch.delenv(SWITCH, raising=False)
    assert broadcast_source.source_cadence(tmp_path / "v.mkv", metadata) == healed
    monkeypatch.setenv(SWITCH, "dev")
    result = broadcast_source.source_cadence(tmp_path / "v.mkv", metadata)
    assert result["decision"] == "point_gated"
    assert result["processing_fps"] == 50.0
    assert result["cadence_gate_bypass"]["native_instead_of"] == "heal_regular_duplicate_cadence"


def test_cpu_timebase_audit_skips_nvdec(monkeypatch, tmp_path):
    def refuse(*args, **kwargs):
        raise AssertionError("NVDEC must not run for decoder='cpu'")

    monkeypatch.setattr(source_timebase, "_audit_on_nvdec", refuse)
    video = tmp_path / "missing.mkv"
    report = source_timebase.audit_source_timebase(video, 25.0, decoder="cpu")
    assert report["completed"] is False  # FFprobe ran (and failed on the missing file)
    with pytest.raises(ValueError):
        source_timebase.audit_source_timebase(video, 25.0, decoder="gpu")


def test_keep_repeats_ablation_keeps_rows(tmp_path, monkeypatch):
    rows = [
        {"frame": frame, "status": "visible", "x1080": 1.0, "y1080": 2.0} for frame in range(1, 12)
    ]
    (tmp_path / "frame_cadence_v1.json").write_text(
        json.dumps({"rows": [_held(["systematic_repeated_visual_frames"])]})
    )
    monkeypatch.setenv(SWITCH, "dev_keep_repeats")
    assert cadence_gate_bypass.enabled()
    out, receipt = cadence_gate_bypass.repeated_picture_rows_for_clip(rows, tmp_path, "pt0001")
    assert out is rows and receipt["policy"] == "repeated_picture_rows_kept_v1"
    assert _gate(_held(["systematic_repeated_visual_frames"]))["decision"] == "retain"
