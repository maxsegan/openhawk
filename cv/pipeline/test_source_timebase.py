import math
import shutil
import subprocess
from pathlib import Path

import pytest

from cv.pipeline.source_timebase import audit_source_timebase, audit_timestamps, frame_pts


def test_compact_parser_keeps_missing_frame_pts_and_ignores_side_data():
    assert list(
        frame_pts(
            [
                "frame|pts_time=0.000000|side_data=sei\n",
                "side_data|ignored=true\n",
                "frame|pts_time=N/A\n",
                "frame\n",
                "frame|pts_time=0.120000\n",
            ]
        )
    ) == [0.0, None, None, 0.12]


@pytest.mark.parametrize("fps", [25.0, 50.0, 30000 / 1001, 60000 / 1001])
def test_global_pts_accepts_native_cadence_and_nonzero_origin(fps):
    report = audit_timestamps((round(12.345 + i / fps, 3) for i in range(400)), fps)
    assert report["nominal_timeline_valid"] is True
    assert report["frames"] == 400
    assert report["first_pts_seconds"] == 12.345


@pytest.mark.parametrize("bad", [None, math.nan, math.inf, 4.0, 2.0])
def test_gap_duplicate_backward_or_missing_pts_cannot_hide_between_samples(bad):
    timestamps = [i / 25 for i in range(500)]
    timestamps[100] = bad  # 4.0 duplicates the next row after we move that row below.
    timestamps[101] = 4.0
    report = audit_timestamps(iter(timestamps), 25.0)
    assert report["nominal_timeline_valid"] is False
    assert report["invalid_frames"] >= 1


def test_regular_local_intervals_cannot_hide_global_clock_drift():
    report = audit_timestamps((i / 25 + i * 0.0001 for i in range(20000)), 25.0)
    assert report["nominal_timeline_valid"] is False
    assert report["maximum_nominal_phase_error_seconds"] > 1.0
    assert len(report["invalid_examples"]) == 32


@pytest.mark.parametrize("values", [[], [0.0]])
def test_insufficient_frames_are_not_a_valid_match_clock(values):
    assert audit_timestamps(values, 25.0)["nominal_timeline_valid"] is False


@pytest.mark.parametrize("fps", [0.0, -25.0, math.nan, math.inf])
def test_invalid_cadence_fails(fps):
    with pytest.raises(ValueError, match="finite and positive"):
        audit_timestamps([], fps)


@pytest.mark.skipif(not shutil.which("ffprobe") or not shutil.which("ffmpeg"), reason="ffmpeg")
def test_real_decoded_b_frame_stream_preserves_presentation_order(tmp_path):
    video = tmp_path / "native.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x96:rate=30000/1001",
            "-t",
            "1",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            str(video),
        ],
        check=True,
    )
    report = audit_source_timebase(video, 30000 / 1001)
    assert report["completed"] is True
    assert report["nominal_timeline_valid"] is True
    assert report["frames"] == 30
    bad = audit_source_timebase(tmp_path / "missing.mp4", 25.0)
    assert bad["completed"] is False
    assert bad["nominal_timeline_valid"] is False


@pytest.mark.skipif(not shutil.which("ffprobe") or not shutil.which("ffmpeg"), reason="ffmpeg")
def test_video_clock_does_not_initialize_unrelated_opus_eof_parser(tmp_path):
    video = tmp_path / "generated_valid_opus.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x96:rate=25",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-t",
            "1",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-c:a",
            "libopus",
            str(video),
        ],
        check=True,
    )
    report = audit_source_timebase(video, 25.0)
    assert report["frames"] == 25
    assert report["completed"] is True
    assert report["nominal_timeline_valid"] is True
    assert report["decoder_error_excerpt"] == ""
    assert report["stream_information_discovery"] is False
    assert report["audio_integrity"] == "not_audited_by_video_clock_scan"
    assert "-nofind_stream_info" in report["command"]


def test_local_defects_are_located_but_a_later_phase_shift_is_not():
    # A two-frame gap after frame 5: one interval defect, then every later frame is only
    # phase-shifted.
    timestamps = [i / 25 for i in range(5)] + [(i + 2) / 25 for i in range(5, 20)]
    report = audit_timestamps(timestamps, 25.0)
    assert report["nominal_timeline_valid"] is False
    assert report["invalid_frames"] == 15
    assert report["local_defect_frames"] == 1
    assert report["local_defect_spans"] == [[6, 6, 4 / 25, 7 / 25]]


def _encode(path: Path, codec: str) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x96:rate=25",
            "-t",
            "1",
            "-c:v",
            codec,
            "-threads",
            "1",
            str(path),
        ],
        check=True,
    )
    return path


@pytest.mark.skipif(not shutil.which("ffprobe") or not shutil.which("ffmpeg"), reason="ffmpeg")
def test_vp9_clock_is_read_on_the_cpu_not_nvdec(tmp_path, monkeypatch):
    from cv.pipeline import source_timebase

    video = _encode(tmp_path / "vp9.webm", "libvpx-vp9")
    calls = []
    monkeypatch.setattr(
        source_timebase, "_audit_on_nvdec", lambda *args, **kwargs: calls.append(args)
    )
    monkeypatch.delenv(source_timebase.VP9_CPU_CLOCK_SWITCH, raising=False)
    report = audit_source_timebase(video, 25.0)
    assert calls == []
    assert report["video_codec"] == "vp9" and report["nvdec_skipped_for_codec"] is True
    assert report["nominal_timeline_valid"] is True and report["frames"] == 25
    # Switch off: the NVDEC audit is consulted again (it returns None here, so the CPU decides).
    monkeypatch.setenv(source_timebase.VP9_CPU_CLOCK_SWITCH, "off")
    report = audit_source_timebase(video, 25.0)
    assert len(calls) == 1 and "video_codec" not in report


@pytest.mark.skipif(not shutil.which("ffprobe") or not shutil.which("ffmpeg"), reason="ffmpeg")
def test_other_codecs_still_try_nvdec(tmp_path, monkeypatch):
    from cv.pipeline import source_timebase

    video = _encode(tmp_path / "h264.mp4", "libx264")
    calls = []
    monkeypatch.setattr(
        source_timebase, "_audit_on_nvdec", lambda *args, **kwargs: calls.append(args)
    )
    report = audit_source_timebase(video, 25.0)
    assert len(calls) == 1
    assert report["video_codec"] == "h264" and report["nvdec_skipped_for_codec"] is False


def test_vp9_clock_switch_rejects_unknown_values(monkeypatch):
    from cv.pipeline import source_timebase

    monkeypatch.setenv(source_timebase.VP9_CPU_CLOCK_SWITCH, "maybe")
    with pytest.raises(ValueError, match="on or off"):
        source_timebase.cpu_clock_codecs()
