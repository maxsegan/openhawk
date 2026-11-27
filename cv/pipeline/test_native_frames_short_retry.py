"""A short native-frame read is extracted again on the CPU (capture hole: Rinderknech-Marozsan
reached 1,327.5 of 8,400 s on NVDEC with ffmpeg exiting 0); a retry that is still short fails the
stage (default ``fail``) instead of publishing a truncated match; and the NVDEC feeder records why
a decode ended early instead of ending quietly."""

import json
import os
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest

from cv.pipeline import nvdec_video, source_coverage, switch_fallbacks, view_classifier


def _fake_ffmpeg(frames_by_decode: dict, calls: list):
    def run(command, check=False, **kwargs):
        decode = os.environ.get(nvdec_video.SWITCH, "cpu")
        calls.append(decode)
        pattern = Path(command[-1])
        for i in range(frames_by_decode["nvdec" if decode.startswith("nvdec") else "cpu"]):
            (pattern.parent / f"n_{i + 1:06d}.jpg").write_bytes(b"x")
        return subprocess.CompletedProcess(command, 0)

    return run


@pytest.fixture
def fallbacks(tmp_path, monkeypatch):
    log = tmp_path / "fallbacks.jsonl"
    monkeypatch.setenv(switch_fallbacks.ENV, str(log))
    switch_fallbacks.reset()
    return log


def _extract(tmp_path, monkeypatch, decode, retry, frames):
    calls: list = []
    monkeypatch.setattr(nvdec_video, "run", _fake_ffmpeg(frames, calls))
    monkeypatch.setenv(nvdec_video.SWITCH, decode)
    if retry is None:
        monkeypatch.delenv(view_classifier.SHORT_RETRY_SWITCH, raising=False)
    else:
        monkeypatch.setenv(view_classifier.SHORT_RETRY_SWITCH, retry)
    out = tmp_path / "frames_native"
    written = view_classifier.extract_with_short_retry(
        Path("/source.mp4"), out, fps=2.0, expected_seconds=100.0
    )
    return written, calls, out


def test_short_nvdec_read_is_extracted_again_on_the_cpu(tmp_path, monkeypatch, fallbacks):
    written, calls, out = _extract(tmp_path, monkeypatch, "nvdec", None, {"nvdec": 20, "cpu": 200})
    assert calls == ["nvdec", "cpu"]
    assert len(written) == 200 and len(list(out.glob("n_*.jpg"))) == 200
    assert json.loads((out / view_classifier.EXTRACTION_RECEIPT).read_text())["frames"] == 200
    assert os.environ[nvdec_video.SWITCH] == "nvdec"  # restored for the rest of the process
    rows = [json.loads(line) for line in fallbacks.read_text().splitlines()]
    assert [r["kind"] for r in rows] == ["short_nvdec_read_cpu_retry"]


def test_complete_read_and_rollbacks(tmp_path, monkeypatch, fallbacks):
    written, calls, _ = _extract(
        tmp_path / "a", monkeypatch, "nvdec", None, {"nvdec": 199, "cpu": 0}
    )
    assert calls == ["nvdec"] and len(written) == 199  # within tolerance (30 s)
    written, calls, _ = _extract(tmp_path / "b", monkeypatch, "cpu", "cpu", {"nvdec": 0, "cpu": 20})
    assert calls == ["cpu"] and len(written) == 20  # first version: a CPU read was kept
    written, calls, _ = _extract(
        tmp_path / "c", monkeypatch, "nvdec", "off", {"nvdec": 20, "cpu": 200}
    )
    assert calls == ["nvdec"] and len(written) == 20
    written, calls, _ = _extract(
        tmp_path / "d", monkeypatch, "nvdec", "cpu", {"nvdec": 20, "cpu": 30}
    )
    assert calls == ["nvdec", "cpu"] and len(written) == 30  # first version keeps a short retry
    rows = [json.loads(line) for line in fallbacks.read_text().splitlines()]
    assert [r["kind"] for r in rows] == ["short_nvdec_read_cpu_retry"]


def test_short_cpu_read_is_retried_and_recovers(tmp_path, monkeypatch, fallbacks):
    reads = iter([20, 200])

    def run(command, check=False, **kwargs):
        pattern = Path(command[-1])
        for i in range(next(reads)):
            (pattern.parent / f"n_{i + 1:06d}.jpg").write_bytes(b"x")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(nvdec_video, "run", run)
    monkeypatch.setenv(nvdec_video.SWITCH, "cpu")
    monkeypatch.delenv(view_classifier.SHORT_RETRY_SWITCH, raising=False)
    out = tmp_path / "frames_native"
    written = view_classifier.extract_with_short_retry(
        Path("/source.mp4"), out, fps=2.0, expected_seconds=100.0
    )
    assert len(written) == 200
    rows = [json.loads(line) for line in fallbacks.read_text().splitlines()]
    assert [r["kind"] for r in rows] == ["short_cpu_read_cpu_retry"]


@pytest.mark.parametrize("decode", ["nvdec", "cpu"])
def test_retry_still_short_fails_the_stage_and_leaves_nothing_to_resume(
    tmp_path, monkeypatch, fallbacks, decode
):
    with pytest.raises(view_classifier.NativeFramesShortError, match="after a CPU retry"):
        _extract(tmp_path, monkeypatch, decode, None, {"nvdec": 20, "cpu": 30})
    out = tmp_path / "frames_native"
    assert not list(out.glob("n_*.jpg"))
    assert not (out / view_classifier.EXTRACTION_RECEIPT).exists()
    assert issubclass(view_classifier.NativeFramesShortError, source_coverage.CoverageError)


def test_unknown_mode_is_refused(monkeypatch):
    monkeypatch.setenv(view_classifier.SHORT_RETRY_SWITCH, "retry")
    with pytest.raises(ValueError, match="fail, cpu, off"):
        view_classifier.short_retry_mode()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_decoder_that_ends_before_the_stream_end_is_recorded(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x64:rate=10:duration=4",
            "-pix_fmt",
            "yuv420p",
            str(video),
        ],
        check=True,
    )
    notes = []
    monkeypatch.setattr(nvdec_video, "_note", lambda key, message, kind=None: notes.append(kind))
    monkeypatch.setattr(nvdec_video, "EARLY_END_SECONDS", 1.0)
    import av

    with av.open(str(video)) as container:
        tb = Fraction(container.streams.video[0].time_base)
    info = nvdec_video.SourceInfo(64, 64, tb, 0, Fraction(10), None, {}, "")
    plan = nvdec_video._Plan(str(video), [], 0, 0, None, Fraction(2))
    one_second = int(1 / tb)
    nvdec_video._check_stream_end(plan, info, one_second)  # 3 s short of 4 s
    assert notes == ["decode_ended_early"]
    nvdec_video._check_stream_end(plan, info, int(3.5 / tb))  # within 1 s of the end
    assert notes == ["decode_ended_early"]
    span = nvdec_video._Plan(str(video), [], 0, 0, one_second, Fraction(2))
    nvdec_video._check_stream_end(span, info, one_second - 1)  # a span ends at its own end
    assert notes == ["decode_ended_early"]


def test_guard_catches_a_resume_that_reuses_partial_frames(tmp_path, monkeypatch, fallbacks):
    """The real Rinderknech-Marozsan cause (capture-holes, 2026-10-27): a run stopped inside this
    stage left 2,655 frames; the resume reused them. Even with the old ``reuse`` resume the guard
    clears the partial frames and extracts the whole span again."""
    out = tmp_path / "frames_native"
    out.mkdir()
    for i in range(20):  # 10 of 100 s left by an interrupted run, no receipt
        (out / f"n_{i + 1:06d}.jpg").write_bytes(b"x")
    calls: list = []
    monkeypatch.setattr(nvdec_video, "run", _fake_ffmpeg({"nvdec": 200, "cpu": 200}, calls))
    monkeypatch.setenv(nvdec_video.SWITCH, "nvdec")
    monkeypatch.setenv(view_classifier.RESUME_SWITCH, "reuse")
    monkeypatch.delenv(view_classifier.SHORT_RETRY_SWITCH, raising=False)
    written = view_classifier.extract_with_short_retry(
        Path("/source.mp4"), out, fps=2.0, expected_seconds=100.0
    )
    assert calls == ["cpu"] and len(written) == 200
