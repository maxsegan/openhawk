import json
import subprocess

import pytest

from cv.pipeline import source_resolution


def _video(path, width, height, frames=6):
    subprocess.run(
        [
            source_resolution._ffmpeg(),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size={width}x{height}:rate=25",
            "-frames:v",
            str(frames),
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


def _screened(video):
    manifest = {
        "source_resolution_tier": "screened_720",
        "court_screen": {"schema": "court_screen_v1", "verdict": "pass"},
    }
    video.with_name(video.name + ".manifest.json").write_text(json.dumps(manifest))


def test_native_1080_is_unchanged(tmp_path):
    video = _video(tmp_path / "a.mp4", 1920, 1080)
    path, record = source_resolution.resolve_ingest(video, tmp_path / "out", "upscale_screened")
    assert path == video and record["tier"] == "native_1080"


@pytest.mark.parametrize(
    ("mode", "screened", "refused"),
    [
        ("refuse", True, "ingest_mode_refuse"),
        ("upscale_screened", False, "no_screened_720_archive_record"),
    ],
)
def test_sub1080_refused_without_switch_or_screen(tmp_path, mode, screened, refused):
    video = _video(tmp_path / "a.mp4", 1280, 720)
    if screened:
        _screened(video)
    path, record = source_resolution.resolve_ingest(video, tmp_path / "out", mode)
    assert path == video and record["tier"] is None and record["refused"] == refused


def test_below_tier_floor_is_refused(tmp_path):
    video = _video(tmp_path / "a.mp4", 1024, 576)
    _, record = source_resolution.resolve_ingest(video, tmp_path / "out", "upscale")
    assert record["refused"] == "below_tier_minimum"


def test_screened_720_is_upscaled_frame_for_frame_and_cached(tmp_path):
    video = _video(tmp_path / "a.mp4", 1280, 720)
    _screened(video)
    path, record = source_resolution.resolve_ingest(video, tmp_path / "out", "upscale_screened")
    assert record["tier"] == "screened_720" and record["court_screen"]["verdict"] == "pass"
    facts = source_resolution.probe(path, count_packets=True)
    assert (facts["width"], facts["height"], facts["packets"]) == (1920, 1080, 6)
    mtime = path.stat().st_mtime_ns
    again, _ = source_resolution.resolve_ingest(video, tmp_path / "out", "upscale_screened")
    assert again == path and path.stat().st_mtime_ns == mtime


def test_unscreened_upscale_records_its_tier(tmp_path):
    video = _video(tmp_path / "a.mp4", 1280, 720)
    _, record = source_resolution.resolve_ingest(video, tmp_path / "out", "upscale")
    assert record["tier"] == "unscreened_720"


def test_upscale_cache_is_bound_to_content_and_adapter(tmp_path, monkeypatch):
    video = _video(tmp_path / "a.mp4", 1280, 720)
    out = tmp_path / "out"
    first, _ = source_resolution.upscale(video, out)
    mtime = first.stat().st_mtime_ns
    # Same size, different content: a re-encoded source must not reuse the cache.
    raw = bytearray(video.read_bytes())
    raw[-1] ^= 0xFF
    video.write_bytes(bytes(raw))
    assert video.stat().st_size == len(raw)
    second, receipt = source_resolution.upscale(video, out)
    assert second.stat().st_mtime_ns != mtime
    assert receipt["source"]["sha256"] == source_resolution.sha256_file(video)
    # Another adapter version must not reuse the cache either.
    mtime = second.stat().st_mtime_ns
    monkeypatch.setattr(source_resolution, "ADAPTER", {"name": "other_adapter"})
    third, receipt = source_resolution.upscale(video, out)
    assert third.stat().st_mtime_ns != mtime and receipt["adapter"] == {"name": "other_adapter"}


@pytest.mark.parametrize(
    ("width", "height", "refusal"),
    [
        (1920, 1080, None),
        (3840, 2160, None),
        (1280, 720, None),
        (1890, 1080, "narrow_1080"),
        (1080, 1080, "narrow_1080"),
        (960, 720, "non_16x9"),
    ],
)
def test_one_geometry_predicate_for_ingest_and_upstream(width, height, refusal):
    """pin-fix 2026-11-12: the ingest tier and the upstream's source check agree. A source the
    tier passes as native is one the upstream accepts (Fritz-Tiafoe 1890x1080 was native by
    height and then refused by width)."""
    from cv.pipeline.resolution import (
        FrameSize,
        meets_native_tracking_minimum,
        source_geometry_refusal,
    )

    size = FrameSize(width, height)
    assert source_geometry_refusal(size) == refusal
    native_by_ingest = refusal is None and height >= source_resolution.CANONICAL_HEIGHT
    assert native_by_ingest == meets_native_tracking_minimum(size)


@pytest.mark.parametrize(("width", "height"), [(1890, 1080), (1080, 1080)])
def test_narrow_1080_is_refused_not_native_and_never_stretched(
    tmp_path, monkeypatch, width, height
):
    video = _video(tmp_path / "a.mp4", width, height)
    monkeypatch.setattr(source_resolution, "upscale", lambda *a, **k: pytest.fail("stretched"))
    path, record = source_resolution.resolve_ingest(video, tmp_path / "out", "upscale")
    assert path == video and record["tier"] is None and record["refused"] == "narrow_1080"


def test_non_16x9_sub1080_is_not_upscaled(tmp_path, monkeypatch):
    video = _video(tmp_path / "a.mp4", 960, 720)
    monkeypatch.setattr(source_resolution, "upscale", lambda *a, **k: pytest.fail("stretched"))
    _, record = source_resolution.resolve_ingest(video, tmp_path / "out", "upscale")
    assert record["refused"] == "non_16x9"
