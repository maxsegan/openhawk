import json
from pathlib import Path

import pytest

from cv.pipeline import view_classifier


def _fake_decoder(count: int, calls: list, fail_after: int | None = None):
    def run(command, check=True):
        out = Path(command[-1]).parent
        calls.append(command)
        for k in range(1, count + 1):
            if fail_after is not None and k > fail_after:
                raise RuntimeError("ffmpeg killed")
            (out / f"n_{k:06d}.jpg").write_bytes(b"jpg")

    return run


def _partial(directory: Path, count: int) -> None:
    directory.mkdir(parents=True)
    for k in range(1, count + 1):
        (directory / f"n_{k:06d}.jpg").write_bytes(b"old")


def _extract(directory: Path) -> list[Path]:
    return view_classifier.extract_native_frames(Path("v.mp4"), directory, fps=2.0)


@pytest.fixture(autouse=True)
def _fallback_log(tmp_path, monkeypatch):
    monkeypatch.setenv("TENNIS_FALLBACK_LOG", str(tmp_path / "fallbacks.jsonl"))


def test_default_reextracts_frames_without_a_completion_receipt(tmp_path, monkeypatch):
    monkeypatch.delenv(view_classifier.RESUME_SWITCH, raising=False)
    calls: list = []
    monkeypatch.setattr(view_classifier.nvdec_video, "run", _fake_decoder(200, calls))
    _partial(tmp_path / "f", 50)
    paths = _extract(tmp_path / "f")
    assert len(paths) == 200 and len(calls) == 1
    assert all(p.read_bytes() == b"jpg" for p in paths)
    receipt = json.loads((tmp_path / "f" / view_classifier.EXTRACTION_RECEIPT).read_text())
    assert receipt["frames"] == 200 and receipt["fps"] == 2.0
    assert "interrupted_extraction" in (tmp_path / "fallbacks.jsonl").read_text()


def test_completed_extraction_is_reused(tmp_path, monkeypatch):
    calls: list = []
    monkeypatch.setattr(view_classifier.nvdec_video, "run", _fake_decoder(200, calls))
    first = _extract(tmp_path / "f")
    second = _extract(tmp_path / "f")
    assert first == second and len(calls) == 1


def test_interrupted_extraction_leaves_no_receipt_and_is_not_reused(tmp_path, monkeypatch):
    calls: list = []
    monkeypatch.setattr(
        view_classifier.nvdec_video, "run", _fake_decoder(200, calls, fail_after=60)
    )
    with pytest.raises(RuntimeError):
        _extract(tmp_path / "f")
    assert not (tmp_path / "f" / view_classifier.EXTRACTION_RECEIPT).exists()
    monkeypatch.setattr(view_classifier.nvdec_video, "run", _fake_decoder(200, calls))
    assert len(_extract(tmp_path / "f")) == 200 and len(calls) == 2


def test_receipt_for_another_request_or_count_is_not_reused(tmp_path, monkeypatch):
    calls: list = []
    monkeypatch.setattr(view_classifier.nvdec_video, "run", _fake_decoder(200, calls))
    _extract(tmp_path / "f")
    (tmp_path / "f" / "n_000200.jpg").unlink()  # a frame lost after the receipt
    assert len(_extract(tmp_path / "f")) == 200 and len(calls) == 2


def test_reuse_rollback_keeps_partial_frames(tmp_path, monkeypatch):
    monkeypatch.setenv(view_classifier.RESUME_SWITCH, "reuse")
    calls: list = []
    monkeypatch.setattr(view_classifier.nvdec_video, "run", _fake_decoder(200, calls))
    _partial(tmp_path / "f", 50)
    assert len(_extract(tmp_path / "f")) == 50 and not calls
