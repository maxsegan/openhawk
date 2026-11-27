import numpy as np
import pytest

from cv.pipeline import event_crops, event_sequence_stride as ess


def test_off_by_default_keeps_consecutive_sequence(monkeypatch):
    monkeypatch.delenv(ess.SWITCH, raising=False)
    assert ess.configuration() is None
    assert ess.stride_for(59.94) == 1
    exposures = list(range(1, 101))
    assert event_crops.sequence_frames(exposures, 50, ess.stride_for(59.94)) == list(range(42, 58))


def test_on_strides_only_high_frame_rates(monkeypatch):
    monkeypatch.setenv(ess.SWITCH, "on")
    assert ess.stride_for(25.0) == 1 and ess.stride_for(29.97) == 1
    assert ess.stride_for(50.0) == 2 and ess.stride_for(59.94) == 2
    members = event_crops.sequence_frames(list(range(1, 101)), 50, 2)
    assert members == list(range(34, 65, 2))
    assert members[event_crops.SEQUENCE_RADIUS] == 50


def test_strided_sequence_clamps_at_clip_edges():
    members = event_crops.sequence_frames(list(range(1, 11)), 2, 2)
    assert len(members) == event_crops.SEQUENCE_LENGTH
    assert members[event_crops.SEQUENCE_RADIUS] == 2
    assert members[0] == 1 and members[-1] == 10


def test_time_offsets_scale_to_native_frames(monkeypatch):
    monkeypatch.setenv(ess.SWITCH, "on")
    scaled, strided = ess.scale_time_offsets(
        np.array([0.5, -1.0], dtype=np.float32), np.array(["a", "b"]), {"a": 25.0, "b": 50.0}
    )
    assert scaled.tolist() == [0.5, -2.0] and strided


def test_bad_switch_value_raises(monkeypatch):
    monkeypatch.setenv(ess.SWITCH, "2")
    with pytest.raises(ValueError):
        ess.enabled()


def test_clock50_retimes_only_above_50_fps(monkeypatch):
    monkeypatch.setenv(ess.SWITCH, "clock50")
    assert ess.stride_for(25.0) == 1 and ess.stride_for(50.0) == 1
    step = ess.stride_for(59.94)
    assert abs(step - 59.94 / 50.0) < 1e-9
    assert ess.configuration() == {"clock_fps": 50.0, "min_fps": 52.0}
    members = event_crops.sequence_frames(list(range(1, 101)), 50, step)
    offsets = [m - 50 for m in members]
    assert offsets == [round(k * 59.94 / 50.0) for k in range(-8, 8)]
    assert members[event_crops.SEQUENCE_RADIUS] == 50
    assert len(set(members)) == event_crops.SEQUENCE_LENGTH


def test_clock50_time_offsets_scale_by_clock(monkeypatch):
    monkeypatch.setenv(ess.SWITCH, "clock50")
    scaled, strided = ess.scale_time_offsets(
        np.array([1.0, 1.0], dtype=np.float32), np.array(["a", "b"]), {"a": 50.0, "b": 59.94}
    )
    assert scaled[0] == 1.0 and abs(scaled[1] - 1.1988) < 1e-4 and strided
