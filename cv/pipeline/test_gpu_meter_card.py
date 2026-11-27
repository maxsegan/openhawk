"""TENNIS_GPU_METER_CARD: steps record card time (NVML per-process SM share) beside occupancy."""

from __future__ import annotations

import json

import pytest

from cv.pipeline import product_runner
from cv.pipeline.product_runner import card_seconds_from_samples


def test_card_seconds_average_each_pid_then_sum_ours():
    samples = [(10, 40), (10, 60), (11, 20), (99, 100)]
    # pid 10 averages 50%, pid 11 20%; pid 99 is not ours
    assert card_seconds_from_samples(samples, {10, 11}, 5.0) == pytest.approx(3.5)


def test_card_seconds_cap_at_the_interval_and_zero_without_samples():
    assert card_seconds_from_samples([(1, 90), (2, 90)], {1, 2}, 5.0) == pytest.approx(5.0)
    assert card_seconds_from_samples([], {1}, 5.0) == 0.0


@pytest.mark.parametrize("value", ["on", "off"])
def test_receipt_keys_follow_the_switch(tmp_path, monkeypatch, value):
    monkeypatch.setenv(product_runner.GPU_METER_CARD_ENV, value)
    record = product_runner.metered("probe", tmp_path, lambda: {"ok": True})
    saved = json.loads((tmp_path / "steps" / "probe.json").read_text())
    assert ("gpu_card_seconds" in record) is (value == "on")
    assert ("gpu_card_seconds" in saved) is (value == "on")
    assert record["gpu_seconds"] == saved["gpu_seconds"]
