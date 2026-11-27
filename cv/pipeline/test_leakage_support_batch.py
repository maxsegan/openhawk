import numpy as np
import pytest

from cv.pipeline import play_camera_leakage as leakage


@pytest.mark.parametrize("seed", range(6))
def test_batched_court_support_is_identical(seed, monkeypatch):
    rng = np.random.default_rng(seed)
    gray = rng.integers(0, 256, size=(360, 640), dtype=np.uint8)
    gray[100:104, :] = 250  # a bright "line" so some shifts pass the contrast test
    count = int(rng.integers(3, 60))
    near_edge = seed % 2 == 0  # points close to the borders exercise the validity threshold
    low, high = (2, 60) if near_edge else (120, 500)
    samples = [
        (
            (float(rng.uniform(low, high)), float(rng.uniform(80, 120))),
            tuple(np.array([rng.normal(), rng.normal()]) / np.sqrt(2)),
        )
        for _ in range(count)
    ]
    monkeypatch.setenv(leakage.SUPPORT_BATCH, "off")
    expected = leakage.court_support(gray, samples)
    monkeypatch.setenv(leakage.SUPPORT_BATCH, "on")
    assert leakage.court_support(gray, samples) == expected


def test_batched_court_support_empty(monkeypatch):
    monkeypatch.setenv(leakage.SUPPORT_BATCH, "on")
    assert leakage.court_support(np.zeros((10, 10), np.uint8), []) == (0.0, 0)
