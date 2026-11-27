import numpy as np

from cv.pipeline.ball_centre_smoothing import SmoothConfig, smooth_clip


def arc(frames, rng=None, sigma=0.0):
    out = {}
    for f in frames:
        x, y = 100 + 12 * f, 400 - 20 * f + 0.8 * f * f
        if rng is not None:
            x, y = x + rng.normal(0, sigma), y + rng.normal(0, sigma)
        out[f] = (x, y)
    return out


def test_smooth_arc_loses_jitter_and_keeps_frames():
    rng = np.random.default_rng(0)
    noisy, clean = arc(range(40), rng, 2.0), arc(range(40))
    smoothed, counts = smooth_clip(noisy, SmoothConfig(kink_ratio=2.0, max_shift_px=4.0))
    assert set(smoothed) == set(noisy)
    err = lambda track: np.mean([np.hypot(*np.subtract(track[f], clean[f])) for f in clean])  # noqa: E731
    assert err(smoothed) < 0.75 * err(noisy) and counts["smoothed"] > 20


def test_a_bounce_kink_is_not_smoothed_over():
    track = {f: (100.0 + 10 * f, 300.0 + 15 * abs(f - 10)) for f in range(21)}
    smoothed, _ = smooth_clip(track, SmoothConfig(kink_ratio=2.0, max_shift_px=4.0))
    assert np.hypot(*np.subtract(smoothed[10], track[10])) < 1e-9
