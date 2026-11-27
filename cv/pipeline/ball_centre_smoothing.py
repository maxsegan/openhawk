"""Kink-aware smoothing of measured ball centres, for event-crop placement only.

Event crops are cut around the S4 track on every frame; frame-to-frame jitter in that
centre shakes the crop sequence (event-s6-integration: +2 px of jitter costs the v3
detector 4-5 recall points).  This smooths the *crop centre*, never an observation: the
detector still sees the native pixels, ``track_observed`` is unchanged, and nothing
downstream reads these centres as ball positions.

Per measured row, a quadratic in frame index is least-squares fitted to the measured
rows within +-``half_window`` frames (Savitzky-Golay style; needs ``min_rows`` rows).
The fitted centre replaces the raw one only when the window is one smooth arc: a
two-piece fit split at any interior row (a bounce or contact kink) must not explain the
window much better than one quadratic (SSR ratio below ``kink_ratio``), and the move
is capped at ``max_shift_px``.  Otherwise the raw centre is kept.

Default off (``TENNIS_EVENT_CROP_SMOOTH``); ball-r2 REPORT.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass

import numpy as np

SWITCH = "TENNIS_EVENT_CROP_SMOOTH"


@dataclass(frozen=True)
class SmoothConfig:
    half_window: int = 3
    min_rows: int = 6
    kink_ratio: float = 4.0
    max_shift_px: float = 8.0


#: The crop-placement setting frozen on development (strict kink test, 4 px cap: the
#: least displacement at labelled event frames, ball-r2 REPORT).
CROP_CONFIG = SmoothConfig(kink_ratio=2.0, max_shift_px=4.0)


def enabled() -> bool:
    return os.environ.get(SWITCH, "off") == "on"


def configuration() -> dict | None:
    return asdict(CROP_CONFIG) if enabled() else None


def _ssr(t: np.ndarray, v: np.ndarray, degree: int) -> float:
    if len(t) <= degree:
        return 0.0
    coef = np.polyfit(t, v, degree)
    r = v - np.polyval(coef, t)
    return float((r * r).sum())


def _kinked(t: np.ndarray, xy: np.ndarray, ratio: float) -> bool:
    whole = _ssr(t, xy[:, 0], 2) + _ssr(t, xy[:, 1], 2)
    best = whole
    for k in range(2, len(t) - 1):
        split = sum(
            _ssr(t[s], xy[s, a], 1) for s in (slice(0, k + 1), slice(k, None)) for a in (0, 1)
        )
        best = min(best, split)
    return whole > ratio * max(best, 1e-6) and whole > 4.0 * len(t)


def smooth_clip(
    observations: dict[int, tuple[float, float]], config: SmoothConfig = SmoothConfig()
) -> tuple[dict[int, tuple[float, float]], dict]:
    frames = sorted(observations)
    out = dict(observations)
    counts = {"smoothed": 0, "kinked": 0, "sparse": 0, "capped": 0}
    for f in frames:
        window = [g for g in frames if abs(g - f) <= config.half_window]
        if len(window) < config.min_rows:
            counts["sparse"] += 1
            continue
        t = np.asarray(window, dtype=float) - f
        xy = np.asarray([observations[g] for g in window], dtype=float)
        if _kinked(t, xy, config.kink_ratio):
            counts["kinked"] += 1
            continue
        fitted = np.array([np.polyval(np.polyfit(t, xy[:, a], 2), 0.0) for a in (0, 1)])
        raw = np.asarray(observations[f], dtype=float)
        if np.hypot(*(fitted - raw)) > config.max_shift_px:
            counts["capped"] += 1
            continue
        out[f] = (float(fitted[0]), float(fitted[1]))
        counts["smoothed"] += 1
    return out, counts


def smooth_track(
    track: dict[str, dict[int, tuple[float, float]]], config: SmoothConfig = SmoothConfig()
) -> dict[str, dict[int, tuple[float, float]]]:
    return {clip: smooth_clip(obs, config)[0] for clip, obs in track.items()}
