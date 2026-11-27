"""Time-normalised event-crop sequences at high frame rates (default off).

The S5 event model sees ``SEQUENCE_LENGTH`` (16) consecutive unique exposures around a
candidate frame, so its window is frame-defined: -8..+7 exposures span 640 ms at 25 fps,
320 ms at 50 fps and 267 ms at 59.94 fps. With ``TENNIS_EVENT_SEQUENCE_STRIDE=on``, a source
at or above ``MIN_FPS`` takes every ``STRIDE``-th unique exposure instead (-16..+14), so the
window spans about the same milliseconds as at 25-30 fps. Sources below ``MIN_FPS`` are
unchanged.

With ``TENNIS_EVENT_SEQUENCE_STRIDE=clock50``, a source above ``CLOCK_MIN_FPS`` (59.94 fps)
takes its 16 exposures from a 50 fps clock instead: offset ``k`` (-8..+7) reads the unique
exposure ``round(k * fps / 50)`` away, so the window spans the 320 ms it spans at 50 fps. 50 fps
and slower sources are unchanged. far60-explore-20261103 (cv/experiments/far60_explore/REPORT.md):
on Hawk-Eye far rally contacts of 2025 clay matches, production's checkpoint fed
the 50 fps clock recovers contacts at matched stray-peak count; stride 2 does not.

The model's time head predicts offsets in input-sequence positions. A strided row's
``time_offset`` is scaled back to native frames (``scale_time_offsets``), and its per-bin
timing distribution is not persisted (its grid would no longer be the model's frame grid;
consumers report it unavailable rather than read a mislabelled grid).

s5-cadence-20261030 (cv/experiments/s5_cadence/REPORT.md).
"""

from __future__ import annotations

import os

import numpy as np

SWITCH = "TENNIS_EVENT_SEQUENCE_STRIDE"
STRIDE = 2
#: 50 and 59.94 fps sources stride; 25-30 fps sources never do.
MIN_FPS = 45.0


#: clock50: sources above this rate read their exposures on a 50 fps clock.
CLOCK_FPS = 50.0
CLOCK_MIN_FPS = 52.0
VALUES = ("off", "on", "clock50")


def mode() -> str:
    value = os.environ.get(SWITCH, "off")
    if value not in VALUES:
        raise ValueError(f"{SWITCH} must be one of {VALUES}, got {value!r}")
    return value


def enabled() -> bool:
    return mode() != "off"


def configuration() -> dict | None:
    """The crop-identity record when on; ``None`` keeps the default identity."""
    value = mode()
    if value == "on":
        return {"stride": STRIDE, "min_fps": MIN_FPS}
    if value == "clock50":
        return {"clock_fps": CLOCK_FPS, "min_fps": CLOCK_MIN_FPS}
    return None


def stride_for(fps: float) -> float:
    """Unique exposures per sequence position (1 = consecutive; may be fractional)."""
    value = mode()
    if value == "on" and float(fps) >= MIN_FPS:
        return STRIDE
    if value == "clock50" and float(fps) > CLOCK_MIN_FPS:
        return float(fps) / CLOCK_FPS
    return 1


def scale_time_offsets(
    time_offset: np.ndarray, broadcasts: np.ndarray, fps: dict[str, float]
) -> tuple[np.ndarray, bool]:
    """Native-frame time offsets for every row, and whether any row was strided."""
    scale = np.asarray([stride_for(fps[str(b)]) for b in broadcasts], dtype=np.float32)
    return np.asarray(time_offset, dtype=np.float32) * scale, bool((scale != 1).any())
