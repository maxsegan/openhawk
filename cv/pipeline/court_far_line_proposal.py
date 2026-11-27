"""Faint far-line support for a court camera that has no strong anchor (default off).

Question this answers: is a supported S6 camera whose far lines fail the court-paint
``abstain`` stripe test (``court_paint_refinement.line_scores``: a bright stripe at least 18
grey levels above both sides on each sample) actually on faint paint, or one band off?

On swept clay and soft broadcasts the far baseline and far service line are real but low
contrast (L1 source20, Rome 2026 Davidovich Fokina-Garin: about 9 grey levels at 1080p), so
the per-sample test scores them 0.1-0.3 and every run of a camera that sits on the paint is
held; the attempt then has no supported camera and S6 raises "flight 0 lacks train/check
coverage". The match has no strong court anchor, so neither the match anchor contest nor
the clip band repair (``court_band_repair``) has a good camera to borrow.

The proposal reads each court-width line as one 1-D contrast profile across the projected
line: every sample's ridge response (centre minus the brighter side) is aggregated by the
median along the line, which averages the clay texture away while a painted line, faint or
not, adds up. A line is *present* at an offset when the median response clears an absolute
floor, a noise-normalised prominence and a continuity fraction (most samples bright there).

The search is constrained by the court, not free: the camera hypothesis and a fixed family of
court-space re-assignments along the long axis (``court_band_repair.remaps``: shift -7..7 m,
compress or stretch about either baseline) are scored by the same profile, each deciding line
(near baseline, far service, far baseline; the near service line does not decide, as in the
paint test) only within ``shift_px`` of where that hypothesis projects it. The camera is
*supported* when every visible deciding line is present within ``shift_px`` and no distinct
re-assignment (one that moves a deciding line by more than ``2 * shift_px``) explains the
paint better. A camera with its far baseline on the far service paint (the classic wrong
anchor) fails twice: its own far service line lands on bare court between the paint and the
net, and the re-assignment that puts both far lines on paint wins the comparison; the line
spacing along the vanishing direction is what separates them.

``TENNIS_COURT_FAR_LINE_PROPOSAL=off|on|strict`` (default off). ``on``: a frame the unchanged
paint test puts off the paint is re-read here, and counted on the paint only when the camera
is supported; a frame already on the paint is never touched. ``strict``: the proposal decides
every frame the unshifted (0 px) test puts off, including frames only the verification shift
(``TENNIS_S6_PAINT_VERIFY_SHIFT_PX``) accepts; that shift also accepts cameras one band off
(far service line drawn on the painted far baseline: 3% of seeded wrong-band frames on L1, the
development Rome 2024 C point005/008 cameras). A re-assigned camera is reported
(``best_alternative``) but never applied, and no mode moves a camera. No label or truth is read.
"""

from __future__ import annotations

import os
from typing import Mapping

import cv2
import numpy as np

from cv.pipeline import court
from cv.pipeline.court_band_repair import remaps

SWITCH = "TENNIS_COURT_FAR_LINE_PROPOSAL"
SCHEMA = "court_far_line_proposal_v1"

_SW = (court.COURT_W - 8.23) / 2.0
_NEAR_SERVICE = court.NET_Y - court.SERVICE_FROM_NET
_FAR_SERVICE = court.NET_Y + court.SERVICE_FROM_NET
#: Court-width lines (court y, x extent). The near service line is profiled but never decides.
WIDTH_LINES = {
    "near_baseline": (0.0, (0.0, court.COURT_W)),
    "near_service": (_NEAR_SERVICE, (_SW, court.COURT_W - _SW)),
    "far_service": (_FAR_SERVICE, (_SW, court.COURT_W - _SW)),
    "far_baseline": (court.COURT_L, (0.0, court.COURT_W)),
}
DECIDING = ("near_baseline", "far_service", "far_baseline")
_SAMPLES = 48
_SAMPLE_T = np.linspace(0.04, 0.96, _SAMPLES)
#: Fewest in-picture samples for a line to be scored.
MIN_VISIBLE = 12
#: Median ridge response (grey levels) a present line must reach at its offset.
MIN_RESPONSE = 3.0
#: Prominence of that response over the line's own profile noise (robust sigma).
MIN_PROMINENCE = 4.0
#: Share of samples individually brighter than both sides at the offset.
MIN_CONTINUITY = 0.5
#: Per-sample ridge level counted for continuity (grey levels).
CONTINUITY_LEVEL = 1.5
#: A distinct re-assignment must not reach this share of the camera's worst-line prominence.
ALTERNATIVE_RATIO = 0.8
#: Noise floor (grey levels) so a perfectly smooth band cannot give an infinite prominence.
NOISE_FLOOR = 0.5
#: Plateau of a stripe's ridge response: offsets within this share of the peak's height.
PLATEAU = 0.2
#: Default search tolerance (1080p px) when the paint test runs unshifted.
SHIFT_PX = 4
#: Profile reach (1080p px) used to measure a line's noise and where else its paint is.
REACH_PX = 40


MODES = ("off", "on", "strict")


def mode(environ: Mapping[str, str] | None = None) -> str:
    """``off`` (default), ``on`` (release only) or ``strict`` (also decides shift-test accepts)."""
    value = (environ if environ is not None else os.environ).get(SWITCH, "off")
    if value not in MODES:
        raise ValueError(f"{SWITCH} must be one of {MODES}, not {value!r}")
    return value


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    return mode(environ) != "off"


def _project(court_to_image: np.ndarray, points: np.ndarray) -> np.ndarray:
    h = np.c_[points, np.ones(len(points))] @ np.asarray(court_to_image, float).T
    with np.errstate(divide="ignore", invalid="ignore"):
        return h[:, :2] / h[:, 2:3]


def _geometry(court_to_image: np.ndarray, name: str):
    """Projected samples, unit image normal (pointing to larger court y) and side distance."""
    y, (x0, x1) = WIDTH_LINES[name]
    xs = x0 + _SAMPLE_T * (x1 - x0)
    pixels = _project(court_to_image, np.c_[xs, np.full_like(xs, y)])
    if not np.isfinite(pixels).all():
        return None
    direction = pixels[-1] - pixels[0]
    length = float(np.linalg.norm(direction))
    if length < 20:
        return None
    normal = np.array([-direction[1], direction[0]]) / length
    beyond = _project(court_to_image, np.c_[xs[[_SAMPLES // 2]], [y + 0.5]])[0]
    if not np.isfinite(beyond).all():
        return None
    if float(np.dot(beyond - pixels[_SAMPLES // 2], normal)) < 0:
        normal = -normal
    # Painted width 5-10 cm: sides sit clear of the stripe and of its blur.
    across = _project(court_to_image, np.c_[xs[[_SAMPLES // 2]], [y + 0.1]])[0]
    width = abs(float(np.dot(across - pixels[_SAMPLES // 2], normal)))
    side = int(np.clip(np.ceil(width) + 3, 4, 10))
    return pixels, normal, side


def _responses(gray: np.ndarray, pixels, normal, side: int, offsets: np.ndarray):
    """Per-sample ridge response (centre minus brighter side) at each offset; NaN off picture."""
    height, width = gray.shape
    probe = np.concatenate([offsets - side, offsets, offsets + side])
    points = pixels[:, None, :] + probe[None, :, None] * normal[None, None, :]
    map_x = points[..., 0].astype(np.float32)
    map_y = points[..., 1].astype(np.float32)
    values = cv2.remap(
        gray.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR, borderValue=float("nan")
    )
    inside = (map_x >= 1) & (map_x < width - 2) & (map_y >= 1) & (map_y < height - 2)
    values = np.where(inside, values, np.nan)
    count = len(offsets)
    low, centre, high = values[:, :count], values[:, count : 2 * count], values[:, 2 * count :]
    return centre - np.maximum(low, high)


def line_profile(
    gray: np.ndarray, court_to_image: np.ndarray, name: str, reach: int
) -> dict | None:
    """Median ridge response across one projected line for offsets -reach..reach (1 px)."""
    geometry = _geometry(court_to_image, name)
    if geometry is None:
        return None
    pixels, normal, side = geometry
    offsets = np.arange(-reach, reach + 1, dtype=float)
    response = _responses(gray, pixels, normal, side, offsets)
    rows = np.isfinite(response).all(axis=1)
    if int(rows.sum()) < MIN_VISIBLE:
        return None
    response = response[rows]
    median = np.median(response, axis=0)
    continuity = (response >= CONTINUITY_LEVEL).mean(axis=0)
    centre = float(np.median(median))
    noise = max(NOISE_FLOOR, 1.4826 * float(np.median(np.abs(median - centre))))
    return {
        "offsets": offsets,
        "median": median,
        "continuity": continuity,
        "noise": noise,
        "level": centre,
        "side": side,
        "visible": int(rows.sum()),
    }


def _present(profile: dict, window: np.ndarray) -> dict:
    """Best offset in ``window`` (bool mask over the profile offsets) and whether it is paint.

    The ridge response is a plateau as wide as the stripe, so the line sits at the plateau's
    centre (offsets around the peak within ``PLATEAU`` of it). A peak found on the flank of
    paint centred outside the window is not this line."""
    values = profile["median"]
    median = np.where(window, values, -np.inf)
    index = int(np.argmax(median))
    response = float(values[index])
    prominence = (response - profile["level"]) / profile["noise"]
    continuity = float(profile["continuity"][index])
    floor = response - max(1.0, PLATEAU * (response - profile["level"]))
    low = high = index
    while low > 0 and values[low - 1] >= floor:
        low -= 1
    while high < len(values) - 1 and values[high + 1] >= floor:
        high += 1
    centre = float(np.mean(profile["offsets"][low : high + 1]))
    limit = float(np.max(np.abs(profile["offsets"][window])))
    return {
        "offset_px": round(centre, 1),
        "response": round(response, 2),
        "prominence": round(prominence, 2),
        "continuity": round(continuity, 3),
        "present": bool(
            response >= MIN_RESPONSE
            and prominence >= MIN_PROMINENCE
            and continuity >= MIN_CONTINUITY
            and abs(centre) <= limit
        ),
    }


def _hypothesis(gray, court_to_image, shift_px: int, scale: float) -> dict[str, dict | None]:
    """Each deciding line's best support within ``shift_px`` of where the hypothesis puts it."""
    out: dict[str, dict | None] = {}
    reach = int(round(REACH_PX * scale))
    for name in DECIDING:
        profile = line_profile(gray, court_to_image, name, reach)
        if profile is None:
            out[name] = None
            continue
        window = np.abs(profile["offsets"]) <= shift_px
        out[name] = _present(profile, window) | {
            "noise": round(profile["noise"], 2),
            "visible": profile["visible"],
        }
    return out


def _worst(lines: Mapping[str, dict | None], required: tuple[str, ...] = ()) -> float | None:
    """Worst deciding-line prominence; an absent line, or a ``required`` line the hypothesis
    puts out of the picture, counts as 0."""
    seen = [line["prominence"] if line["present"] else 0.0 for line in lines.values() if line]
    seen += [0.0 for name in required if lines.get(name) is None]
    return min(seen) if seen else None


def _moves(court_to_image, other, shape, limit: float) -> bool:
    """Whether a re-assignment moves any visible deciding line by more than ``limit`` px."""
    height, width = shape
    for name in DECIDING:
        y, (x0, x1) = WIDTH_LINES[name]
        middle = np.array([[0.5 * (x0 + x1), y]])
        a, b = _project(court_to_image, middle)[0], _project(other, middle)[0]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            return True
        if not (0 <= a[0] < width and 0 <= a[1] < height):
            continue
        if float(np.linalg.norm(a - b)) > limit:
            return True
    return False


def assess(gray: np.ndarray, court_to_image: np.ndarray, shift_px: int = SHIFT_PX) -> dict:
    """Decide one frame: ``supported`` / ``unsupported`` / ``alternative`` / ``unscorable``.

    ``court_to_image`` is the ground-plane homography (court metres -> native pixels);
    ``shift_px`` is at 1080p and scales with the picture height.
    """
    scale = gray.shape[0] / 1080.0
    shift = max(1, int(round(shift_px * scale)))
    camera = _hypothesis(gray, court_to_image, shift, scale)
    worst = _worst(camera)
    record = {"schema": SCHEMA, "shift_px": shift, "lines": camera, "worst": worst}
    if worst is None:
        return record | {"decision": "unscorable"}
    best_name, best_worst = None, None
    visible = tuple(name for name, line in camera.items() if line is not None)
    image_to_court = np.linalg.inv(np.asarray(court_to_image, float))
    for name, remap in remaps().items():
        other = np.linalg.inv(remap @ image_to_court)
        if not _moves(court_to_image, other, gray.shape, 2.0 * shift):
            continue
        value = _worst(_hypothesis(gray, other, shift, scale), visible)
        if value is not None and (best_worst is None or value > best_worst):
            best_name, best_worst = name, value
    record |= {"best_alternative": best_name, "best_alternative_worst": best_worst}
    if not all(line["present"] for line in camera.values() if line):
        return record | {
            "decision": "alternative"
            if best_worst is not None and best_worst >= MIN_PROMINENCE
            else "unsupported"
        }
    if best_worst is not None and best_worst >= ALTERNATIVE_RATIO * worst:
        return record | {"decision": "alternative"}
    return record | {"decision": "supported"}
