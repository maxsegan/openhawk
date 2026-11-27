"""Court band repair: re-assign a clip's court lines when its registered camera is one band off.

A registered court camera can put the model's lines one band off along the court's long axis:
the far baseline on the net tape or on the far service line, every horizontal line shifted or
squeezed accordingly (L2 development, 2026-10-26: 11 of 360 randomly sampled registered clips
in 6 of 60 matches, adjudicated frame by frame). The aggregate line witness passes such a
camera (0.77-0.90) because the near baseline, the sidelines and the bright net tape still land
on white, and the per-frame track inherits the error from the clip's anchor, so a whole clip of
pictures is mapped metres off. Interpolation through the frames where the witness does refuse
the wrong camera is blocked, which is how these clips also show up as camera gaps.

The repair compares cameras instead of thresholding one. On a few registered frames of a clip
it scores production's homography and a fixed family of court-space re-assignments (shift
along the long axis by -7..7 m, compress or stretch about either baseline x0.55..1.5) with the
production witness itself (``court_topology.topology_score``, best of the standard and
relaxed-chroma line masks). One re-assignment is accepted for the clip only when

* production's median witness score is below ``prescreen`` (a correct camera scores ~0.99);
* the best re-assignment gains at least ``margin`` in median, and at least ``margin`` on two
  thirds of the sampled frames (one consistent error, not frame noise);
* the re-assigned camera reaches ``repaired_minimum`` witness support on a majority of them,
  and passes the standard-broadcast-view envelope wherever production's camera passes it. The
  full ``assess_court_image_support`` is not the gate: on the truth panels production's own
  (wrong) camera already fails its view envelope on frames the producer registered, so
  requiring the repair to pass it refused visually right repairs.

It is then applied to the clip's whole per-frame track (image -> court ``A @ H``); reliability
flags are left to the caller to re-qualify. No label or truth is read.

One policy, one switch: ``TENNIS_COURT_BAND_REPAIR=off|on|paint`` (default ``paint`` since
2026-11-02; ``off`` was the default before) also owns the match
anchor contest (formerly ``TENNIS_COURT_MATCH_ANCHOR_CONTEST``, al-ceiling arm C), the same
defect seen from the other side. A point whose own anchor reads the paint one zone off with a
weak topology score can fail target support on every frame-track sample, so the clip has no
``registered`` frame and the clip-level re-assignment above has nothing to score
(``no_samples``). The contest re-reads such an anchor from the match's strong main-camera anchors
(``court_topology_runner.contest_weak_anchor``; thresholds ``ANCHOR_CONTEST_*`` below). Order in
the court runner, all under this switch:

1. per clip, after the first registration pass: the clip-level re-assignment (``decide_track``);
   a repaired clip is re-registered from the re-assigned anchor;
2. per match, after every clip: a direct standard anchor under ``ANCHOR_CONTEST_BELOW`` is
   contested by strong standard anchors of other points that step 1 did not repair, against its
   own anchor reading (as committed for the contest), also where step 1 re-assigned the clip; a
   replacement takes precedence over the re-assignment (on development both agree within
   8 px540 on 447 of 450 such clips; on the 7 disagreements the main-camera reading was right by
   eye). A replaced anchor is calibrated again, so step 1 runs on its new track too.

Both guards are the originals, unchanged. See
``cv/experiments/next_pin_r2/BAND_REPAIR_POLICY.md``.

``TENNIS_COURT_BAND_REPAIR=paint`` (court-anchor-contest-20261031) is ``on`` plus a painted-line
criterion in step 2. The witness margin misses wrong anchors whose own support is already high
(Tiafoe-Darderi pt0002 0.949 vs 0.997 transferred, pt0038 0.963 vs 0.993) and never contests
anchors at 0.92-0.95 (pt0025 0.922, 1.7 m deep on Hawk-Eye). With ``paint``, anchors under
``PAINT_CONTEST_BELOW`` are contested, the agreeing transfer whose five key lines land closest
to the paint is the candidate, and it replaces the anchor when the witness margin passes as
before OR its paint cost (:func:`paint_cost`) is at least ``PAINT_MINIMUM_GAIN_PX`` lower than
the anchor's own while its support is no lower. The guards (two agreeing strong references,
target support 0.92 on the weak anchor's picture) are unchanged, and the camera stage still
refuses whatever no anchor supports.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence

import numpy as np

from cv.pipeline import court
from cv.pipeline.court_topology import (
    _standard_broadcast_view,
    court_line_masks,
    topology_score,
)

SWITCH = "TENNIS_COURT_BAND_REPAIR"
SCHEMA = "court_band_repair_v1"
COURT_LENGTH_M = 23.77
PRESCREEN = 0.95
MARGIN = 0.03
REPAIRED_MINIMUM = 0.90

#: Match anchor contest (step 2 above; al-ceiling 2026-10-26, Dimitrov-Jarry MC 2025 pt0006 at
#: 0.854 and Nadal-Djokovic RG 2022 pt0002 at 0.829, far baseline read on the far service line).
#: A direct standard anchor scoring under ``ANCHOR_CONTEST_BELOW`` is contested by up to
#: ``ANCHOR_CONTEST_MAXIMUM_REFERENCES`` (nearest by point number) standard anchors scoring at
#: least ``ANCHOR_CONTEST_STRONG``. Each is registered onto the weak anchor's own frame (static-
#: scene features, the frame track's transfer) and must pass the unchanged painted-line support
#: there. The weak anchor is replaced only when at least ``ANCHOR_CONTEST_MINIMUM_AGREEING``
#: transfers agree (median landmark move <= ``ANCHOR_CONTEST_MAXIMUM_MEDIAN_PX540``) and the best
#: beats the weak anchor's own support on the same picture by ``ANCHOR_CONTEST_MINIMUM_MARGIN``.
ANCHOR_CONTEST_BELOW = 0.92
ANCHOR_CONTEST_STRONG = 0.95
ANCHOR_CONTEST_MAXIMUM_REFERENCES = 4
ANCHOR_CONTEST_MINIMUM_AGREEING = 2
ANCHOR_CONTEST_MAXIMUM_MEDIAN_PX540 = 8.0
ANCHOR_CONTEST_MINIMUM_MARGIN = 0.05


#: ``paint`` (see the module docstring): contest bar and the paint-cost gain a replacement needs.
PAINT_CONTEST_BELOW = 0.95
PAINT_MINIMUM_GAIN_PX = 6.0
#: Paint search half-width along each line's normal (native px); a line with no paint found in
#: it costs the full reach.
PAINT_REACH_PX = 12.0
VALUES = ("off", "on", "paint")
#: Default since 2026-11-02 (court-paint-default-20261101: blind pairwise 35/36, Hawk-Eye 5 gains /
#: 0 losses, direct cameras 95 -> 116 of 154 on the venue panel). Rollback: ``=off`` or ``=on``.
DEFAULT = "paint"


def _value(environ: dict | None = None) -> str:
    value = (environ if environ is not None else os.environ).get(SWITCH, DEFAULT)
    if value not in VALUES:
        raise ValueError(f"{SWITCH} must be one of {VALUES}, not {value!r}")
    return value


def enabled(environ: dict | None = None) -> bool:
    return _value(environ) != "off"


def paint_criterion(environ: dict | None = None) -> bool:
    """Step 2 also accepts replacements on painted-line agreement (``paint``)."""
    return _value(environ) == "paint"


def contest_below(environ: dict | None = None) -> float:
    return PAINT_CONTEST_BELOW if paint_criterion(environ) else ANCHOR_CONTEST_BELOW


def paint_offsets(image: np.ndarray, homography: np.ndarray) -> dict[str, float | None]:
    """Median shift (native px) from each key model line to the paint found within
    ``PAINT_REACH_PX`` along its normal; None when no paint line is found there.

    ``homography`` maps image -> court metres. Uses the near-baseline refinement's top-hat
    paint sampler (``court_near_baseline_refinement``) unchanged; the far service line is left
    out because the net tape often hides it.
    """
    from cv.pipeline import court_near_baseline_refinement as nb

    inverse = np.linalg.inv(np.asarray(homography, dtype=float))
    projection = np.c_[inverse[:, :2], np.zeros(3), inverse[:, 2]]
    gray, hat = nb._tophat(image)
    toward = nb._toward_net(projection)
    lines = {
        "near_baseline": (0.0, None),
        "near_service": (court.NET_Y - court.SERVICE_FROM_NET, None),
        "far_baseline": (court.COURT_L, None),
        "left_doubles": (None, 0.0),
        "right_doubles": (None, court.COURT_W),
    }
    out: dict[str, float | None] = {}
    for name, (court_y, court_x) in lines.items():
        start, end = nb._model_segment(projection, court_y, court_x)
        if court_y is not None:
            normal = toward
        else:
            d = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
            normal = np.array([-d[1], d[0]]) / max(1e-9, float(np.hypot(*d)))
        if not (np.isfinite(start).all() and np.isfinite(end).all()):
            out[name] = None
            continue
        found, shift = nb._sample_line(
            gray,
            hat,
            np.asarray(start, dtype=float),
            np.asarray(end, dtype=float),
            normal,
            near_offset=-PAINT_REACH_PX,
            far_offset=PAINT_REACH_PX,
            step=1.0,
        )
        out[name] = float(shift) if len(found) else None
    return out


def paint_cost(image: np.ndarray, homography: np.ndarray) -> tuple[float, dict]:
    """Sum over the five key lines of min(|offset|, reach); a line with no paint costs the reach.

    Lower is better; a camera on the paint costs ~5-14 px, a band or alley error 20-37 px
    (Tiafoe-Darderi, court-anchor-contest-20261031).
    """
    offsets = paint_offsets(image, homography)
    cost = sum(
        PAINT_REACH_PX if value is None else min(abs(value), PAINT_REACH_PX)
        for value in offsets.values()
    )
    return float(cost), offsets


def repaired(row: dict) -> bool:
    """Whether a court row's clip was re-assigned by step 1."""
    return (row.get("band_repair") or {}).get("decision") == "repair"


def remaps() -> dict[str, np.ndarray]:
    """Court -> court re-assignments along the long axis, applied after image -> court."""
    out = {}
    for dy in np.arange(-7.0, 7.01, 0.5):
        if abs(dy) > 1e-9:
            out[f"shift{dy:+.1f}"] = np.array([[1, 0, 0], [0, 1, dy], [0, 0, 1.0]])
    for s in np.arange(0.55, 1.51, 0.05):
        if abs(s - 1) > 1e-9:
            out[f"scale_near{s:.2f}"] = np.array([[1, 0, 0], [0, s, 0], [0, 0, 1.0]])
            out[f"scale_far{s:.2f}"] = np.array(
                [[1, 0, 0], [0, s, COURT_LENGTH_M * (1 - s)], [0, 0, 1.0]]
            )
    return out


def witness_score(image: np.ndarray, homography: np.ndarray, masks=None) -> float:
    """Best of the standard / relaxed-chroma painted-line support (production witness)."""
    masks = court_line_masks(image) if masks is None else masks
    observation = court.line_mask_observation_mask(image.shape, top_fraction=0.12)
    best = 0.0
    for _, mask in masks:
        try:
            best = max(best, float(topology_score(homography, mask, observation_mask=observation)))
        except (ValueError, np.linalg.LinAlgError):
            continue
    return best


def decide(
    samples: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    prescreen: float = PRESCREEN,
    margin: float = MARGIN,
) -> dict:
    """Decide one clip from (native BGR picture, image->court homography) samples."""
    if not samples:
        return {"schema": SCHEMA, "decision": "no_samples"}
    masks = [court_line_masks(image) for image, _ in samples]
    base = [witness_score(image, h, m) for (image, h), m in zip(samples, masks)]
    record = {"schema": SCHEMA, "samples": len(samples), "production": [round(b, 4) for b in base]}
    if float(np.median(base)) >= prescreen:
        return record | {"decision": "keep", "reason": "production_above_prescreen"}
    gains: dict[str, list[float]] = {}
    for name, remap in remaps().items():
        gains[name] = [
            witness_score(image, remap @ h, m) - b for (image, h), m, b in zip(samples, masks, base)
        ]
    best = max(gains, key=lambda name: float(np.median(gains[name])))
    best_gains = gains[best]
    record |= {"best_remap": best, "best_gains": [round(g, 4) for g in best_gains]}
    need = math.ceil(2 * len(samples) / 3)
    if float(np.median(best_gains)) < margin or sum(g >= margin for g in best_gains) < need:
        return record | {"decision": "keep", "reason": "no_consistent_reassignment"}
    remap = remaps()[best]
    passed = 0
    for (image, h), m, b, g in zip(samples, masks, base, best_gains):
        height, width = image.shape[:2]
        envelope_ok = _standard_broadcast_view(remap @ h, width, height) or not (
            _standard_broadcast_view(h, width, height)
        )
        passed += bool(envelope_ok and b + g >= REPAIRED_MINIMUM)
    record["repaired_witness_passed"] = passed
    if passed * 2 <= len(samples):
        return record | {"decision": "keep", "reason": "repaired_camera_fails_witness"}
    return record | {"decision": "repair", "remap": remap.tolist()}


def apply(homographies: np.ndarray, remap: np.ndarray) -> np.ndarray:
    """``A @ H`` for a stack of image -> court homographies."""
    return np.einsum("ij,njk->nik", np.asarray(remap, dtype=float), np.asarray(homographies))


def decide_track(
    frames: Sequence,
    per_frame: dict[int, np.ndarray],
    reliable: dict[int, bool],
    source: dict[int, str],
    *,
    read=None,
) -> dict:
    """Runner entry: decide a clip from three ``registered`` frames of its first-pass track.

    ``frames`` are the clip's native picture paths (index-aligned with the track dicts);
    ``read(path)`` loads a BGR picture (``cv2.imread`` by default).
    """
    import cv2

    read = read or (lambda path: cv2.imread(str(path)))
    registered = sorted(i for i, s in source.items() if reliable.get(i) and s == "registered")
    if not registered:
        return {"schema": SCHEMA, "decision": "no_samples"}
    pick = sorted({registered[0], registered[len(registered) // 2], registered[-1]})
    samples = []
    for index in pick:
        image = read(frames[index])
        if image is not None:
            samples.append((image, np.asarray(per_frame[index], dtype=float)))
    return decide(samples) | {"sample_indices": pick}
