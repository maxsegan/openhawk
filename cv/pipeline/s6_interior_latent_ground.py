"""Interior latent ground: a contact-to-contact flight's one modelled bounce no event supplied.

Lane cp-chain-20261103 (``cv/experiments/cp_chain/REPORT.md``); the interior twin of
``s6_terminal_latent_grounds``.

Why: strict complete points (owner rule: every flight serve -> termination in ONE connected fit)
fail most often on one rejected flight inside an otherwise accepted chain. On the 22-match prod
sample the commonest single reason for such an interior reject is ``bounce_count_timing`` alone:
the event stream supplied no bounce between the two contacts, the fit models exactly one ground
and follows the ball well, and the check rejects the flight for having found the bounce the
detector missed. A shot struck from one contact to the next bounces once on the far side unless
it is volleyed, so one modelled ground across the net is the expected shape, not an extra event.

Rule (frozen; ``VERSION`` changes if any of it changes). For a flight that ends at a racket
contact (not the point's terminal flight):

* the event stream supplied NO bounce for the flight;
* the fit models exactly ONE ground, strictly inside the flight's span;
* that ground lies inside the singles court (``COURT_MARGIN_M``) on the side of the net opposite
  the flight's start (a shot that bounces on the hitter's own side cannot reach the opponent).

Then the ground is an *interior latent ground*: ``bounce_count_timing`` discounts it; it is never
a source event or a ground witness, and the verdict row carries ``RECEIPT_FIELD``.

Track witness (with the product's fit-only bounce rules, ``fit_only_bounce_rules``): an
unwitnessed interior latent ground still counts as witnessed when the ball track follows the fit
on BOTH sides of it: at least ``TRACK_PICTURES`` pictures before and after it inside the flight,
each side with residual rms at most ``TRACK_RMS_PX`` (the terminal rule's frozen values, applied
to both sides because an interior ground has track on both). Rows without the receipt are
unchanged.

Switch ``TENNIS_S6_INTERIOR_LATENT_GROUND``: ``off`` (default, the rollback) or ``on``. It is an
S6 acceptance switch: fits are unchanged (S6 never reads acceptance when it selects a fit), only
the verdict of a fit that matches the rule changes.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

VERSION = "interior_latent_ground_v1"
SWITCH = "TENNIS_S6_INTERIOR_LATENT_GROUND"
MODES = ("off", "on")
RECEIPT_FIELD = "interior_latent_ground"
COUNT_FIELD = "interior_latent_ground_count"
FRAMES_FIELD = "interior_latent_ground_frames"
ORIGIN = "modelled_interior_ground_not_source_event"
COURT_LENGTH_M = 23.77
COURT_WIDTH_M = 10.97
SINGLES_HALF_WIDTH_M = 0.5 * 8.23
NET_Y_M = 0.5 * COURT_LENGTH_M
COURT_MARGIN_M = 0.5
TRACK_PICTURES = 3
TRACK_RMS_PX = 15.0
TRACK_WITNESS = "interior_track"
#: A fitted bounce is a row's latent ground when within this of a recorded latent frame.
LATENT_MATCH_FRAMES = 1.0


def mode(environ=None) -> str:
    value = (os.environ if environ is None else environ).get(SWITCH, "off") or "off"
    if value not in MODES:
        raise ValueError(f"{SWITCH} must be one of {MODES}, not {value!r}")
    return value


def enabled(environ=None) -> bool:
    return mode(environ) == "on"


def _in_court(xy: Sequence[float]) -> bool:
    x, y = float(xy[0]), float(xy[1])
    return (
        abs(x - 0.5 * COURT_WIDTH_M) <= SINGLES_HALF_WIDTH_M + COURT_MARGIN_M
        and -COURT_MARGIN_M <= y <= COURT_LENGTH_M + COURT_MARGIN_M
    )


def latent_frames(
    supplied: Sequence[float],
    modelled: Sequence[dict],
    start_frame: float,
    end_frame: float,
    start_y: float | None,
) -> list[float]:
    """The interior latent ground frame (``[frame]``) of one contact-to-contact flight, or ``[]``.

    ``supplied``: supplied bounce frames; ``modelled``: the fit's ground impacts (``frame`` and
    court ``x`` = [x, y]); ``start_y``: the fitted start's court y (metres).
    """
    if len(supplied) or len(modelled) != 1 or start_y is None:
        return []
    impact = modelled[0]
    frame = float(impact["frame"])
    xy = impact.get("x")
    if not float(start_frame) < frame < float(end_frame) or xy is None or len(xy) < 2:
        return []
    if not _in_court(xy):
        return []
    if (float(start_y) - NET_Y_M) * (float(xy[1]) - NET_Y_M) >= 0.0:
        return []
    return [frame]


def track_evidence(projection: list[dict], start: float, end: float, frame: float) -> dict:
    """Pictures of the flight before and after ``frame`` (per-picture projection rows): count and
    rms of their residuals on each side."""
    before, after = [], []
    for r in projection:
        if r.get("error_px") is None or not start <= float(r["frame"]) <= end:
            continue
        (after if float(r["frame"]) > frame else before).append(float(r["error_px"]))

    def rms(values: list[float]) -> float | None:
        return (sum(e * e for e in values) / len(values)) ** 0.5 if values else None

    return {
        "frame": float(frame),
        "pictures_before": len(before),
        "rms_before_px": rms(before),
        "pictures_after": len(after),
        "rms_after_px": rms(after),
    }


def track_witness(row: dict, projection: list[dict], fitted_frame: float) -> dict | None:
    """The track-witness receipt if ``fitted_frame`` is an interior latent ground of verdict
    ``row`` (it carries ``RECEIPT_FIELD``) that the ball track follows on both sides; else None."""
    receipt = row.get(RECEIPT_FIELD)
    if not isinstance(receipt, dict) or receipt.get("version") != VERSION:
        return None
    if not any(
        abs(float(f) - float(fitted_frame)) <= LATENT_MATCH_FRAMES
        for f in receipt.get("latent_frames") or []
    ):
        return None
    evidence = track_evidence(
        projection, float(row["start_frame"]), float(row["end_frame"]), fitted_frame
    )
    ok = all(
        evidence[f"pictures_{side}"] >= TRACK_PICTURES
        and evidence[f"rms_{side}_px"] is not None
        and evidence[f"rms_{side}_px"] <= TRACK_RMS_PX
        for side in ("before", "after")
    )
    return evidence if ok else None
