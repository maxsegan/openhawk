"""Clip tail extension: end an attempt later while the court camera is still on the point.

The end-of-point analogue of ``toss_lead_in``.  An attempt's end is the end head's peak (or
the last audio onset plus a buffer), capped by the camera cut.  On the fresh one-bounce-then-
lost tails (s4-selector/orphan-flags lanes, 2026-10-29) the ball track runs to the clip end in
36 of 41, a median 0.58 s after the last sample, while the modelled second bounce lies about
0.9 s after it; the end usually sits 0.1-0.4 s before the cut, so that much more court picture
exists.  With the switch on, an attempt whose end lies inside a play-view shot ends up to
``tail`` seconds later, never past that shot's end (the cut), the next attempt's start or
``MAXIMUM_ATTEMPT_SECONDS`` after its own start.  Starts are unchanged.

Default off (``TENNIS_PC_CLIP_TAIL`` unset; ``serve_detector predict --clip-tail 0``).
"""

from __future__ import annotations

SWITCH = "TENNIS_PC_CLIP_TAIL"
PLAY_MIN = 0.35  # the serve detector's play-view gate (as toss_lead_in)
MAXIMUM_ATTEMPT_SECONDS = 45.0  # serve_detector's attempt cap


def extend_clip_ends(
    attempts: list[dict],
    shots: list[dict],
    tail: float,
    *,
    maximum_duration: float = MAXIMUM_ATTEMPT_SECONDS,
) -> list[dict]:
    """Attempts (sorted by start) with ends moved later inside their final play-view shot.

    ``shots`` are ``toss_lead_in.read_shots`` rows.  Moved attempts carry
    ``clip_tail_seconds``; others are returned unchanged."""
    if tail <= 0:
        return attempts
    shots = sorted(shots, key=lambda s: s["t_start"])
    ordered = sorted(attempts, key=lambda a: float(a["rally_t_start"]))
    out = []
    for position, attempt in enumerate(ordered):
        begin, end = float(attempt["rally_t_start"]), float(attempt["rally_t_end"])
        row = dict(attempt)
        # the shot holding the last pictures of the clip (an end exactly at a cut belongs to
        # the shot that ends there, so it gains nothing)
        shot = next((s for s in shots if s["t_start"] < end <= s["t_end"] + 1e-6), None)
        if shot is not None and shot["play"] >= PLAY_MIN:
            following = (
                float(ordered[position + 1]["rally_t_start"])
                if position + 1 < len(ordered)
                else float("inf")
            )
            new = min(end + tail, shot["t_end"], following, begin + maximum_duration)
            if new > end + 1e-6:
                row["rally_t_end"] = round(new, 3)
                row["clip_tail_seconds"] = round(new - end, 3)
        out.append(row)
    return out
