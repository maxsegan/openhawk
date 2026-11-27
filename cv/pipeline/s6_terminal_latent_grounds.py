"""Terminal latent grounds: a final flight's modelled terminal bounce that no event supplied.

Lane s6-terminal-recovery-20261025 (``cv/experiments/s6_terminal_recovery/REPORT.md``).

Why: the owner's fitter design (2026-09-23) ends a final flight at its terminal: the second
bounce, the first bounce if out, the net, leaving the picture or the wall. It never needs a
next contact. S6 already fits such flights (``terminal_track_endpoint``), but
``bounce_count_timing`` still requires the modelled ground count to equal the supplied count.
When the event stream misses the terminal bounce (terminal bounces are the detector's weakest
class, 46% recall in events-r4), the fit that follows the ball through that bounce is rejected
for having found it. That is 6,422 of the frozen 1,000 matches' 64,012 unvalidated last slots
(rejected on this check alone), 92% of them with exactly this shape.

Rule (frozen; ``VERSION`` changes if any of it changes). For the point's final flight whose
ending is a ball-track terminal (``KINDS``; never a net stop, a dead ball or an original
contact boundary):

* the extra modelled impacts are those after the flight's last supplied bounce
  (``modelled[len(supplied):]``, each later than every supplied bounce);
* they are *latent terminal grounds* when, with the supplied ones, they make at most
  ``MAX_TERMINAL_GROUNDS`` grounds after the origin contact (the second bounce ends a point;
  anything beyond it is a dead-ball continuation the stage must not validate);
* supplied bounces keep every check (count, timing, rays); latent grounds are never source
  events, never ground witnesses, and carry ``latent_ground_origin = ORIGIN``.

Downstream, the product's fit-only bounce rules (``fit_only_bounce_rules``, on in production)
still apply to a latent ground as to any modelled-only bounce: an unwitnessed inside fit-only
bounce demotes the flight, unless the track witness below holds.

Track witness (with the product's fit-only bounce rules): a latent terminal ground the detector
does not witness still counts as witnessed (``witness: TRACK_WITNESS``) when the ball track
follows the fit past it: at least ``TRACK_PICTURES`` pictures after it inside the flight with
residual rms at most ``TRACK_RMS_PX`` (frozen on development, sealed 2026-10-25,
``cv/experiments/s6_terminal_recovery/PREREG.md``). It applies only to verdict rows that carry
this module's receipt, so with the policy key off nothing changes.

Window-end guard (default off; ``origin_guards`` switch ``TENNIS_S6_LATENT_WINDOW_END_GUARD``,
flag terminal_latent_grounds_dead_ball_components, next-pin-r3 2026-11-01): a validated flight
whose verdict row carries this module's receipt (non-empty ``latent_frames``) and ends within
``WINDOW_END_FRAMES`` of the attempt's native window end (``source_plan.original_native_window``)
fails ``latent_terminal_at_window_end``. On the next4 rotation 6 of the 8 such published flights
were judged dead balls by blind Astra (the fit follows the ball past the point into the window's
end); the 75 earlier-ending ones were 6/8 correct in a seeded sample.

Policy key ``terminal_latent_grounds`` (``off`` default = today's verdicts, the rollback;
``on``). With it on, the scene's ``supported_ending`` receipt carries ``RECEIPT_FIELD``.
"""

from __future__ import annotations

from collections.abc import Sequence

VERSION = "terminal_latent_grounds_v1"
POLICY_FIELD = "terminal_latent_grounds"
MODES = ("off", "on")
RECEIPT_FIELD = "latent_terminal_grounds"
ORIGIN = "modelled_terminal_ground_not_source_event"
#: Ball-track terminals of a final flight (``terminal_track_endpoint`` kinds).
KINDS = frozenset({"last_visible_sample", "fov_exit", "held_camera", "camera_cut", "point_end"})
#: Grounds after the origin contact that a final flight may model (owner: the 2nd bounce ends it).
MAX_TERMINAL_GROUNDS = 2


def applies(ending: dict | None) -> bool:
    """Whether a scene's ``supported_ending`` receipt opted in and is a ball-track terminal."""
    return (
        isinstance(ending, dict)
        and ending.get(RECEIPT_FIELD) == VERSION
        and ending.get("kind") in KINDS
    )


def mark(ending: dict | None, mode: str) -> dict | None:
    """The ``supported_ending`` receipt with the opt-in recorded (``mode == "on"`` and a
    ball-track terminal kind); otherwise unchanged."""
    if mode not in MODES:
        raise ValueError(f"{POLICY_FIELD} must be one of {MODES}, got {mode!r}")
    if mode == "off" or not isinstance(ending, dict) or ending.get("kind") not in KINDS:
        return ending
    return {**ending, RECEIPT_FIELD: VERSION}


def latent_frames(supplied: Sequence[float], modelled: Sequence[float]) -> list[float]:
    """Modelled impact frames that are latent terminal grounds (empty when the rule refuses:
    fewer modelled than supplied, an extra impact before a supplied bounce, or more than
    ``MAX_TERMINAL_GROUNDS`` grounds in all)."""
    supplied = sorted(float(f) for f in supplied)
    modelled = sorted(float(f) for f in modelled)
    extra = modelled[len(supplied) :]
    if not extra or len(modelled) > MAX_TERMINAL_GROUNDS:
        return []
    if supplied and extra[0] <= supplied[-1]:
        return []
    return extra


TRACK_WITNESS = "terminal_track"
TRACK_PICTURES = 3
TRACK_RMS_PX = 15.0
#: A fitted bounce is a row's latent ground when within this of a recorded latent frame.
LATENT_MATCH_FRAMES = 1.0


def track_evidence(projection: list[dict], start: float, end: float, frame: float) -> dict:
    """Pictures of the flight after ``frame`` (to ``end``) from per-picture projection rows
    (``measurement.native_projection``): count and rms of their residuals."""
    after = [
        float(r["error_px"])
        for r in projection
        if r.get("error_px") is not None
        and frame < float(r["frame"]) <= end
        and float(r["frame"]) >= start
    ]
    return {
        "frame": float(frame),
        "pictures_after": len(after),
        "rms_after_px": (sum(e * e for e in after) / len(after)) ** 0.5 if after else None,
    }


def track_witness(row: dict, projection: list[dict], fitted_frame: float) -> dict | None:
    """The track-witness receipt if ``fitted_frame`` is a latent terminal ground of verdict
    ``row`` (it carries ``RECEIPT_FIELD``) that the ball track follows; else None."""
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
    ok = (
        evidence["pictures_after"] >= TRACK_PICTURES
        and evidence["rms_after_px"] is not None
        and evidence["rms_after_px"] <= TRACK_RMS_PX
    )
    return evidence if ok else None


WINDOW_END_FRAMES = 1.0
WINDOW_END_REASON = "latent_terminal_at_window_end"


def window_end(result: dict) -> float | None:
    """The attempt's native window end (``source_plan.original_native_window[1]``), or None."""
    window = (result.get("source_plan") or {}).get("original_native_window")
    if not window or len(window) != 2 or window[1] is None:
        return None
    return float(window[1])


def window_end_decision(result: dict, flight: dict) -> dict | None:
    """The window-end check of one published flight record (``product_runner.attempt_flights``,
    span from ``trim.end_frame_before`` when trimmed), or None when its verdict row carries no
    latent terminal ground or the result has no window."""
    end = float((flight.get("trim") or {}).get("end_frame_before", flight["end_frame"]))
    start = float(flight["start_frame"])
    row = next(
        (
            f
            for f in (result.get("verdict") or {}).get("flights") or []
            if f.get("accepted")
            and abs(float(f["start_frame"]) - start) <= 1e-3
            and abs(float(f["end_frame"]) - end) <= 1e-3
        ),
        None,
    )
    receipt = (row or {}).get(RECEIPT_FIELD)
    if not isinstance(receipt, dict) or not receipt.get("latent_frames"):
        return None
    limit = window_end(result)
    if limit is None:
        return None
    fail = end >= limit - WINDOW_END_FRAMES
    return {
        "check": "latent_window_end",
        "fail": fail,
        "reasons": [WINDOW_END_REASON] if fail else [],
        "measures": {
            "flight_end_frame": end,
            "window_end_frame": limit,
            "latent_frames": list(receipt["latent_frames"]),
        },
    }
