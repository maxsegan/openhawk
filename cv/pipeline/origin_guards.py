"""Origin guards: two label-free post-fit checks on where a validated flight starts.

Next-run-integration lane (2026-10-25) found two classes of incorrect accepts on its cand3 arm:
split-fallback slots (3 of 8 sampled judged catastrophic) and non-serve flights launched from the
ground (a bounce taken as a contact). The false-origins diagnosis
(``cv/experiments/next_pin_r2/false_origins.py``) replays both; these are the guards it built.
Each runs in ``product_runner.step_assemble`` after the catastrophic catcher, reads only automatic
outputs, never changes a fit, and in ``demote`` mode moves a failing validated flight to the
best-effort tier (``confirmed`` False, reasons in ``validation.reasons`` and ``origin_guards``).

``TENNIS_S6_SPLIT_FALLBACK_GUARD`` (``off`` default = rollback, ``annotate``, ``demote``)
    A ``split_fallback`` slot carries the split child's fit, published because the child's own
    S6 verdict accepted it. The guard re-checks that from the child's own receipt: the child
    record exists, its verdict accepted the flight, the child's own
    ``best_effort_tier.DEMOTED_GATES`` checks (``bounce_rays_agree``,
    ``flight_reprojection_supported``: the audited high-risk S6 gates) passed, and the published
    state is the child's (start within ``STATE_TOLERANCE_M`` of its dense start), not the
    component's rejected joint fit (the pre-beam-refit-fix defect). It fails ``split_fallback_
    unverified`` otherwise. On cand3 all 251 slots pass: the catastrophic judgements were
    renders of the component's rejected fit (FINDINGS.md), so this is an integrity guard.

``TENNIS_S6_GROUND_START_GUARD`` (``off`` default = rollback, ``annotate``, ``demote``)
    A non-serve validated flight tagged ``low_launch`` by flight validation (launch contact fitted
    below ``flight_validation.LOW_LAUNCH_M``; a soft tag because low volleys, half volleys and
    pick-ups are real) fails when its start lacks contact evidence:

    - ``start_bounce_typed``: the event detector's bounce probability within one native frame of
      the start is at least ``fit_only_bounce_rules.WITNESS_P`` and above its contact probability;
    - ``start_no_detector_contact``: no detector contact record (any status: emitted, gate-held or
      model abstain) within ``fit_only_bounce_rules.JOIN_FRAMES`` of the start and a contact
      probability below ``WITNESS_P`` (e.g. a beam contact witnessed only by an audio onset);
    - ``start_out_of_reach``: the post-fit ``hitter_reach`` check measured every player's box foot
      point beyond its ``reach_max_m`` (after the box sigma) from the launch.

    A low start with a contact-typed detector record and a player in reach is kept.

``TENNIS_S6_LATENT_WINDOW_END_GUARD`` (``off`` default = rollback, ``annotate``, ``demote``)
    Not an origin check; it shares this assemble-step plumbing. A validated flight accepted with a
    latent terminal ground that ends within one frame of the attempt-window end fails
    ``latent_terminal_at_window_end`` (``s6_terminal_latent_grounds.window_end_decision``).
"""

from __future__ import annotations

import os
from collections.abc import Mapping

import numpy as np

from cv.pipeline import (
    best_effort_tier,
    fit_only_bounce_rules,
    s6_emitted_states,
    s6_terminal_latent_grounds,
)

SCHEMA = "origin_guards_v1"
SPLIT_SWITCH = "TENNIS_S6_SPLIT_FALLBACK_GUARD"
GROUND_SWITCH = "TENNIS_S6_GROUND_START_GUARD"
LATENT_SWITCH = "TENNIS_S6_LATENT_WINDOW_END_GUARD"
MODES = ("off", "annotate", "demote")
#: Published start vs the child's dense start: the same state up to float/JSON rounding.
STATE_TOLERANCE_M = 1e-3
LOW_LAUNCH_TAG = "low_launch"
SPLIT_REASON = "split_fallback_unverified"
GROUND_REASONS = ("start_bounce_typed", "start_no_detector_contact", "start_out_of_reach")


def _mode(switch: str, environ: Mapping[str, str] | None) -> str:
    value = (environ if environ is not None else os.environ).get(switch, "off").strip().lower()
    if value not in MODES:
        raise ValueError(f"{switch} must be one of {MODES}, got {value!r}")
    return value


def split_mode(environ: Mapping[str, str] | None = None) -> str:
    return _mode(SPLIT_SWITCH, environ)


def ground_mode(environ: Mapping[str, str] | None = None) -> str:
    return _mode(GROUND_SWITCH, environ)


def latent_mode(environ: Mapping[str, str] | None = None) -> str:
    return _mode(LATENT_SWITCH, environ)


# ---------------------------------------------------------------- split fallback


def _split_verdict(result: dict, start: float) -> dict | None:
    rows = [
        f
        for f in (result.get("verdict") or {}).get("flights") or []
        if f.get("split_fallback") and f.get("accepted")
    ]
    row = min(rows, key=lambda f: abs(float(f["start_frame"]) - start), default=None)
    if row is None or abs(float(row["start_frame"]) - start) > 0.01:
        return None
    return row


def split_fallback_decision(result: dict, flight: dict) -> dict | None:
    """The split-fallback check of one published flight record, or None when it is not a
    split-fallback slot."""
    if not flight.get("split_fallback"):
        return None
    measures: dict = {}
    reasons: list[str] = []
    row = _split_verdict(result, float(flight["start_frame"]))
    record = None
    if row is not None:
        record = next(
            (
                r
                for r in (result.get("split_fallback") or {}).get("records") or []
                if r.get("original_flight_index") == row.get("original_flight_index")
                and r.get("component_index") == row.get("component_index")
            ),
            None,
        )
    child = (((record or {}).get("result") or {}).get("verdict") or {}).get("flights") or []
    child = child[0] if len(child) == 1 else None
    if child is None:
        measures["child_record"] = False
        reasons.append(SPLIT_REASON)
    else:
        checks = child.get("checks") or {}
        measures.update(
            child_record=True,
            child_accepted=bool(child.get("accepted")),
            child_gates={g: checks.get(g) for g in best_effort_tier.DEMOTED_GATES},
            child_reprojection_rms_px=child.get("reprojection_rms_px"),
        )
        state = s6_emitted_states.emitted_state(row, s6_emitted_states.dense_states(result))
        published = flight.get("start_xyz_m")
        same = (
            state is not None
            and published is not None
            and float(np.linalg.norm(np.subtract(state["start_xyz"], published)))
            <= STATE_TOLERANCE_M
        )
        measures["published_is_child_state"] = bool(same)
        if not (
            child.get("accepted")
            and all(checks.get(g) is True for g in best_effort_tier.DEMOTED_GATES)
            and same
        ):
            reasons.append(SPLIT_REASON)
    return {
        "check": "split_fallback",
        "fail": bool(reasons),
        "reasons": reasons,
        "measures": measures,
    }


# ---------------------------------------------------------------- ground start


def _probability(detector, clip: str, frame: float, name: str) -> float | None:
    rows = detector.rows.get(fit_only_bounce_rules._clip_key(clip), {})
    k = fit_only_bounce_rules.CLASSES.index(name)
    centre = int(round(frame))
    near = [float(detector.prob[rows[f], k]) for f in (centre - 1, centre, centre + 1) if f in rows]
    return round(max(near), 6) if near else None


def start_evidence(detector, clip: str, frame: float) -> dict:
    """The event detector's contact evidence at one native frame of one clip."""
    records = [
        r
        for r in detector.near(clip, frame)
        if r.get("event_type") == "contact"
        and abs(fit_only_bounce_rules.record_frame(r) - frame) <= fit_only_bounce_rules.JOIN_FRAMES
    ]
    return {
        "contact_records": [fit_only_bounce_rules.detector_status(r) for r in records],
        "p_contact_pm1": _probability(detector, clip, frame, "contact"),
        "p_bounce_pm1": _probability(detector, clip, frame, "bounce"),
    }


def ground_start_reasons(evidence: dict, hitter_reach: dict | None) -> list[str]:
    """Missing-contact-evidence reasons for a low start (``GROUND_REASONS``, in order)."""
    p_contact = evidence.get("p_contact_pm1")
    p_bounce = evidence.get("p_bounce_pm1")
    witness = fit_only_bounce_rules.WITNESS_P
    reasons = []
    if p_bounce is not None and p_bounce >= witness and p_bounce > (p_contact or 0.0):
        reasons.append("start_bounce_typed")
    if not evidence.get("contact_records") and (p_contact is None or p_contact < witness):
        reasons.append("start_no_detector_contact")
    if "out_of_reach" in ((hitter_reach or {}).get("reasons") or []):
        reasons.append("start_out_of_reach")
    return reasons


def ground_start_decision(flight: dict, detector, clip: str) -> dict | None:
    """The ground-start check of one published flight record, or None when it does not apply
    (a serve, or no ``low_launch`` tag)."""
    if flight.get("role") == "serve":
        return None
    if LOW_LAUNCH_TAG not in ((flight.get("validation") or {}).get("tags") or []):
        return None
    evidence = start_evidence(detector, clip, float(flight["start_frame"]))
    reach = ((flight.get("post_fit_checks") or {}).get("checks") or {}).get("hitter_reach")
    reasons = ground_start_reasons(evidence, reach)
    measures = {
        **evidence,
        "launch_z_m": (flight.get("start_xyz_m") or [None] * 3)[2],
        "hitter_reach": None
        if reach is None
        else {"status": reach.get("status"), "reasons": reach.get("reasons")},
    }
    return {
        "check": "ground_start",
        "fail": bool(reasons),
        "reasons": reasons,
        "measures": measures,
    }


# ---------------------------------------------------------------- apply


def apply(
    result: dict,
    flights: list[dict],
    *,
    split: str = "off",
    ground: str = "off",
    detector=None,
    clip: str | None = None,
    latent: str = "off",
) -> dict[str, int]:
    """Annotate (and in ``demote`` mode demote) the validated flights of one S6 result in place.

    Each checked flight gets ``origin_guards`` ({"schema", "checks", "reasons", "demote"});
    a demoted one gets ``confirmed`` False and the reasons in ``validation.reasons``."""
    tally: dict[str, int] = {}
    for flight in flights:
        if not flight.get("confirmed"):
            continue
        checks, demote_reasons = [], []
        if split != "off":
            decision = split_fallback_decision(result, flight)
            if decision is not None:
                checks.append(decision)
                if decision["fail"] and split == "demote":
                    demote_reasons += decision["reasons"]
        if ground != "off" and detector is not None and clip is not None:
            decision = ground_start_decision(flight, detector, clip)
            if decision is not None:
                checks.append(decision)
                if decision["fail"] and ground == "demote":
                    demote_reasons += decision["reasons"]
        if latent != "off":
            decision = s6_terminal_latent_grounds.window_end_decision(result, flight)
            if decision is not None:
                checks.append(decision)
                if decision["fail"] and latent == "demote":
                    demote_reasons += decision["reasons"]
        if not checks:
            continue
        reasons = [r for c in checks for r in c["reasons"]]
        flight["origin_guards"] = {
            "schema": SCHEMA,
            "checks": checks,
            "reasons": reasons,
            "demote": bool(demote_reasons),
        }
        for c in checks:
            key = f"{c['check']}:{'fail' if c['fail'] else 'pass'}"
            tally[key] = tally.get(key, 0) + 1
        if demote_reasons:
            flight["confirmed"] = False
            validation = flight.setdefault("validation", {"ok": False, "reasons": [], "tags": []})
            validation["ok"] = False
            validation["reasons"] = list(validation.get("reasons") or []) + demote_reasons
            tally["demoted"] = tally.get("demoted", 0) + 1
    return tally


def document_block(split: str, ground: str, tally: dict[str, int], latent: str = "off") -> dict:
    return {
        "origin_guards": {
            "schema": SCHEMA,
            "split_fallback_switch": split,
            "ground_start_switch": ground,
            **({"latent_window_end_switch": latent} if latent != "off" else {}),
            "tally": tally,
            "note": "Each checked validated flight carries origin_guards (checks, reasons, "
            "measures). demote moves failing flights to the best-effort tier; annotate only "
            "records. Split-fallback: the child's own receipt and published state; ground "
            "start: contact evidence at a low_launch start.",
        }
    }
