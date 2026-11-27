"""Retain a witnessed terminal net approach before an unsupported fitted rebound.

Experimental, default OFF (TENNIS_TERMINAL_NET_PREFIX). This never adds states,
events or bounces. Only an otherwise confirmed accepted flight demoted solely by
fit-only bounce rules can qualify. Its original final-contact ownership, emitted
net-hit record, fitted net stop, pre-net observations and legal scoreboard ending
must agree. The emitted trajectory ends at the net; no post-net bounce is promoted.
All existing S6, flight validation and subsequent post-fit checks still apply.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
import os

from cv.pipeline import fit_only_bounce_rules as rules
from cv.pipeline import post_fit_checks, s6_first_contact_role

SWITCH = "TENNIS_TERMINAL_NET_PREFIX"
SCHEMA = "terminal_net_prefix_v1"
# A stopped ball dropping off the mesh, not a fast rebound or a returned volley.
NET_STOP_SPEED_MAX_MPS = 5.0


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    value = (os.environ if environ is None else environ).get(SWITCH, "off")
    if value not in {"off", "on"}:
        raise ValueError(f"{SWITCH} must be on or off, not {value!r}")
    return value == "on"


def propose(
    flight: dict,
    dense: dict | None,
    decision: dict,
    *,
    events: list[dict],
    detector: rules.DetectorRecord,
    clip: str,
    score_measures: dict,
    observed_frames: set[int],
) -> dict:
    """A trim proposal or explicit abstention; every input is an automatic output.

    ``score_measures`` comes from the existing whole-point scoreboard check,
    including last-attempt and terminal ownership checks. Its diagnostic fail
    never becomes a hard rejection: this recovery merely abstains.
    """
    receipt = {"schema": SCHEMA, "eligible": False, "creates_flight_or_bounce": False}

    def abstain(reason: str) -> dict:
        return receipt | {"abstention_reason": reason}

    if not flight.get("confirmed") or not decision.get("demote"):
        return abstain("not_otherwise_confirmed_fit_only_demotion")
    if not set(decision.get("reasons") or []).issubset(rules.REASONS):
        return abstain("another_demotion_reason")
    if flight.get("after_point_end") or flight.get("role") not in {"final", "serve"}:
        return abstain("not_competitive_terminal_role")
    if dense is None or not dense.get("positions"):
        return abstain("no_dense_state")
    start, end = float(flight["start_frame"]), float(flight["end_frame"])
    contacts = [e for e in events if e.get("event_type") == "contact"]
    if not contacts:
        return abstain("no_original_contact_inventory")
    last = max(contacts, key=lambda e: float(e["frame"]))
    if last.get("annotation_origin") != "automatic":
        return abstain("contact_not_declared_automatic")
    if abs(float(last["frame"]) - start) > 1.0 or not s6_first_contact_role.supported(last):
        return abstain("original_final_contact_unresolved_or_different")
    # An automatic ambiguity after this contact is not permission to call it final.
    if any(float(e["frame"]) > start + 1.0 for e in contacts):
        return abstain("later_original_contact")
    nets = sorted(float(h["frame"]) for h in dense.get("net_hits") or [])
    nets = [f for f in nets if start < f < end]
    if not nets:
        return abstain("no_inside_fitted_net_hit")
    cut = nets[0]
    impact = next(h for h in dense["net_hits"] if float(h["frame"]) == cut)
    xyz, outgoing = impact.get("x"), impact.get("v_out")
    tape = impact.get("tape_height_m")
    if xyz is None or outgoing is None or tape is None:
        return abstain("net_geometry_or_outgoing_velocity_unavailable")
    if (
        not all(math.isfinite(float(v)) for v in [*xyz, *outgoing, tape])
        or not 0.0 <= float(xyz[0]) <= 10.97
        or abs(float(xyz[1]) - post_fit_checks.NET_Y_M) > post_fit_checks.BALL_RADIUS_M
        or not post_fit_checks.BALL_RADIUS_M
        <= float(xyz[2])
        <= float(tape) + post_fit_checks.BALL_RADIUS_M
    ):
        return abstain("impact_outside_net_mesh")
    outgoing_speed = math.sqrt(sum(float(v) ** 2 for v in outgoing))
    if outgoing_speed > NET_STOP_SPEED_MAX_MPS:
        return abstain("fast_net_rebound_or_possible_volley")
    nearby = detector.near(clip, cut)
    net_records = [r for r in nearby if r.get("event_type") == "net_hit" and not r.get("abstain")]
    if not net_records or any(r.get("event_type") != "net_hit" for r in nearby):
        return abstain("net_hit_unwitnessed_or_competing_type")
    bad = [b for b in decision.get("bounces") or [] if b.get("reason")]
    if not bad or any(float(b["fitted_frame"]) <= cut + rules.JOIN_FRAMES for b in bad):
        return abstain("bad_bounce_not_strictly_after_net")
    if sum(start <= f < cut for f in observed_frames) < 3:
        return abstain("insufficient_pre_net_observations")
    status, _ = post_fit_checks.decide_scoreboard(score_measures)
    if status != "pass" or score_measures.get("ending") != "net":
        return abstain("scoreboard_does_not_corroborate_terminal_net")
    # The whole-point check resolves the loser from launch side and scoreboard.
    # Do not trim a net cord that continues to the opponent's half.
    positions = dense["positions"]
    dense_start, dense_end = float(dense["start_frame"]), float(dense["end_frame"])
    if dense_end <= dense_start:
        return abstain("invalid_dense_span")
    launch_y = float(positions[0][1])
    side = 1 if launch_y > post_fit_checks.NET_Y_M else -1
    for i, xyz in enumerate(positions):
        frame = dense_start + (dense_end - dense_start) * i / max(len(positions) - 1, 1)
        if not all(math.isfinite(float(v)) for v in xyz):
            return abstain("nonfinite_dense_state")
        if (
            cut < frame <= end
            and side * (float(xyz[1]) - post_fit_checks.NET_Y_M) < -post_fit_checks.BALL_RADIUS_M
        ):
            return abstain("net_cord_continues_to_opponent")
    return receipt | {
        "eligible": True,
        "end_frame": cut,
        "end_frame_before": end,
        "reason": "witnessed_terminal_net_before_unwitnessed_rebound",
        "net_records": [
            {"frame": rules.record_frame(r), "event_type": "net_hit"} for r in net_records
        ],
        "scoreboard": score_measures,
        "removed_bounce_frames": [b["fitted_frame"] for b in bad],
        "observed_pre_net_frames": sum(start <= f < cut for f in observed_frames),
        "net_outgoing_speed_mps": outgoing_speed,
    }
