"""Point ending record: how did the attempt's final recovered shot end?

Post-processing on one published attempt (``MATCH_RESULT.json`` attempt dict). It reads only the
attempt's own flights and slots, never a label, and changes no flight. The record answers what
the downstream consumers of an ending need (point winner, in/out call, Thin-Edge last-shot row,
dead-ball trimming): which flight is the final one, where it ended, and whether the rally is
known to continue after it.

- Final flight: the last validated flight (accepted, confirmed, before the point end). With
  ``best_effort_final`` a later fitted-but-unvalidated or anchored slot may take its place; it is
  marked with its tier and never becomes a validated flight.
- Call (``in`` / ``out`` / ``net`` / ``none``) from, in order: the first fitted bounce; a net-plane
  crossing below the tape in the fitted path; with ``extrapolate`` the free-flight continuation of
  the path's end state (``physics.flight.sample_states``, launch spin) to the ground or the net.
  Serves use the cross-court service box; rally shots the singles court. A first bounce on the
  hitter's own side is a net ending.
- ``rally_continues``: a later detected slot (contact-to-contact interval) exists after the final
  flight, so the shot was returned (or the slot is a dead-ball contact) and the call does not end
  the point by itself.
- ``dead_ball_veto`` (default off; endings-by-kind lane 2026-10-25): the final flight is the first
  validated rally flight (not a serve) whose fitted first bounce is out by at least
  ``DEAD_BALL_MIN_MARGIN_M``. Later validated flights are dead-ball strikes (the receiver hitting
  an out ball back) and are counted in ``dead_ball_flights``; no later slot replaces the final
  flight. Fitted serve faults, net endings and second bounces on earlier flights are too often
  wrong (the rally continued) to end the point: Hawk-Eye development, endings_by_kind/REPORT.md.

Development evidence: ``cv/experiments/point_endings/REPORT.md``.
"""

from __future__ import annotations

import math

import numpy as np

from cv.pipeline.net_geometry import COURT_L, COURT_W, NET_Y, net_height_at

SCHEMA = "point_ending_v1"
BALL_R_M = 0.0325
SINGLES_HALF_W_M = 4.115
SERVICE_LINE_M = 6.40
SAMPLE_HZ = 60.0  # published positions_m keep every 4th 240 Hz sample
HORIZON_S = 2.5
# Development (11 Hawk-Eye matches): extrapolations of at most 0.15 s call the true final strike
# right 89% of the time (fitted bounces 90%); longer ones 64%, so they abstain.
MAX_EXTRAPOLATION_S = 0.15
# Fitted bounces within 0.3 m of the deciding line are called right 82% vs 97% beyond.
CLOSE_LINE_M = 0.3
STEP_S = 0.005
FITTED_TIERS = ("fitted_unvalidated", "anchored")
# A fitted out bounce must clear the deciding line by this much before later flights are treated
# as dead-ball strikes (close calls are where fitted bounces are least reliable, see CLOSE_LINE_M).
DEAD_BALL_MIN_MARGIN_M = CLOSE_LINE_M
DEAD_BALL_REASONS = ("out",)


def validated_flights(attempt: dict, rally_veto: bool = False) -> list[dict]:
    """Accepted confirmed flights before the point end (with ``rally_veto``, the
    ``point_end_tag`` rally veto re-admits a rally tagged behind a serve-type call)."""
    accepted = [
        f
        for f in attempt.get("accepted_flights") or []
        if f.get("confirmed") is not False and f.get("start_xyz_m") is not None
    ]
    keep_tagged = False
    if rally_veto and attempt.get("point_end_call"):
        from cv.pipeline import point_end_tag

        tagged = [f for f in accepted if f.get("after_point_end")]
        keep_tagged = point_end_tag.rally_follows(attempt["point_end_call"], tagged)
    return sorted(
        (f for f in accepted if keep_tagged or not f.get("after_point_end")),
        key=lambda f: float(f["start_frame"]),
    )


def slots(attempt: dict) -> list[dict]:
    return sorted(
        (s for s in attempt.get("best_effort_flights") or [] if not s.get("after_point_end")),
        key=lambda s: float(s["start_frame"]),
    )


def classify_landing(xy, start_xyz, serve: bool) -> str:
    """In / out / net for a first ground contact at ``xy`` (court frame) of a shot from ``start``."""
    x, y = float(xy[0]), float(xy[1])
    hitter_near = float(start_xyz[1]) < NET_Y
    if (y < NET_Y) == hitter_near:
        return "net"
    depth = abs(y - NET_Y)
    lateral = x - 0.5 * COURT_W
    if serve:
        if depth > SERVICE_LINE_M + BALL_R_M or abs(lateral) > SINGLES_HALF_W_M + BALL_R_M:
            return "out"
        server_lateral = float(start_xyz[0]) - 0.5 * COURT_W
        if lateral * server_lateral > 0:
            return "out"  # same side of the centre line: wrong box
        return "in"
    if depth > 0.5 * COURT_L + BALL_R_M or abs(lateral) > SINGLES_HALF_W_M + BALL_R_M:
        return "out"
    return "in"


def line_margin(xy, start_xyz, serve: bool) -> float:
    """Distance (m) from the landing to the nearest line that decides its in/out call."""
    x, y = float(xy[0]), float(xy[1])
    depth = abs(y - NET_Y)
    lateral = abs(x - 0.5 * COURT_W)
    length = SERVICE_LINE_M if serve else 0.5 * COURT_L
    margins = [abs(depth - length), abs(lateral - SINGLES_HALF_W_M), depth]
    if serve:
        margins.append(lateral)  # centre service line
    return float(min(margins))


def _net_crossing(points: np.ndarray) -> tuple[bool, float | None]:
    """(crosses the net plane, height margin over the tape at the crossing) for a path."""
    for a, b in zip(points, points[1:]):
        if (a[1] - NET_Y) * (b[1] - NET_Y) <= 0 and a[1] != b[1]:
            w = (NET_Y - a[1]) / (b[1] - a[1])
            p = a + w * (b - a)
            return True, float(p[2] - net_height_at(float(p[0])))
    return False, None


def end_state(flight: dict) -> tuple[np.ndarray, np.ndarray] | None:
    pos = np.asarray(flight.get("positions_m") or [], dtype=float)
    if pos.ndim != 2 or len(pos) < 3:
        return None
    dt = 1.0 / SAMPLE_HZ
    v = (3 * pos[-1] - 4 * pos[-2] + pos[-3]) / (2 * dt)
    if not np.all(np.isfinite(v)):
        return None
    return pos[-1], v


def extrapolate(flight: dict) -> dict | None:
    """Free-flight continuation of the path end to the ground (or into the net)."""
    from physics.flight import sample_states

    state = end_state(flight)
    if state is None:
        return None
    x0, v0 = state
    spin = np.asarray(
        ((flight.get("launch_spin") or {}).get("xyz_rad_s")) or [0.0, 0.0, 0.0], float
    )
    if spin.shape != (3,) or not np.all(np.isfinite(spin)):
        spin = np.zeros(3)
    times = np.arange(STEP_S, HORIZON_S + STEP_S / 2, STEP_S)
    pts, _, _ = sample_states(x0, v0, spin, times)
    path = np.vstack([x0[None], pts])
    below = np.where(path[:, 2] <= BALL_R_M)[0]
    if x0[2] <= BALL_R_M:
        return {"landing_xy_m": [float(x0[0]), float(x0[1])], "seconds": 0.0, "net": False}
    if not len(below):
        return None
    i = int(below[0])
    a, b = path[i - 1], path[i]
    w = (a[2] - BALL_R_M) / (a[2] - b[2]) if a[2] != b[2] else 1.0
    land = a + w * (b - a)
    crossed, margin = _net_crossing(path[: i + 1])
    return {
        "landing_xy_m": [float(land[0]), float(land[1])],
        "seconds": float(times[i - 1] if i > 0 else 0.0),
        "net": bool(crossed and margin is not None and margin < 0),
    }


def flight_call(
    flight: dict, *, use_extrapolation: bool, max_extrapolation_s: float = MAX_EXTRAPOLATION_S
) -> tuple[str, str, list[float] | None, float | None]:
    start = flight["start_xyz_m"]
    serve = flight.get("role") == "serve"
    bounces = flight.get("bounces_xyz_m") or []
    path = np.asarray(flight.get("positions_m") or [], dtype=float)
    if bounces:
        b = bounces[0]
        if len(path) >= 2:
            # A crossing below the tape before the first bounce is a net ending.
            upto = path[path[:, 2] > BALL_R_M + 1e-6] if len(path) else path
            crossed, margin = _net_crossing(upto)
            if crossed and margin is not None and margin < -0.05:
                return "net", "fitted_net_crossing", [float(b[0]), float(b[1])], 0.0
        return classify_landing(b, start, serve), "fitted_bounce", [float(b[0]), float(b[1])], 0.0
    if int(flight.get("net_hits") or 0) > 0:
        return "net", "fitted_net_hit", None, 0.0
    if len(path) >= 2:
        crossed, margin = _net_crossing(path)
        if crossed and margin is not None and margin < -0.05:
            return "net", "fitted_net_crossing", None, 0.0
    if use_extrapolation:
        ext = extrapolate(flight)
        if ext is not None and ext["seconds"] > max_extrapolation_s:
            return "none", "extrapolation_too_long", None, ext["seconds"]
        if ext is not None:
            if ext["net"]:
                return "net", "extrapolated_net", ext["landing_xy_m"], ext["seconds"]
            call = classify_landing(ext["landing_xy_m"], start, serve)
            return call, "extrapolated", ext["landing_xy_m"], ext["seconds"]
    return "none", "no_terminal_evidence", None, None


def ground_contacts_s(flight: dict) -> list[float]:
    """Seconds after the flight start of each ground contact on the published path."""
    pos = np.asarray(flight.get("positions_m") or [], dtype=float)
    if pos.ndim != 2 or len(pos) < 3:
        return []
    z = pos[:, 2]
    out = []
    for i in range(1, len(z) - 1):
        if z[i] < BALL_R_M + 0.03 and z[i] <= z[i - 1] and z[i] < z[i + 1]:
            out.append(i / SAMPLE_HZ)
    if z[-1] < BALL_R_M + 0.03 and z[-1] <= z[-2]:
        out.append((len(z) - 1) / SAMPLE_HZ)
    return out


def net_plane_s(flight: dict) -> float | None:
    pos = np.asarray(flight.get("positions_m") or [], dtype=float)
    for i in range(1, len(pos)):
        if (pos[i - 1][1] - NET_Y) * (pos[i][1] - NET_Y) <= 0 and pos[i - 1][1] != pos[i][1]:
            return i / SAMPLE_HZ
    return None


def dead_offset_s(flight: dict, call: str) -> float | None:
    """Seconds after the flight start when the ball is dead on the published path, if visible.

    Out: the first ground contact. Net: the net-plane crossing, else the first ground contact
    (a net ball drops on the hitter's side). In: the second ground contact. None otherwise.
    """
    grounds = ground_contacts_s(flight)
    if call == "out":
        return grounds[0] if grounds else None
    if call == "net":
        t = net_plane_s(flight)
        return t if t is not None else (grounds[0] if grounds else None)
    if call == "in":
        return grounds[1] if len(grounds) > 1 else None
    return None


def decisive_end(flight: dict, min_margin_m: float = DEAD_BALL_MIN_MARGIN_M) -> str | None:
    """Why the flight's own fitted path ends the point (``out`` / ``net`` / ``second_bounce``)."""
    call, _, xy, _ = flight_call(flight, use_extrapolation=False)
    if call == "net":
        return "net"
    if call == "out" and xy is not None:
        serve = flight.get("role") == "serve"
        if line_margin(xy, flight["start_xyz_m"], serve) >= min_margin_m:
            return "out"
    if call == "in" and len(ground_contacts_s(flight)) >= 2:
        return "second_bounce"
    return None


def infer(
    attempt: dict,
    *,
    extrapolate_terminal: bool = True,
    best_effort_final: bool = False,
    max_extrapolation_s: float = MAX_EXTRAPOLATION_S,
    rally_veto: bool = False,
    dead_ball_veto: bool = False,
) -> dict | None:
    """The attempt's ending record, or None when it has no final flight candidate."""
    flights = validated_flights(attempt, rally_veto)
    dead_ball_flights, dead_ball_reason = 0, None
    if dead_ball_veto:
        for i, f in enumerate(flights[:-1]):
            reason = None if f.get("role") == "serve" else decisive_end(f)
            if reason in DEAD_BALL_REASONS:
                dead_ball_flights, dead_ball_reason = len(flights) - 1 - i, reason
                flights = flights[: i + 1]
                break
    final = flights[-1] if flights else None
    tier = "validated" if final is not None else None
    all_slots = slots(attempt)
    if best_effort_final and not dead_ball_flights:
        after = -math.inf if final is None else float(final["end_frame"]) - 0.5
        fitted = [
            s
            for s in all_slots
            if s.get("tier") in FITTED_TIERS
            and s.get("start_xyz_m") is not None
            and float(s["start_frame"]) >= after
        ]
        if fitted:
            final, tier = fitted[-1], fitted[-1]["tier"]
    if final is None:
        return None
    end = float(final["end_frame"])
    later = [
        s
        for s in all_slots
        if float(s["start_frame"]) >= end - 0.5
        and abs(float(s["start_frame"]) - float(final["start_frame"])) > 0.5
    ]
    call, source, xy, seconds = flight_call(
        final, use_extrapolation=extrapolate_terminal, max_extrapolation_s=max_extrapolation_s
    )
    serve = final.get("role") == "serve"
    margin = (
        None
        if xy is None or call in ("net", "none")
        else line_margin(xy, final["start_xyz_m"], serve)
    )
    path_end_z = None
    if final.get("positions_m"):
        path_end_z = float(final["positions_m"][-1][2])
    hitter_side = "near" if float(final["start_xyz_m"][1]) < NET_Y else "far"
    return {
        "schema": SCHEMA,
        "final_start_frame": float(final["start_frame"]),
        "final_end_frame": end,
        "final_tier": tier,
        "final_role": final.get("role"),
        "call": call,
        "call_source": source,
        "landing_xy_m": xy,
        "line_margin_m": margin,
        "extrapolated_s": seconds if source.startswith("extrapolat") else None,
        "path_end_z_m": path_end_z,
        "hitter_side": hitter_side,
        "hitter_wins": None if call == "none" else call == "in",
        "close_call": bool(margin is not None and margin < CLOSE_LINE_M),
        "rally_continues": bool(later) and not dead_ball_flights,
        "dead_offset_s": dead_offset_s(final, call),
        "later_slots": len(later),
        "dead_ball_flights": dead_ball_flights,
        "dead_ball_reason": dead_ball_reason,
    }


# ----------------------------------------------------------------------------- event ending
# Default-off (endings-by-kind lane 2026-10-25). The final flight is missing on most points
# (S6 has no 3D state for the final shot, or a dead-ball strike after the ending is fitted), but
# the event decoder usually proposes the final shot's first bounce, and a bounce lies on the
# ground, so its per-frame homography position decides in / out / net without any 3D fit.
EVENT_MIN_PROBABILITY = 0.3
EVENT_MIN_OUT_MARGIN_M = 0.3


def event_rows(emissions: list[dict], clip: str) -> list[dict]:
    """Normalise event emissions (decoder rows or the slim cache) of one clip to
    ``{type, frame, abstain, p, xy}``; ``xy`` is the ground-plane court position (None unless
    the per-frame transport is reliable)."""
    out = []
    for e in emissions:
        c = e.get("clip", "")
        if c != clip and not c.endswith("__" + clip):
            continue
        kind = e.get("type") or e.get("event_type")
        if kind not in ("contact", "bounce", "net_hit") or e.get("frame") is None:
            continue
        if "cx" in e:
            fx, fy, reliable = e.get("cx"), e.get("cy"), e.get("reliable")
            p = e.get("p")
        else:
            loc = e.get("location") or {}
            tr = loc.get("court_transport") or {}
            fx, fy = loc.get("court_x_fraction"), loc.get("court_y_fraction")
            reliable = (
                tr.get("reliable_per_frame")
                and not tr.get("static_fallback")
                and not tr.get("held")
            )
            p = (e.get("class_probabilities") or {}).get(kind)
        xy = None
        if reliable and fx is not None and fy is not None:
            xy = (float(fx) * COURT_W, float(fy) * COURT_L)
        out.append(
            {
                "type": kind,
                "frame": float(e["frame"]),
                "abstain": bool(e.get("abstain")),
                "p": None if p is None else float(p),
                "xy": xy,
            }
        )
    return sorted(out, key=lambda r: r["frame"])


def _side(y: float) -> str:
    return "near" if y < NET_Y else "far"


# ----------------------------------------------------------------------------- serve evidence
# Default-off (s6-coverage-endings-fix 2026-10-25, ``TENNIS_POINT_ENDING=events_serve``). The
# event ending took the clip's first detected contact as the serve and started it on the centre
# line, so a missed serve judged a rally shot against the service box and the box side was never
# checked. With serve evidence the serve is the contact by the identified server at the ledger's
# first impact; a contact the evidence cannot place does not decide.
#: Serve contact minus the ledger's first impact, seconds (production validated serves: median
#: +2 frames, 75% within 6; the return comes >= ~0.5 s after the serve).
SERVE_WINDOW_S = (-0.25, 0.35)
_SCORE_POINTS = {"0": 0, "15": 1, "30": 2, "40": 3, "AD": 4, "A": 4}


def _score_court(ledger: dict) -> str | None:
    """``deuce`` / ``ad`` from the decoded score's point parity (games and tiebreaks alike)."""
    total = 0
    for key in ("points_1", "points_2"):
        value = str(ledger.get(key) or "").strip().upper()
        if value in _SCORE_POINTS:
            total += _SCORE_POINTS[value]
        elif value.isdigit():
            total += int(value)
        else:
            return None
    return "deuce" if total % 2 == 0 else "ad"


def serve_evidence(attempt: dict, fps: float | None) -> dict:
    """Explicit serve evidence of one published attempt, from the ledger and player identity.

    ``server_side`` (near/far) is player identity's server end; ``serve_frame`` the ledger's
    first impact on the clip's 1-based frame clock (clip frame 1 = ``rally_t_start``);
    ``lateral_sign`` the court x side of the server (+1 above the centre line) from the score's
    deuce/ad parity: a near server serves deuce from +x, a far server from -x (Hawk-Eye dev,
    1,602 validated serves, 97% agree). Missing pieces are None."""
    identity = attempt.get("player_identity") or {}
    ledger = attempt.get("ledger") or {}
    side = identity.get("server_side")
    side = side if side in ("near", "far") else None
    frame = None
    try:
        first, start = float(ledger["first_impact_t"]), float(ledger["rally_t_start"])
        if fps and math.isfinite(first) and math.isfinite(start):
            frame = (first - start) * float(fps) + 1.0
    except (KeyError, TypeError, ValueError):
        pass
    court = _score_court(ledger)
    lateral = None
    if side is not None and court is not None:
        lateral = 1.0 if (side == "near") == (court == "deuce") else -1.0
    return {
        "server_side": side,
        "serve_frame": frame,
        "fps": float(fps) if fps else None,
        "court": court,
        "lateral_sign": lateral,
    }


def _contact_role(c: dict, serve: dict, serve_taken: bool) -> str | None:
    """``serve`` / ``rally`` / ``pre_serve`` / None (cannot be placed) for one contact.

    In the serve window the identified server hits the serve; the contact's own ground
    projection does not decide the end there (a near server's contact ~3 m up projects past
    the net), but its lateral side must agree with the score's deuce/ad side (Hawk-Eye dev:
    parity alone 96% right, projection alone 94%, the two agreeing 98%)."""
    frame, fps = serve.get("serve_frame"), serve.get("fps")
    if frame is None or not fps:
        return None
    lo, hi = SERVE_WINDOW_S
    delta = (c["frame"] - frame) / fps
    if delta < lo:
        return "pre_serve"
    if delta <= hi:
        lateral = serve.get("lateral_sign")
        if serve_taken or serve.get("server_side") is None or lateral is None:
            return None
        if c["xy"] is not None and (c["xy"][0] - 0.5 * COURT_W) * lateral < 0:
            # The contact's own lateral side contradicts the score's deuce/ad side.
            return None
        return "serve"
    return "rally"


def event_ending(
    rows: list[dict],
    *,
    min_probability: float = EVENT_MIN_PROBABILITY,
    min_out_margin_m: float = EVENT_MIN_OUT_MARGIN_M,
    serve: dict | None = None,
) -> dict | None:
    """The first decisive ending in the clip's event proposals, or None.

    Proposals: emitted events plus abstained ones whose own class probability is at least
    ``min_probability``. After each contact, the first located bounce before the next contact
    decides: on the hitter's half -> net; out of the singles court (service box for the clip's
    first contact) by at least ``min_out_margin_m`` -> out; in, followed by a second bounce on
    the same half or by no later contact -> in. The hitter's half is the contact's own ground
    projection, else the half of the bounce before it. Later events (dead-ball strikes) are
    ignored.

    With ``serve`` (``serve_evidence``) the serve is the first contact at the ledger's first
    impact (``SERVE_WINDOW_S``), hit by the identified server from the scored deuce/ad side into
    the cross-court box; contacts after the window are rally shots, contacts before it are not
    shots, and a contact the evidence cannot place (no serve time, server or score) decides
    nothing. Without ``serve`` the
    legacy rule stands: the first contact is the serve from the centre line."""
    props = [
        r for r in rows if not r["abstain"] or (r["p"] is not None and r["p"] >= min_probability)
    ]
    contacts = [i for i, r in enumerate(props) if r["type"] == "contact"]
    serve_taken = False
    for n, ci in enumerate(contacts):
        c = props[ci]
        end = contacts[n + 1] if n + 1 < len(contacts) else len(props)
        bounces = [r for r in props[ci + 1 : end] if r["type"] == "bounce" and r["xy"]]
        hitter = _side(c["xy"][1]) if c["xy"] else None
        if hitter is None:
            before = [r for r in props[:ci] if r["type"] == "bounce" and r["xy"]]
            hitter = _side(before[-1]["xy"][1]) if before else None
        role = None
        lateral = 0.0
        if serve is not None:
            role = _contact_role(c, serve, serve_taken)
            serve_taken = serve_taken or role == "serve"
            if role in (None, "pre_serve"):
                continue
            if role == "serve":
                hitter, lateral = serve["server_side"], float(serve["lateral_sign"])
        if not bounces or hitter is None:
            continue
        b1 = bounces[0]
        serve_shot = role == "serve" if serve is not None else n == 0
        start = (
            0.5 * COURT_W + lateral,
            NET_Y - 1.0 if hitter == "near" else NET_Y + 1.0,
            1.0,
        )
        call = classify_landing(b1["xy"], start, serve_shot)
        reason = None
        if call == "net":
            reason = "bounce_on_hitter_half"
        elif call == "out":
            if line_margin(b1["xy"], start, serve_shot) >= min_out_margin_m:
                reason = "out_bounce"
        elif len(bounces) > 1 and _side(bounces[1]["xy"][1]) == _side(b1["xy"][1]):
            reason = "second_bounce"
        elif n + 1 == len(contacts):
            reason = "unreturned"
        if reason is not None:
            return {
                "call": call,
                "reason": reason,
                "hitter_side": hitter,
                "contact_frame": c["frame"],
                "bounce_frame": b1["frame"],
                "landing_xy_m": list(b1["xy"]),
                "line_margin_m": None
                if call == "net"
                else line_margin(b1["xy"], start, serve_shot),
                "contact_index": n,
                "abstained_used": bool(c["abstain"] or b1["abstain"]),
                **({} if serve is None else {"contact_role": role}),
            }
    return None


EVENT_LATER_FRAMES = 3.0


def infer_with_events(
    attempt: dict, emissions: list[dict], *, serve: dict | None = None, **kwargs
) -> dict | None:
    """Ending record with the event ending as fallback (endings-by-kind candidate).

    The record is ``infer(attempt, best_effort_final=True, dead_ball_veto=True, **kwargs)``. The
    event ending (``event_ending`` on the attempt clip's emissions) replaces it when the record
    has no call, or when the event ending's deciding contact is more than
    ``EVENT_LATER_FRAMES`` after the record's final flight start (the record missed the final
    shot). The returned record then carries ``source: "event"``, the event call, hitter side,
    landing and frames, and no flight fields. Sealed evidence: endings_by_kind/REPORT.md.
    ``serve`` (``serve_evidence``) switches the event ending to explicit serve evidence."""
    kwargs = {"best_effort_final": True, "dead_ball_veto": True, **kwargs}
    rec = infer(attempt, **kwargs)
    event = event_ending(event_rows(emissions, attempt["clip"]), serve=serve)
    use_event = event is not None and (
        rec is None
        or rec["call"] == "none"
        or event["contact_frame"] > rec["final_start_frame"] + EVENT_LATER_FRAMES
    )
    if not use_event:
        return None if rec is None else {**rec, "source": "record"}
    return {
        "schema": SCHEMA,
        "source": "event",
        "final_start_frame": event["contact_frame"],
        "final_tier": "event",
        "call": event["call"],
        "call_source": f"event_{event['reason']}",
        "landing_xy_m": event["landing_xy_m"],
        "line_margin_m": event["line_margin_m"],
        "hitter_side": event["hitter_side"],
        "hitter_wins": event["call"] == "in",
        "close_call": bool(
            event["line_margin_m"] is not None and event["line_margin_m"] < CLOSE_LINE_M
        ),
        "bounce_frame": event["bounce_frame"],
        "abstained_used": event["abstained_used"],
        "record_call": None if rec is None else rec["call"],
        **(
            {}
            if serve is None
            else {"contact_role": event.get("contact_role"), "serve_evidence": serve}
        ),
    }


# ----------------------------------------------------------------------------- product switch
SWITCH = "TENNIS_POINT_ENDING"
MODES = ("off", "record", "events", "events_serve")


def mode() -> str:
    """``off`` (default, rollback): no ending record; ``record``: ``infer`` with best-effort
    final and the dead-ball veto; ``events``: ``infer_with_events`` (record + event ending);
    ``events_serve``: ``events`` with the event ending's serve taken from explicit serve
    evidence (``serve_evidence``) instead of the first detected contact."""
    import os

    value = os.environ.get(SWITCH, "off").strip().lower() or "off"
    if value not in MODES:
        raise ValueError(f"{SWITCH} must be one of {MODES}, got {value!r}")
    return value


def emission_fps(emissions: list[dict]) -> float | None:
    """The decoder's native frame rate (every located emission carries the match's)."""
    for e in emissions:
        fps = (e.get("location") or {}).get("fps")
        if fps:
            return float(fps)
    return None


# ----------------------------------------------------------------------------- own-half depth
# Default-off (refit-net-repair-20261119, ``TENNIS_OWN_HALF_NET_DEPTH_M=<m>``). ``classify_landing`` calls "net"
# whenever the first bounce is on the hitter's half, at any depth; a ball stopped by the net drops beside it. The
# automatic score agrees with the implied loser at 0.93-0.96 for fitted own-half landings within 4 m of the net and
# falls to 0.61 beyond 10 m (development census, cv/experiments/refit_net_repair/REPORT.md): a deep own-half first
# bounce is the final flight misread (usually the other player's shot), not a net ending. The call abstains.
OWN_HALF_SWITCH = "TENNIS_OWN_HALF_NET_DEPTH_M"
OWN_HALF_SOURCES = ("fitted_bounce", "event_bounce_on_hitter_half", "extrapolated")
OWN_HALF_MIN_START_Z, OWN_HALF_MAX_START_Z, OWN_HALF_MIN_SPEED = 0.3, 3.5, 5.0


def own_half_depth_m() -> float | None:
    """The switch's depth (m), or None when off (unset, empty or ``off``)."""
    import os

    value = os.environ.get(OWN_HALF_SWITCH, "").strip().lower()
    if value in ("", "off"):
        return None
    depth = float(value)
    if not math.isfinite(depth) or depth <= 0:
        raise ValueError(
            f"{OWN_HALF_SWITCH} must be a positive depth in metres or off, got {value!r}"
        )
    return depth


def _launch_speed(flight: dict) -> float | None:
    pos = np.asarray(flight.get("positions_m") or [], float)
    if pos.ndim != 2 or len(pos) < 3:
        return None
    v = (-3 * pos[0] + 4 * pos[1] - pos[2]) * SAMPLE_HZ / 2.0
    return float(np.linalg.norm(v)) if np.all(np.isfinite(v)) else None


def own_half_abstain(rec: dict | None, attempt: dict, depth_m: float) -> dict | None:
    """``rec`` with a deep own-half "net" call turned into ``none`` (``own_half_deep``); else ``rec``.

    The final flight is flagged ``start_not_contact`` when its start is not contact-plausible (start height outside
    0.3-3.5 m or launch speed under 5 m/s). Player proximity is not checked (no player positions in the record)."""
    if not rec or rec.get("call") != "net" or rec.get("call_source") not in OWN_HALF_SOURCES:
        return rec
    xy = rec.get("landing_xy_m")
    if not xy or abs(float(xy[1]) - NET_Y) < depth_m:
        return rec
    flags = []
    start = rec.get("final_start_frame")
    pool = list(attempt.get("accepted_flights") or []) + list(
        attempt.get("best_effort_flights") or []
    )
    final = next((f for f in pool if start is not None and f.get("start_xyz_m")
                  and abs(float(f["start_frame"]) - float(start)) < 0.5), None)  # fmt: skip
    if final is not None:
        z, speed = float(final["start_xyz_m"][2]), _launch_speed(final)
        if not OWN_HALF_MIN_START_Z <= z <= OWN_HALF_MAX_START_Z or (
            speed is not None and speed < OWN_HALF_MIN_SPEED
        ):
            flags.append("start_not_contact")
    return {**rec, "call": "none", "call_source": "own_half_deep", "hitter_wins": None, "close_call": False,
            "record_call": rec["call"], "record_call_source": rec["call_source"],
            "own_half_depth_m": round(abs(float(xy[1]) - NET_Y), 3), "flags": flags}  # fmt: skip


# ----------------------------------------------------------------------------- ending repairs
# Default-off (ending-repair-20261120; cv/experiments/ending_repair/REPORT.md). Both rewrite only the ending record
# (post-processing); no flight changes.


def _env_float(name: str) -> float | None:
    import os

    value = os.environ.get(name, "").strip().lower()
    if value in ("", "off", "0"):
        return None
    out = float(value)
    if not math.isfinite(out) or out <= 0:
        raise ValueError(f"{name} must be a positive number or off, got {value!r}")
    return out


def _flight_at(attempt: dict, start_frame) -> dict | None:
    if start_frame is None:
        return None
    pool = list(attempt.get("accepted_flights") or []) + list(
        attempt.get("best_effort_flights") or []
    )
    return next((f for f in pool if f.get("start_xyz_m") is not None and not f.get("after_point_end")
                 and abs(float(f["start_frame"]) - float(start_frame)) < 0.5), None)  # fmt: skip


def _flight_pool(attempt: dict) -> list[dict]:
    pool, seen = [], set()
    for f in list(attempt.get("accepted_flights") or []) + list(
        attempt.get("best_effort_flights") or []
    ):
        if f.get("start_xyz_m") is None or f.get("after_point_end"):
            continue
        k = round(float(f["start_frame"]), 1)
        if k not in seen:
            seen.add(k)
            pool.append(f)
    return sorted(pool, key=lambda f: float(f["start_frame"]))


def _bounce_frame(flight: dict, bounce) -> float | None:
    """Native frame of a fitted bounce, from its nearest published path sample."""
    pos = np.asarray(flight.get("positions_m") or [], float)
    if pos.ndim != 2 or len(pos) < 2:
        return None
    i = int(np.argmin(np.abs(pos[:, 1] - float(bounce[1])) + np.abs(pos[:, 2] - float(bounce[2]))))
    span = float(flight["end_frame"]) - float(flight["start_frame"])
    return float(flight["start_frame"]) + span * i / (len(pos) - 1)


#: Arm N (``TENNIS_ENDING_NET_BAND_M=<m>``): an in/out first bounce within the band past the net plane is
#: decoded from a netted ball far more often than from a real short landing (development census: event
#: ``in`` landings < 0.5 m agree with the score 4% of the time). With net evidence and no crossing evidence the
#: call becomes ``net`` (the hitter loses); otherwise ``none``.
NET_BAND_SWITCH = "TENNIS_ENDING_NET_BAND_M"
NET_BAND_SOURCES = (
    "event_unreturned",
    "event_second_bounce",
    "event_out_bounce",
    "fitted_bounce",
    "extrapolated",
)
NET_BAND_NET_P = 0.3  # net_hit proposal: emitted, or abstained with at least this class probability
NET_BAND_AFTER_FRAMES = 15.0  # net_hit proposals counted up to this many frames after the bounce
NET_BAND_CROSS_M = (
    1.5  # a later located bounce on the receiver half this far from the net: the ball crossed
)
NET_BAND_CLEAR_M = 0.3  # a fitted path clearing the tape by this much: the ball crossed


#: Largest supported band: the dev 0.5-0.75 m ring is only 0.75 after the repair and 0.75-1.0 m is 0.55
#: (cv/experiments/ending_repair/REPORT.md). A value above it, e.g. ``1`` read as "on", is refused, not widened.
NET_BAND_MAX_M = 0.75


def net_band_m() -> float | None:
    """Arm N band (m), or None when off (unset, empty, ``off`` or ``0``). Values above ``NET_BAND_MAX_M`` raise."""
    band = _env_float(NET_BAND_SWITCH)
    if band is not None and band > NET_BAND_MAX_M:
        raise ValueError(
            f"{NET_BAND_SWITCH} is a band in metres (frozen 0.5); {band} exceeds the supported "
            f"{NET_BAND_MAX_M} m. It is not an on/off switch."
        )
    return band


def net_band_evidence(rec: dict, attempt: dict, rows: list[dict]) -> dict:
    """Net / crossing evidence around the ending's first bounce (``rows``: ``event_rows`` of the attempt clip)."""
    xy = rec["landing_xy_m"]
    land_near = float(xy[1]) < NET_Y
    start = float(rec.get("final_start_frame") or 0.0)
    flight, bframe = None, rec.get("bounce_frame")
    if rec.get("source") != "event":
        flight = _flight_at(attempt, rec.get("final_start_frame"))
        bounces = (flight or {}).get("bounces_xyz_m") or []
        bframe = _bounce_frame(flight, bounces[0]) if bounces else None
    hi = (
        float(bframe) if bframe is not None else float((flight or {}).get("end_frame") or start)
    ) + NET_BAND_AFTER_FRAMES
    # Later evidence counts only up to the next contact: past it it belongs to another shot (advisory 11-21).
    stop = float("inf")
    if bframe is not None:
        stop = min((r["frame"] for r in rows if r["type"] == "contact" and r["frame"] > float(bframe) + 0.5
                    and not (r["abstain"] and (r["p"] or 0.0) < EVENT_MIN_PROBABILITY)), default=stop)  # fmt: skip
    nets = [r for r in rows if r["type"] == "net_hit" and start - 1.0 <= r["frame"] <= hi and r["frame"] < stop
            and (not r["abstain"] or (r["p"] or 0.0) >= NET_BAND_NET_P)]  # fmt: skip
    back = cross = False
    if bframe is not None:
        for r in rows:
            if r["type"] != "bounce" or not r["xy"] or not float(bframe) + 0.5 < r["frame"] < stop:
                continue
            if r["abstain"] and (r["p"] or 0.0) < EVENT_MIN_PROBABILITY:
                continue
            y = float(r["xy"][1])
            if (y < NET_Y) != land_near:
                back = True
            elif abs(y - NET_Y) >= NET_BAND_CROSS_M:
                cross = True
    clear = None
    if flight is not None:
        pos = np.asarray(flight.get("positions_m") or [], float)
        if pos.ndim == 2 and len(pos) >= 2:
            _, clear = _net_crossing(pos[pos[:, 2] > BALL_R_M + 1e-6])
    net = bool(nets) or back or int((flight or {}).get("net_hits") or 0) > 0
    crossed = cross or (clear is not None and clear >= NET_BAND_CLEAR_M)
    return {"net_proposals": len(nets), "falls_back": back, "later_cross": cross,
            "tape_clearance_m": None if clear is None else round(float(clear), 3), "net": net, "crossed": crossed}  # fmt: skip


def net_band_repair(
    rec: dict | None, attempt: dict, rows: list[dict], band_m: float
) -> dict | None:
    """``rec`` with an in/out first bounce within ``band_m`` past the net turned into ``net`` (net evidence, no
    crossing evidence) or ``none`` (``net_band_unresolved``); any other record unchanged."""
    if (
        not rec
        or rec.get("call") not in ("in", "out")
        or rec.get("call_source") not in NET_BAND_SOURCES
    ):
        return rec
    xy = rec.get("landing_xy_m")
    if not xy or abs(float(xy[1]) - NET_Y) >= band_m:
        return rec
    ev = net_band_evidence(rec, attempt, rows)
    call = "net" if ev["net"] and not ev["crossed"] else "none"
    return {**rec, "call": call, "call_source": "net_band" if call == "net" else "net_band_unresolved",
            "hitter_wins": False if call == "net" else None, "line_margin_m": None, "close_call": False,
            "dead_offset_s": None, "record_call": rec["call"], "record_call_source": rec["call_source"], "net_band": ev}  # fmt: skip


#: Arm C (``TENNIS_ENDING_CONTINUATION_MERGE=1``): a final flight whose first bounce lies on its own start half,
#: farther from the net than its start, is no stroke. When the incoming flight runs continuously into it (frame and
#: space gap, no reversal of the ball's direction along the court) and no emitted contact sits at its start, the two
#: are one shot: the previous hitter keeps it and the ending is read from the merged bounces. Otherwise ``none``.
CONTINUATION_SWITCH = "TENNIS_ENDING_CONTINUATION_MERGE"
CONT_MIN_BOUNCE_DEPTH_M = 2.0  # own-half bounces nearer the net are consistent with a netted ball
CONT_MAX_FRAME_GAP = 1.5
CONT_MAX_GAP_M = 0.5
CONT_CONTACT_FRAMES = 4.0


#: ``v2`` (REOPEN, advisory 2026-11-20 06:30): v1 with the join gap loosened to ``CONT_V2_MAX_GAP_M`` (dev sweep:
#: the 0.5-1.0 m joins agree 0.98 after; frame gaps are 0 or > 3 frames, so the frame gate is unchanged) plus
#: ``event_continuation_merge`` for event-source own-half nets. Whether v2 is supported: ending_repair/REPORT.md.
CONT_V2_MAX_GAP_M = 1.0
CONTINUATION_VERSIONS = {
    "": None,
    "0": None,
    "off": None,
    "1": "v1",
    "on": "v1",
    "v1": "v1",
    "v2": "v2",
}


def continuation_version() -> str | None:
    """None (off), ``v1`` (``1``/``on``, the frozen rule) or ``v2``."""
    import os

    value = os.environ.get(CONTINUATION_SWITCH, "").strip().lower()
    if value not in CONTINUATION_VERSIONS:
        raise ValueError(f"{CONTINUATION_SWITCH} must be 1/on/v1, v2 or 0/off, got {value!r}")
    return CONTINUATION_VERSIONS[value]


def continuation_merge_on() -> bool:
    return continuation_version() is not None


def _velocity(pos: np.ndarray, end: bool) -> np.ndarray | None:
    if pos.ndim != 2 or len(pos) < 3:
        return None
    if end:
        v = (3 * pos[-1] - 4 * pos[-2] + pos[-3]) * SAMPLE_HZ / 2.0
    else:
        v = (-3 * pos[0] + 4 * pos[1] - pos[2]) * SAMPLE_HZ / 2.0
    return v if np.all(np.isfinite(v)) else None


def continuation_check(
    attempt: dict, final: dict, rows: list[dict], max_gap_m: float = CONT_MAX_GAP_M
) -> dict:
    """Is ``final`` the uninterrupted continuation of the flight before it?"""
    start = float(final["start_frame"])
    before = [f for f in _flight_pool(attempt) if float(f["start_frame"]) < start - 0.5]
    if not before:
        return {"ok": False, "why": "no_previous_flight"}
    prev = before[-1]
    s = np.asarray(final["start_xyz_m"], float)
    pp, fp = (
        np.asarray(prev.get("positions_m") or [], float),
        np.asarray(final.get("positions_m") or [], float),
    )
    end = np.asarray(prev.get("end_xyz_m") or (pp[-1] if len(pp) else [np.nan] * 3), float)
    vin, vout = _velocity(pp, True), _velocity(fp, False)
    out = {"prev": prev, "frame_gap": round(start - float(prev["end_frame"]), 2),
           "gap_m": round(float(np.linalg.norm(end - s)), 3) if np.all(np.isfinite(end)) else None,
           "opposite": (float(prev["start_xyz_m"][1]) < NET_Y) != (float(s[1]) < NET_Y),
           "reversed": None if vin is None or vout is None else bool(vin[1] * vout[1] < 0),
           "contacts": sum(1 for r in rows if r["type"] == "contact" and not r["abstain"]
                           and abs(r["frame"] - start) <= CONT_CONTACT_FRAMES)}  # fmt: skip
    why = None
    if not out["opposite"]:
        why = "previous_same_half"
    elif (
        abs(out["frame_gap"]) > CONT_MAX_FRAME_GAP
        or out["gap_m"] is None
        or out["gap_m"] > max_gap_m
    ):
        why = "not_continuous"
    elif out["reversed"] is not False:
        why = "reversed" if out["reversed"] else "no_velocity"
    elif out["contacts"]:
        why = "contact_at_start"
    return {**out, "ok": why is None, "why": why}


def merged_call(prev: dict, final: dict) -> tuple[str, str, list[float] | None]:
    """(call, reason, landing) of ``prev`` continued by ``final`` (prev hitter keeps the shot)."""
    serve = prev.get("role") == "serve"
    pstart = prev["start_xyz_m"]
    bounces = list(prev.get("bounces_xyz_m") or []) + list(final.get("bounces_xyz_m") or [])
    if not bounces:
        return "none", "no_bounce", None
    b1 = bounces[0]
    call = classify_landing(b1, pstart, serve)
    reason = "first_bounce"
    if call == "in":
        recv_near = float(pstart[1]) >= NET_Y
        reason = (
            "second_bounce"
            if any((float(b[1]) < NET_Y) == recv_near for b in bounces[1:])
            else "unreturned"
        )
    return call, reason, [float(b1[0]), float(b1[1])]


def _pool_tier(attempt: dict, flight: dict) -> str | None:
    """``final_tier`` of a flight taken from ``_flight_pool`` (as ``infer`` would label it)."""
    frame = float(flight["start_frame"])
    if any(abs(float(f["start_frame"]) - frame) < 0.5 for f in validated_flights(attempt)):
        return "validated"
    return flight.get("tier")


def continuation_merge(
    rec: dict | None, attempt: dict, rows: list[dict], max_gap_m: float = CONT_MAX_GAP_M
) -> dict | None:
    """``rec`` with a travel-away final flight merged onto the previous one (or abstained); else ``rec``."""
    if not rec or rec.get("source", "record") != "record" or rec.get("call") != "net":
        return rec
    final = _flight_at(attempt, rec.get("final_start_frame"))
    bounces = (final or {}).get("bounces_xyz_m") or []
    if final is None or not bounces:
        return rec
    sy, by = float(final["start_xyz_m"][1]), float(bounces[0][1])
    if (
        (sy < NET_Y) != (by < NET_Y)
        or abs(by - NET_Y) <= abs(sy - NET_Y)
        or abs(by - NET_Y) < CONT_MIN_BOUNCE_DEPTH_M
    ):
        return rec
    check = continuation_check(attempt, final, rows, max_gap_m)
    base = {**rec, "record_call": rec.get("call"), "record_call_source": rec.get("call_source"),
            "continuation": {k: v for k, v in check.items() if k != "prev"}}  # fmt: skip
    if check["ok"]:
        prev = check["prev"]
        call, reason, xy = merged_call(prev, final)
        if call in ("in", "out"):
            serve = prev.get("role") == "serve"
            margin = line_margin(xy, prev["start_xyz_m"], serve)
            return {**base, "call": call, "call_source": f"continuation_{reason}", "landing_xy_m": xy,
                    "line_margin_m": margin, "close_call": margin < CLOSE_LINE_M,
                    "hitter_side": "near" if float(prev["start_xyz_m"][1]) < NET_Y else "far",
                    "hitter_wins": call == "in", "final_start_frame": float(prev["start_frame"]),
                    "final_tier": _pool_tier(attempt, prev), "extrapolated_s": None, "dead_offset_s": None,
                    "final_role": prev.get("role"), "merged_flight_start_frame": float(final["start_frame"])}  # fmt: skip
        base["continuation"]["why"] = f"merged_{call}"
    return {**base, "call": "none", "call_source": "continuation_unverified", "hitter_wins": None,
            "close_call": False, "line_margin_m": None, "dead_offset_s": None}  # fmt: skip


#: Event-source own-half nets (v2): the deciding contact's own ground projection is the start. The event decoder has
#: no fitted path of its own, so the ball's continuity through that contact must come from the attempt's fitted
#: flights: one flight running through the contact frame (``spans``), or a flight starting at it that joins the one
#: before it like ``continuation_check`` (``joined``). Without either the call abstains.
EVENT_CONT_SOURCE = "event_bounce_on_hitter_half"


def event_continuity(attempt: dict, frame: float, rows: list[dict], max_gap_m: float) -> dict:
    """Fitted evidence that the ball ran on through ``frame`` (an event contact) without a stroke."""
    pool = _flight_pool(attempt)
    w = CONT_CONTACT_FRAMES
    if any(
        float(f["start_frame"]) <= frame - w and float(f["end_frame"]) >= frame + w for f in pool
    ):
        return {"ok": True, "kind": "spans"}
    at = [f for f in pool if abs(float(f["start_frame"]) - frame) <= w]
    if not at:
        return {"ok": False, "kind": "no_fitted_flight"}
    check = continuation_check(
        attempt, at[0], [r for r in rows if r["type"] != "contact"], max_gap_m
    )
    return {"ok": bool(check["ok"]), "kind": "joined" if check["ok"] else f"join_{check['why']}",
            **{k: check.get(k) for k in ("frame_gap", "gap_m", "reversed")}}  # fmt: skip


def event_continuation_merge(
    rec: dict | None,
    attempt: dict,
    rows: list[dict],
    *,
    serve: dict | None = None,
    max_gap_m: float = CONT_V2_MAX_GAP_M,
    abstain: bool = True,
) -> dict | None:
    """Arm C for an event-source own-half ``net``: when the deciding contact lies on the bounce's half, nearer the
    net than the bounce (>= ``CONT_MIN_BOUNCE_DEPTH_M`` deep), and the fitted flights show the ball continuous
    through it, the contact is dropped and ``event_ending`` decides again (the previous contact keeps the shot);
    otherwise ``none`` (``abstain``) or the record unchanged (``abstain=False``, the v2 switch: on development the
    unverified units' published calls agree with the score 0.65 of the time and hold strict decided endings). Records
    outside that scope (including a contact without a ground projection) are unchanged."""
    if (
        not rec
        or rec.get("source") != "event"
        or rec.get("call") != "net"
        or rec.get("call_source") != EVENT_CONT_SOURCE
    ):
        return rec
    frame = float(rec["final_start_frame"])
    contact = next(
        (r for r in rows if r["type"] == "contact" and abs(r["frame"] - frame) < 0.01), None
    )
    xy = rec.get("landing_xy_m")
    if contact is None or not contact["xy"] or not xy:
        return rec
    sy, by = float(contact["xy"][1]), float(xy[1])
    if (
        (sy < NET_Y) != (by < NET_Y)
        or abs(by - NET_Y) <= abs(sy - NET_Y)
        or abs(by - NET_Y) < CONT_MIN_BOUNCE_DEPTH_M
    ):
        return rec
    ev = event_continuity(attempt, frame, rows, max_gap_m)
    base = {**rec, "record_call": rec.get("call"), "record_call_source": rec.get("call_source"),
            "continuation": {**ev, "contact_abstained": bool(contact["abstain"])}}  # fmt: skip
    if ev["ok"]:
        merged = event_ending([r for r in rows if r is not contact], serve=serve)
        if (
            merged is not None
            and merged["contact_frame"] < frame
            and merged["call"] in ("in", "out")
        ):
            # The removed contact's role must not survive the merge.
            if "contact_role" not in merged:
                base.pop("contact_role", None)
            return {**base, "call": merged["call"], "call_source": f"event_continuation_{merged['reason']}",
                    "landing_xy_m": merged["landing_xy_m"], "line_margin_m": merged["line_margin_m"],
                    "close_call": bool(merged["line_margin_m"] is not None and merged["line_margin_m"] < CLOSE_LINE_M),
                    "hitter_side": merged["hitter_side"], "hitter_wins": merged["call"] == "in",
                    "final_start_frame": merged["contact_frame"], "bounce_frame": merged["bounce_frame"],
                    "dead_offset_s": None, "abstained_used": merged["abstained_used"],
                    **({"contact_role": merged["contact_role"]} if "contact_role" in merged else {}),
                    "merged_contact_frame": frame}  # fmt: skip
        base["continuation"]["why"] = "merged_" + ("none" if merged is None else
                                                   "later" if merged["contact_frame"] >= frame else merged["call"])  # fmt: skip
    if not abstain:
        return rec
    return {**base, "call": "none", "call_source": "continuation_unverified", "hitter_wins": None,
            "close_call": False, "line_margin_m": None, "dead_offset_s": None}  # fmt: skip


#: Early-ending arm (``TENNIS_ENDING_EARLY_OUT``, REOPEN 2, advisory 2026-11-22 06:30): a close ``out`` call can end
#: live play one shot early when the ball was in and the receiver returned it. When an accepted, supported flight
#: struck from the receiver's half follows the ending and crosses the net, the ending is either withdrawn
#: (``abstain``: call ``none``) or re-taken from that flight's own first bounce (``retake``; no landing: ``none``).
#: A missing later flight is no evidence that play stopped. Development evidence: ending_repair/REPORT.md "REOPEN 2".
EARLY_SWITCH = "TENNIS_ENDING_EARLY_OUT"
EARLY_MODES = {"": None, "0": None, "off": None, "abstain": "abstain", "retake": "retake"}
EARLY_MAX_MARGIN_M = 1.0  # close out: line margin below this
EARLY_AFTER_FRAMES = (
    1.0  # a later flight starts no earlier than this many frames before the ending's end
)
EARLY_MAX_CHAIN = 3


def early_out_mode() -> str | None:
    """None (off), ``abstain`` or ``retake``."""
    import os

    value = os.environ.get(EARLY_SWITCH, "").strip().lower()
    if value not in EARLY_MODES:
        raise ValueError(f"{EARLY_SWITCH} must be abstain, retake or 0/off, got {value!r}")
    return EARLY_MODES[value]


def _supported_later(
    attempt: dict, after_frame: float, exclude_start: float | None, hitter_near: bool
):
    """(first accepted flight starting at/after ``after_frame``, why it does not qualify or None)."""
    later = sorted(
        (f for f in attempt.get("accepted_flights") or [] if f.get("start_xyz_m") is not None
         and f.get("confirmed") is not False and float(f["start_frame"]) >= after_frame - EARLY_AFTER_FRAMES
         and (exclude_start is None or abs(float(f["start_frame"]) - exclude_start) > 0.5)),
        key=lambda f: float(f["start_frame"]),
    )  # fmt: skip
    if not later:
        return None, "no_later_flight"
    f = later[0]
    start_near = float(f["start_xyz_m"][1]) < NET_Y
    if start_near == hitter_near:
        return f, "later_from_hitter_half"
    if (f.get("flight_support") or {}).get("supported") is not True or (
        f.get("validation") or {}
    ).get("ok") is False:
        return f, "later_unsupported"
    bounces = f.get("bounces_xyz_m") or []
    end = bounces[0] if bounces else f.get("end_xyz_m")
    if end is None or (float(end[1]) < NET_Y) == start_near:
        return f, "later_not_crossing"
    return f, None


def early_out_repair(
    rec: dict | None, attempt: dict, mode: str, max_margin_m: float = EARLY_MAX_MARGIN_M
) -> dict | None:
    """``rec`` with a close ``out`` followed by a supported net-crossing return withdrawn (``abstain``) or re-taken
    from the return's own landing (``retake``); any other record unchanged."""
    margin = (rec or {}).get("line_margin_m")
    if not rec or rec.get("call") != "out" or margin is None or float(margin) >= max_margin_m:
        return rec
    if rec.get("hitter_side") not in ("near", "far"):
        return rec
    anchor = rec.get("bounce_frame") if rec.get("source") == "event" else rec.get("final_end_frame")
    if anchor is None:
        return rec
    exclude = None if rec.get("source") == "event" else rec.get("final_start_frame")
    later, why = _supported_later(attempt, float(anchor), exclude, rec["hitter_side"] == "near")
    if why is not None:
        return rec
    chain = []
    call = source = xy = None
    f = later
    while f is not None and len(chain) < EARLY_MAX_CHAIN:
        chain.append(float(f["start_frame"]))
        call, source, xy, _ = flight_call(f, use_extrapolation=False)
        if call != "in":
            break
        nxt, why = _supported_later(attempt, float(f["end_frame"]), float(f["start_frame"]),
                                    float(f["start_xyz_m"][1]) < NET_Y)  # fmt: skip
        if why is not None:
            break
        f = nxt
    evidence = {
        "mode": mode,
        "later_start_frames": chain,
        "retake_call": call,
        "retake_source": source,
    }
    base = {**rec, "record_call": rec["call"], "record_call_source": rec.get("call_source"), "early_out": evidence,
            "close_call": False, "dead_offset_s": None, "extrapolated_s": None, "rally_continues": True}  # fmt: skip
    if mode == "retake" and call in ("in", "out", "net"):
        serve = f.get("role") == "serve"
        m = None if call == "net" or xy is None else line_margin(xy, f["start_xyz_m"], serve)
        stale = ("bounce_frame", "contact_role", "abstained_used", "serve_evidence")
        base = {k: v for k, v in base.items() if k not in stale}
        return {**base, "call": call, "call_source": f"early_out_{source}", "landing_xy_m": xy,
                "line_margin_m": m, "close_call": bool(m is not None and m < CLOSE_LINE_M),
                "hitter_side": "near" if float(f["start_xyz_m"][1]) < NET_Y else "far", "hitter_wins": call == "in",
                "final_start_frame": float(f["start_frame"]), "final_end_frame": float(f["end_frame"]),
                "final_tier": "validated", "final_role": f.get("role"), "source": "record"}  # fmt: skip
    return {
        **base,
        "call": "none",
        "call_source": "early_out_unresolved",
        "hitter_wins": None,
        "line_margin_m": None,
    }


def repair(
    rec: dict | None,
    attempt: dict,
    rows: list[dict],
    *,
    band_m: float | None,
    merge: bool | str | None,
    serve: dict | None = None,
    early: str | None = None,
) -> dict | None:
    """The repairs in order (Arm C first: it can move the final shot; Arm N then reads the record; the early-ending
    arm last). ``merge``: falsy (off), True/``v1`` or ``v2`` (``continuation_version``); ``early``: None,
    ``abstain`` or ``retake`` (``early_out_mode``)."""
    if merge == "v2":
        rec = continuation_merge(rec, attempt, rows, CONT_V2_MAX_GAP_M)
        rec = event_continuation_merge(rec, attempt, rows, serve=serve, abstain=False)
    elif merge:
        rec = continuation_merge(rec, attempt, rows)
    if band_m is not None:
        rec = net_band_repair(rec, attempt, rows, band_m)
    if early:
        rec = early_out_repair(rec, attempt, early)
    return rec


def annotate(rows: list[dict], emissions: list[dict], switch: str) -> dict[str, int]:
    """Attach ``ending`` to every assembled attempt row (post-processing; no flight changes)."""
    tally: dict[str, int] = {}
    fps = emission_fps(emissions) if switch == "events_serve" else None
    depth = own_half_depth_m()
    band, merge, early = net_band_m(), continuation_version(), early_out_mode()
    for row in rows:
        serve = None
        if switch == "events":
            rec = infer_with_events(row, emissions)
        elif switch == "events_serve":
            serve = serve_evidence(row, fps)
            rec = infer_with_events(row, emissions, serve=serve)
        else:
            rec = infer(row, best_effort_final=True, dead_ball_veto=True)
            rec = None if rec is None else {**rec, "source": "record"}
        if band is not None or merge or early:
            rec = repair(
                rec,
                row,
                event_rows(emissions, row["clip"]),
                band_m=band,
                merge=merge,
                serve=serve,
                early=early,
            )
        if depth is not None:
            rec = own_half_abstain(rec, row, depth)
        row["ending"] = rec
        key = "none" if rec is None else f"{rec['source']}:{rec['call']}"
        tally[key] = tally.get(key, 0) + 1
    return tally


def document_block(switch: str, tally: dict[str, int]) -> dict:
    return {
        "point_ending": {
            "schema": SCHEMA,
            "switch": switch,
            "event_min_probability": EVENT_MIN_PROBABILITY,
            "event_later_frames": EVENT_LATER_FRAMES,
            "own_half_net_depth_m": own_half_depth_m(),
            "net_band_m": net_band_m(),
            "continuation_merge": continuation_version(),
            "early_out": early_out_mode(),
            "tally": dict(sorted(tally.items())),
            "note": "Per-attempt ``ending``: final shot, in/out/net call and hitter side from the "
            "fitted flights (record) or, in events mode, from the event decoder's first decisive "
            "bounce on the ground plane where the record has no call or missed the final shot. "
            "Post-processing only; flights are unchanged.",
        }
    }


def reannotate_result(out) -> dict[str, int] | None:
    """``events_serve`` endings again once ``MATCH_RESULT`` carries player identity.

    ``assemble`` writes the endings before the portal step names the players, so every serve
    contact there lacks its server and decides nothing; the portal step calls this right after
    ``player_names`` stamps the identity. Returns the new tally, or None when not applicable."""
    import json
    from pathlib import Path

    out = Path(out)
    result_path = out / "MATCH_RESULT.json"
    emissions_path = out / "upstream" / "event_emissions.json"
    if mode() != "events_serve" or not result_path.is_file() or not emissions_path.is_file():
        return None
    result = json.loads(result_path.read_text())
    tally = annotate(
        result.get("attempts") or [], json.loads(emissions_path.read_text()), "events_serve"
    )
    result.update(document_block("events_serve", tally))
    result_path.write_text(json.dumps(result, indent=1) + "\n")
    return tally
