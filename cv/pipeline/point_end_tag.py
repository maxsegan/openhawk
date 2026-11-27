"""Post-processing tag for accepted flights fitted after the point is over.

A player knocking back a fault serve or a let is a real ball flight, and S6 may fit
and accept it. For the point-winner consumer it is a no-op, so fitting and planning
are unchanged: this only marks each emitted flight ``after_point_end`` with the
automatic call that decided it, and consumers drop or keep it.

The call reads only what the fit itself read (its automatic event rows) and the
fitted flights, never an evaluation label. The first call in time wins:

- ``net_serve`` / ``serve_long`` / ``serve_wide``: the serve's own landing row, read
  on the court camera (see ``dead_serve_call``).
- ``fitted_serve_fault``: the accepted serve flight's first fitted bounce lies
  outside the receiver's service box by more than ``FITTED_SERVE_FAULT_M``.

A serve call is dropped when the fitted flight from that contact starts below
``SERVE_MIN_HEIGHT_M``: it is a groundstroke, not a serve.
- ``out_bounce``: the first supported bounce outside the singles court by more than
  the shared out-bounce margin (``s6_contact_components.out_bounce_call``).
  With ``TENNIS_ENDING_OUT_AGREEMENT=on`` (or a plan prepared under it) a court-reading
  call is dropped when an accepted flight's fitted bounce at that frame contradicts it:
  more than ``OUT_AGREEMENT_TOLERANCE_M`` from the raw reading and inside the singles
  court. No fitted bounce at the call leaves it standing (``unmeasured``).

Every flight starting after the call is tagged, up to a contact that follows
``RESTART_S`` without any supported row (the next serve). The call and the serve
flight themselves stay untagged.

With ``TENNIS_POINT_END_RALLY_VETO=last_attempt`` (fit-integrity lane, 2026-10-24) a serve-type
call tags nothing when the attempt is the last serve attempt of its ledger point (no later
attempt ``pt`` shares its ``point_index``: no second serve followed, so the serve was played) and
at least ``LAST_ATTEMPT_MIN_TAGGED`` flights would be tagged (a lone knock-back after a double
fault stays tagged); the call is kept with ``vetoed: "last_serve_attempt"``. On 17 development
Hawk-Eye matches every flight hidden behind a serve called on a serve Hawk-Eye has in (345) sat
on such an attempt; held back (13 dryrun4 matches, scored once) the veto re-admitted 231 of 252
such flights and 4 knock-back flights, and re-admitted flights matched Hawk-Eye strikes at 77.8%
against 77.7% for ordinary flights (``cv/experiments/fit_integrity/REPORT.md``). The caller
supplies ``last_in_point`` (``last_serve_attempts``); without it nothing is vetoed.

With ``TENNIS_POINT_END_RALLY_VETO=on`` (default off) a serve-type call (the four
serve calls above) tags nothing when the first two flights it would tag start at
opposite ends of the court: a rally follows, not a single knock-back. On the
Hawk-Eye overlap development matches (point-endings lane, 2026-10-24) such flights
matched real Hawk-Eye strikes at 80.5%, the rate of ordinary validated flights
(82.3%); the call itself is kept with ``vetoed: "rally_follows"``. Development evidence, 2026-09-28:
``cv/experiments/dead_ball/FINAL_REPORT_dead_ball.md``.
"""

from __future__ import annotations

import math
import os

from cv.pipeline import s6_contact_components as components
from cv.pipeline import s6_first_contact_role as role

SCHEMA = "point_end_tag_v1"
#: A serve lands within this of its contact; a groundstroke takes longer.
SERVE_WINDOW_S = 0.7
#: Serve landing rows on the far half read far more coarsely: good far-half serves
#: read 0.3 m and 0.8 m long in the 2026-09-28 census.
SERVE_FAULT_MARGIN_NEAR_M = 0.25
SERVE_FAULT_MARGIN_FAR_M = 1.0
#: Fitted serve landings of real rallies reach 0.55 m outside the box on the
#: opened panels; the one fitted fault knock-back read 0.87 m.
FITTED_SERVE_FAULT_M = 0.6
#: A fitted flight starting lower is not a serve, whatever its role: the first flight
#: of an attempt that starts mid-rally is named ``serve`` too (Paul-Vukic product
#: run: 0.1-0.7 m). Opened-panel serves start at 2.06 m and up except two.
SERVE_MIN_HEIGHT_M = 2.0
RESTART_S = 4.0
#: A fitted bounce within this of the raw out reading agrees with it (the 0.75 m call
#: margin plus about one fitted witness sigma). d000 disagreed by 6.0 m.
OUT_AGREEMENT_TOLERANCE_M = 1.0
#: A fitted bounce belongs to the call when its supplied event frame is this close.
OUT_AGREEMENT_FRAMES = 1.5

RALLY_VETO_ENV = "TENNIS_POINT_END_RALLY_VETO"
VETO_MODES = ("off", "on", "last_attempt")
#: The last-attempt veto needs at least this many flights after the call (a rally, not a lone
#: knock-back after a double fault).
LAST_ATTEMPT_MIN_TAGGED = 2
SERVE_CALLS = ("net_serve", "serve_long", "serve_wide", "fitted_serve_fault")

_NET_Y_M = 0.5 * components._COURT_LENGTH_M
_CENTRE_X_M = 0.5 * components._COURT_WIDTH_M


def _fps(events: list[dict]) -> float | None:
    for event in events:
        for holder in (event, role.source_record(event)):
            location = holder.get("automatic_location") or holder.get("location")
            if isinstance(location, dict) and location.get("fps"):
                return float(location["fps"])
    return None


def _context(result: dict) -> dict | None:
    from cv.pipeline import s6_lean_receipts

    return s6_lean_receipts.evaluation_context(result)


def result_events(result: dict) -> list[dict]:
    """The event rows one S6 result was fitted on, in frame order."""
    plan = result.get("source_plan") or {}
    events = plan.get("original_events")
    if events is None:
        events = ((_context(result) or {}).get("attempt") or {}).get("events")
    return sorted(events or [], key=lambda row: float(row["frame"]))


def _box_out(xy: tuple[float, float], serve_y: float) -> float | None:
    """Distance outside the receiver's service box, or None on the server's half."""
    x, y = xy
    if (serve_y < _NET_Y_M) == (y < _NET_Y_M):
        return None
    long = abs(y - _NET_Y_M) - components._SERVICE_DEPTH_M
    wide = abs(x - _CENTRE_X_M) - components._SINGLES_HALF_WIDTH_M
    return max(long, wide)


def dead_serve_call(events: list[dict], fps: float | None = None) -> dict | None:
    """The serve's landing row when the serve is already dead, as a receipt, else None.

    The serve is the first supported contact; its landing is the first supported
    bounce after it, before any other contact and within ``SERVE_WINDOW_S``. A net
    row before the landing calls the serve (let or net fault). Otherwise the
    landing must be on the receiver's half and outside the box by more than the
    half's margin. An unread court position or no frame rate is not judged.
    """
    rows = sorted(events, key=lambda row: float(row["frame"]))
    fps = _fps(rows) or fps
    contacts = [e for e in rows if e.get("event_type") == "contact" and role.supported(e)]
    if not contacts or fps is None:
        return None
    start = float(contacts[0]["frame"])
    horizon = start + SERVE_WINDOW_S * fps
    if len(contacts) > 1:
        horizon = min(horizon, float(contacts[1]["frame"]))
    inside = [
        e
        for e in rows
        if start < float(e["frame"]) < horizon
        and e.get("event_type") in ("bounce", "net_hit")
        and role.supported(e)
    ]
    bounces = [e for e in inside if e["event_type"] == "bounce"]
    if not bounces:
        return None
    landing = bounces[0]
    frame = float(landing["frame"])
    receipt = dict(serve_frame=start, frame=frame)
    nets = [
        float(e["frame"])
        for e in inside
        if e["event_type"] == "net_hit" and float(e["frame"]) < frame
    ]
    if nets:
        return receipt | dict(evidence="net_serve", net_frames=nets)
    server = components._court_metres(contacts[0])
    ground = components._court_metres(landing)
    if server is None or ground is None:
        return None
    out = _box_out(ground, server[1])
    if out is None:
        return None
    near = ground[1] < _NET_Y_M
    margin = SERVE_FAULT_MARGIN_NEAR_M if near else SERVE_FAULT_MARGIN_FAR_M
    if out <= margin:
        return None
    long = abs(ground[1] - _NET_Y_M) - components._SERVICE_DEPTH_M
    return receipt | dict(
        evidence="serve_long" if long >= out else "serve_wide",
        court_xy_m=list(ground),
        out_by_m=out,
        margin_m=margin,
        landing_half="near" if near else "far",
    )


def fitted_serve_call(flights: list[dict]) -> dict | None:
    """The accepted serve flight's fitted landing when it is outside the box."""
    serves = [f for f in flights if f.get("role") == "serve" and f.get("bounces_xyz_m")]
    if not serves:
        return None
    serve = min(serves, key=lambda f: float(f["start_frame"]))
    if serve["start_xyz_m"][2] < SERVE_MIN_HEIGHT_M:
        return None
    landing = serve["bounces_xyz_m"][0]
    out = _box_out((landing[0], landing[1]), serve["start_xyz_m"][1])
    if out is None or out <= FITTED_SERVE_FAULT_M:
        return None
    return dict(
        evidence="fitted_serve_fault",
        serve_frame=float(serve["start_frame"]),
        # Every later flight starts after the serve flight.
        frame=float(serve["start_frame"]),
        court_xy_m=[landing[0], landing[1]],
        out_by_m=out,
        margin_m=FITTED_SERVE_FAULT_M,
    )


def fitted_bounces(result: dict) -> list[dict]:
    """Fitted bounces of the accepted flights of one S6 result: event frame and ground xy."""
    found = []
    for flight in (result.get("verdict") or {}).get("flights") or []:
        if not flight.get("accepted"):
            continue
        for witness in flight.get("bounce_witness") or []:
            xyz = witness.get("modeled_xyz_m") or witness.get("witness_xyz_m")
            frame = witness.get("supplied_frame", witness.get("modeled_frame"))
            if xyz is None or frame is None:
                continue
            found.append(dict(frame=float(frame), xy_m=[float(xyz[0]), float(xyz[1])]))
    return found


def out_call_agreement(call: dict, bounces: list[dict]) -> dict:
    """Whether the fitted bounce at a court-reading out call agrees with the raw reading.

    ``contradicted`` needs a fitted bounce at the call that is both more than
    ``OUT_AGREEMENT_TOLERANCE_M`` from the raw reading and inside the singles court.
    """
    raw = call.get("court_xy_m")
    near = [b for b in bounces if abs(b["frame"] - float(call["frame"])) <= OUT_AGREEMENT_FRAMES]
    if raw is None or not near:
        return dict(status="unmeasured", tolerance_m=OUT_AGREEMENT_TOLERANCE_M)
    fitted = min(near, key=lambda b: abs(b["frame"] - float(call["frame"])))
    x, y = fitted["xy_m"]
    distance = math.hypot(x - raw[0], y - raw[1])
    fitted_out = components.singles_out_by_m(x, y)
    agrees = distance <= OUT_AGREEMENT_TOLERANCE_M or fitted_out > 0
    return dict(
        status="agrees" if agrees else "contradicted",
        fitted_xy_m=[x, y],
        fitted_out_by_m=fitted_out,
        distance_m=distance,
        tolerance_m=OUT_AGREEMENT_TOLERANCE_M,
    )


def point_end_call(
    events: list[dict],
    flights: list[dict],
    fps: float | None = None,
    fitted: list[dict] | None = None,
) -> dict | None:
    """The earliest automatic point-end call of one attempt, or None.

    ``fitted`` (``fitted_bounces``) turns on the out-call agreement check.
    """
    serve = dead_serve_call(events, fps)
    if serve is not None and any(
        abs(float(f["start_frame"]) - serve["serve_frame"]) <= 3
        and f.get("start_xyz_m")
        and f["start_xyz_m"][2] < SERVE_MIN_HEIGHT_M
        for f in flights
    ):
        serve = None  # the fit says the first contact is no serve
    calls = [serve, fitted_serve_call(flights)]
    out = components.out_bounce_call(events)
    if out is not None and fitted is not None and out["evidence"] == "court_reading_out":
        agreement = out_call_agreement(out, fitted)
        out = None if agreement["status"] == "contradicted" else dict(out, agreement=agreement)
    if out is not None:
        calls.append(dict(out, evidence=f"out_bounce:{out['evidence']}"))
    calls = [c for c in calls if c is not None]
    return min(calls, key=lambda c: float(c["frame"])) if calls else None


def _restart_frame(events: list[dict], call: dict, fps: float | None) -> float | None:
    """The first supported contact after ``RESTART_S`` of nothing, after the call."""
    fps = _fps(events) or fps
    if fps is None:
        return None
    previous = float(call["frame"])
    for event in events:
        frame = float(event["frame"])
        if frame <= float(call["frame"]) or not role.supported(event):
            continue
        if event.get("event_type") == "contact" and (frame - previous) / fps >= RESTART_S:
            return frame
        previous = frame
    return None


def veto_mode(environ=None) -> str:
    value = (os.environ if environ is None else environ).get(RALLY_VETO_ENV, "off")
    if value not in VETO_MODES:
        raise ValueError(f"{RALLY_VETO_ENV} must be one of {VETO_MODES}, not {value!r}")
    return value


def rally_veto_mode(environ=None) -> bool:
    return veto_mode(environ) == "on"


def last_serve_attempts(ledgers: list[dict]) -> list[bool]:
    """Per attempt (ledger rows in attempt order): True when no attempt with a higher ledger
    ``pt`` shares its ``point_index`` (the point's last serve attempt; split children of one
    attempt share its row)."""

    def pt(ledger: dict) -> int:
        try:
            return int((ledger or {}).get("pt") or 0)
        except (TypeError, ValueError):
            return 0

    top: dict = {}
    for ledger in ledgers:
        point = (ledger or {}).get("point_index")
        top[point] = max(top.get(point, pt(ledger)), pt(ledger))
    return [pt(ledger) == top[(ledger or {}).get("point_index")] for ledger in ledgers]


def is_serve_call(call: dict | None) -> bool:
    return call is not None and str(call.get("evidence", "")).split(":")[0] in SERVE_CALLS


def _end(flight: dict) -> str | None:
    start = flight.get("start_xyz_m")
    if start is not None:
        return "near" if float(start[1]) < _NET_Y_M else "far"
    side = flight.get("hitter_side")
    return side if side in ("near", "far") else None


def rally_follows(call: dict, tagged: list[dict]) -> bool:
    """A serve-type call followed by flights from both ends: a rally, not a knock-back."""
    if str(call.get("evidence", "")).split(":")[0] not in SERVE_CALLS or len(tagged) < 2:
        return False
    first, second = sorted(tagged, key=lambda f: float(f["start_frame"]))[:2]
    ends = _end(first), _end(second)
    return None not in ends and ends[0] != ends[1]


def tag(
    events: list[dict],
    flights: list[dict],
    fps: float | None = None,
    fitted: list[dict] | None = None,
    rally_veto: bool | None = None,
    last_in_point: bool | None = None,
) -> dict | None:
    """Mark each flight record ``after_point_end`` in place; return the attempt's call.

    ``rally_veto`` overrides the ``on`` mode of the switch; ``last_in_point`` feeds the
    ``last_attempt`` mode (None: unknown, no veto)."""
    call = point_end_call(events, flights, fps, fitted)
    restart = _restart_frame(events, call, fps) if call is not None else None
    after = {
        id(flight): (
            call is not None
            and float(flight["start_frame"]) > float(call["frame"])
            and (restart is None or float(flight["start_frame"]) < restart - 0.5)
        )
        for flight in flights
    }
    vetoed = None
    mode = veto_mode()
    if call is not None and (mode == "on" if rally_veto is None else rally_veto):
        if rally_follows(call, [f for f in flights if after[id(f)]]):
            vetoed = "rally_follows"
    elif (
        mode == "last_attempt"
        and last_in_point
        and is_serve_call(call)
        and sum(bool(v) for v in after.values()) >= LAST_ATTEMPT_MIN_TAGGED
    ):
        vetoed = "last_serve_attempt"
    for flight in flights:
        tagged = bool(after[id(flight)]) and not vetoed
        flight["after_point_end"] = tagged
        flight["point_end_signal"] = call["evidence"] if tagged else None
    if call is not None:
        call = dict(call, schema=SCHEMA, restart_frame=restart)
        if vetoed:
            call["vetoed"] = vetoed
    return call


def tag_result(result: dict, flights: list[dict], last_in_point: bool | None = None) -> dict | None:
    """``tag`` on the event rows of the S6 result the flight records came from."""
    events = result_events(result)
    fps = ((_context(result) or {}).get("attempt") or {}).get("fps")
    plan = result.get("source_plan") or {}
    agreement = plan.get(components.OUT_AGREEMENT_FIELD) or components.out_agreement_mode()
    fitted = fitted_bounces(result) if agreement != components.OUT_AGREEMENT_OFF else None
    return tag(events, flights, fps, fitted, last_in_point=last_in_point)
