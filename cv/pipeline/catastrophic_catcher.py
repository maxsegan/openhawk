"""Catastrophic catcher: cheap label-free checks for grossly wrong flights (post-processing).

Owner (2026-10-24): about 3% of validated flights are catastrophic (an impact over 2 m
off, an invented or missed contact or bounce, a wrong player or origin), and "we can
build a simple post-process scheme to catch a number of these much more cheaply" than
labelling. This module computes, for every emitted flight, a handful of physical
consistency measures from what the pipeline already wrote (the flight records, the
attempt's S6 event rows, contacts, bounces and per-flight diagnostics, and optionally
the automatic 3D player pose), and fires named checks on them. It never reads a label
and never changes a fit.

Switch ``TENNIS_CATASTROPHIC_CATCHER``: ``off`` (default, rollback), ``annotate`` (each
flight gets a ``catastrophic_catcher`` block: measures, fired checks), ``demote``
(annotate, and a flagged validated flight leaves the validated tier with reason
``catastrophic_catcher``). Thresholds were tuned on a develop split of the judged
catastrophic audit and scored once on a sealed split:
``cv/experiments/catastrophic_catcher/REPORT.md``.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Mapping
from pathlib import Path

from cv.pipeline import portal_documents, s6_emitted_states

SCHEMA = "catastrophic_catcher_v1"
SWITCH = "TENNIS_CATASTROPHIC_CATCHER"
MODES = ("off", "annotate", "demote")
NET_Y = 11.885
LENGTH = 23.77
WIDTH = 10.97
SERVE_MIN_HEIGHT_M = 2.0
#: ``positions_m`` hold every 4th sample of the 240 Hz dense path.
SAMPLES_PER_S = 60.0
#: An observed event this many native frames inside a flight's ends is "interior".
INTERIOR_FRAMES = 2.5
#: A fitted bounce with no S6 bounce witness within this many frames is unwitnessed.
WITNESS_FRAMES = 4.0

#: ``pose(side, frame) -> (root_xy, [wrist_xyz, ...]) | None``; side is "near" or "far".
PoseLookup = Callable[
    [str, int], tuple[tuple[float, float], list[tuple[float, float, float]]] | None
]


def _f(value, default=math.nan) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _xyz(value) -> tuple[float, float, float] | None:
    if not value or len(value) < 3:
        return None
    out = tuple(_f(v) for v in value[:3])
    return out if all(math.isfinite(v) for v in out) else None


def _side(y: float) -> str:
    return "near" if y < NET_Y else "far"


def _other(side: str) -> str:
    return "far" if side == "near" else "near"


def _path(flight: dict) -> list[tuple[float, float, float]]:
    path = flight.get("positions_m") or []
    if isinstance(path, str):  # stringified in some exports
        path = json.loads(path)
    return [p for p in (_xyz(q) for q in path) if p is not None]


def _path_frames(flight: dict, n: int, fps: float) -> list[float]:
    frames = flight.get("frames")
    if isinstance(frames, str):
        frames = json.loads(frames)
    if frames and len(frames) == n:
        return [_f(v) for v in frames]
    start = _f(flight["start_frame"])
    return [start + i * fps / SAMPLES_PER_S for i in range(n)]


def _horizontal(v) -> float:
    return math.hypot(_f(v[0]), _f(v[1]))


def _reach(pose: PoseLookup | None, side: str, frame: float, point) -> tuple[float, float]:
    """(nearest-wrist 3D distance, root horizontal distance) of ``side``'s player at
    ``frame`` to ``point``; NaN when the pose has no row."""
    if pose is None or point is None or not math.isfinite(frame):
        return math.nan, math.nan
    row = pose(side, int(round(frame)))
    if row is None:
        return math.nan, math.nan
    root, wrists = row
    wrist = min((math.dist(w, point) for w in wrists), default=math.nan)
    return wrist, math.hypot(root[0] - point[0], root[1] - point[1])


def _per_flight_entries(doc: dict | None, start: float) -> list[dict]:
    """Per-flight verdict rows of the flight starting at ``start`` (one per component
    scene that scored it), accepted rows first."""
    flights = ((doc or {}).get("per_flight") or {}).get("flights") or []
    rows = [f for f in flights if abs(_f(f.get("start_frame")) - start) <= 1.0]
    return sorted(
        rows, key=lambda f: (not f.get("accepted"), abs(_f(f.get("start_frame")) - start))
    )


def flight_measures(
    flight: dict,
    neighbours: tuple[dict | None, dict | None],
    doc: dict | None,
    fps: float,
    pose: PoseLookup | None = None,
) -> dict[str, float]:
    """Physical-consistency measures of one flight record.

    ``neighbours`` are the attempt's previous and next flight records (or None);
    ``doc`` is the attempt's portal-shaped S6 export (``observed_events``,
    ``contacts``, ``bounces``, ``per_flight``); ``pose`` an optional automatic
    player-pose lookup. Every value is a float; NaN when its input is absent.
    """
    prev, nxt = neighbours
    start, end = _f(flight["start_frame"]), _f(flight["end_frame"])
    s, e = _xyz(flight.get("start_xyz_m")), _xyz(flight.get("end_xyz_m"))
    path = _path(flight)
    frames = _path_frames(flight, len(path), fps) if path else []
    bounces = [b for b in (_xyz(q) for q in flight.get("bounces_xyz_m") or []) if b]
    hitter = flight.get("hitter_side") or (_side(s[1]) if s else None)
    m: dict[str, float] = {}
    m["duration_s"] = (end - start) / fps
    m["n_bounces"] = float(len(bounces))
    m["start_z"] = s[2] if s else math.nan
    m["end_z"] = e[2] if e else math.nan
    m["is_serve"] = float(flight.get("role") == "serve")
    m["is_final"] = float(flight.get("role") == "final")
    # --- origin / player -----------------------------------------------------------
    m["start_side_mismatch"] = (
        float(_side(s[1]) != hitter) if s and flight.get("hitter_side") else math.nan
    )
    m["start_wrist_m"], m["start_root_m"] = (
        _reach(pose, hitter, start, s)
        if hitter
        else (
            math.nan,
            math.nan,
        )
    )
    m["start_other_wrist_m"], _ = (
        _reach(pose, _other(hitter), start, s)
        if hitter
        else (
            math.nan,
            math.nan,
        )
    )
    m["start_behind_baseline_m"] = max(-s[1], s[1] - LENGTH) if s else math.nan
    m["start_net_dist_m"] = abs(s[1] - NET_Y) if s else math.nan
    entries = _per_flight_entries(doc, start)
    entry = entries[0] if entries else None
    # The component scene's own S6 verdict rejected a flight the attempt verdict kept.
    m["component_rejected"] = float(not entry.get("accepted")) if entry else math.nan
    m["component_failures"] = float(len(entry.get("failures") or [])) if entry else math.nan
    reach = {
        c.get("end"): _f(c.get("root_to_contact_m")) for c in (entry or {}).get("contacts") or []
    }
    m["s6_start_root_reach_m"] = reach.get("start", math.nan)
    m["s6_end_root_reach_m"] = reach.get("end", math.nan)
    # --- endpoint ------------------------------------------------------------------
    m["end_next_gap_m"] = math.nan
    m["end_next_dt_frames"] = math.nan
    if nxt is not None and e is not None:
        ns = _xyz(nxt.get("start_xyz_m"))
        m["end_next_dt_frames"] = _f(nxt["start_frame"]) - end
        if ns is not None and abs(m["end_next_dt_frames"]) <= 1.5:
            m["end_next_gap_m"] = math.dist(e, ns)
    m["prev_end_gap_m"] = math.nan
    if prev is not None and s is not None:
        pe = _xyz(prev.get("end_xyz_m"))
        if pe is not None and abs(start - _f(prev["end_frame"])) <= 1.5:
            m["prev_end_gap_m"] = math.dist(s, pe)
    receiver = _side(e[1]) if e else None
    m["end_wrist_m"], m["end_root_m"] = (
        _reach(pose, receiver, end, e)
        if receiver
        else (
            math.nan,
            math.nan,
        )
    )
    m["end_beyond_court_m"] = (
        max(-e[1], e[1] - LENGTH, abs(e[0] - WIDTH / 2) - WIDTH / 2) if e else math.nan
    )
    # --- path shape ----------------------------------------------------------------
    crossings = sum(1 for a, b in zip(path, path[1:]) if (a[1] - NET_Y) * (b[1] - NET_Y) < 0)
    m["net_crossings"] = float(crossings) if path else math.nan
    m["apex_z"] = max((p[2] for p in path), default=math.nan)
    m["min_z"] = min((p[2] for p in path), default=math.nan)
    speeds = (
        [math.dist(a, b) * SAMPLES_PER_S for a, b in zip(path, path[1:])]
        if not flight.get("frames")
        else []
    )
    m["max_speed_mps"] = max(speeds, default=math.nan)
    m["launch_speed_mps"] = speeds[0] if speeds else math.nan
    m["end_speed_mps"] = speeds[-1] if speeds else math.nan
    if s and len(path) >= 2:
        toward = (NET_Y - s[1]) * (path[1][1] - path[0][1])
        m["launch_away_from_net"] = float(toward < 0)
    else:
        m["launch_away_from_net"] = math.nan
    m["bounce_hitter_half"] = (
        float(any(_side(b[1]) == hitter for b in bounces)) if bounces and hitter else math.nan
    )
    m["bounces_both_halves"] = (
        float(len({_side(b[1]) for b in bounces}) > 1) if bounces else math.nan
    )
    # Interior pass by the receiver: the path comes within reach of the receiving
    # player well before the flight ends (a missed return merged into one flight).
    m["interior_receiver_pass_m"] = math.nan
    if pose is not None and path and receiver:
        guard = end - 0.3 * fps
        dists = [
            _reach(pose, receiver, fr, p)[0]
            for fr, p in zip(frames, path)
            if start + 0.3 * fps < fr < guard and _side(p[1]) == receiver
        ]
        dists = [d for d in dists if math.isfinite(d)]
        m["interior_receiver_pass_m"] = min(dists, default=math.nan)
    # --- S6 events and bounce witnesses --------------------------------------------
    events = (doc or {}).get("observed_events") or []
    inside = [
        ev for ev in events if start + INTERIOR_FRAMES < _f(ev.get("frame")) < end - INTERIOR_FRAMES
    ]
    m["interior_event_contacts"] = float(sum(ev.get("event_type") == "contact" for ev in inside))
    m["interior_event_bounces"] = float(sum(ev.get("event_type") == "bounce" for ev in inside))
    m["interior_event_nets"] = float(sum(ev.get("event_type") == "net_hit" for ev in inside))
    m["event_bounce_excess"] = m["interior_event_bounces"] - m["n_bounces"]
    fitted_bounces = [
        b for b in (doc or {}).get("bounces") or [] if start - 0.5 < _f(b.get("frame")) < end + 0.5
    ]
    hr, vr = [], []
    for b in fitted_bounces:
        vin, vout = b.get("v_in") or [], b.get("v_out") or []
        if len(vin) == 3 and len(vout) == 3 and _horizontal(vin) > 0 and _f(vin[2]) < 0:
            hr.append(_horizontal(vout) / _horizontal(vin))
            vr.append(_f(vout[2]) / -_f(vin[2]))
    m["bounce_h_ratio_min"] = min(hr, default=math.nan)
    m["bounce_h_ratio_max"] = max(hr, default=math.nan)
    m["bounce_v_ratio_min"] = min(vr, default=math.nan)
    m["bounce_v_ratio_max"] = max(vr, default=math.nan)
    witnesses = (entry or {}).get("bounce_witness") or []
    wframes = [(_f(w.get("supplied_frame")), _xyz(w.get("witness_xyz_m"))) for w in witnesses]
    unwitnessed, offsets = 0, []
    for b in fitted_bounces:
        near = [(abs(fr - _f(b.get("frame"))), xyz) for fr, xyz in wframes if xyz]
        near = [q for q in near if q[0] <= WITNESS_FRAMES]
        if not near:
            unwitnessed += 1
        else:
            xyz = min(near)[1]
            offsets.append(math.hypot(_f(b.get("x")) - xyz[0], _f(b.get("y")) - xyz[1]))
    m["unwitnessed_bounces"] = float(unwitnessed) if entry is not None else math.nan
    m["witness_offset_max_m"] = max(offsets, default=math.nan)
    m["n_witnesses"] = float(len(witnesses)) if entry is not None else math.nan
    # --- S6 fit diagnostics --------------------------------------------------------
    e_ = entry or {}
    m["rms_px"] = _f(e_.get("reprojection_rms_px"))
    m["withheld_rms_px"] = _f(e_.get("withheld_rms_px"))
    m["max_window_rms_px"] = _f(e_.get("maximum_window_rms_px"))
    m["native_exposures"] = _f(e_.get("native_exposures"))
    m["picture_share"] = (
        _f(e_.get("training_pictures")) / m["duration_s"] / fps if m["duration_s"] > 0 else math.nan
    )
    m["failed_checks"] = (
        float(sum(v is False for v in (e_.get("checks") or {}).values())) if entry else math.nan
    )
    clear = [_f(n.get("ball_centre_clearance_m")) for n in e_.get("net_clearance") or []]
    m["net_clearance_min_m"] = min(clear, default=math.nan)
    return m


# --- checks ------------------------------------------------------------------------

#: name -> (family, measure, comparison, threshold). Frozen from the develop split of the
#: judged audit (``processed/catastrophic-catcher-20261024/CHECKS.json``, sha256 below):
#: per-check best threshold at <=1% weighted good-flight flags, then a greedy OR under a
#: 2% combined budget. The sealed split was scored once with exactly these values.
CHECKS: dict[str, tuple[str, str, str, float]] = {
    # The flight starts on the court surface: a bounce fitted as the origin contact.
    "contact_on_ground": ("bounce_as_contact", "start_z", "<=", 0.032500202926273355),
    # The component scene's own S6 verdict failed the flight on two or more gates, but
    # the attempt verdict kept it (mostly event-beam and cascade-refit finals).
    "component_failures": ("any", "component_failures", ">=", 2.0),
    # A fitted bounce sits >= 1.58 m from S6's own image-wing bounce witness.
    "bounce_witness_offset": ("position_over_2m", "witness_offset_max_m", ">=", 1.57583014464252),
    # A fitted bounce has no S6 bounce witness within 4 native frames.
    "bounce_unwitnessed": ("invented_bounce", "unwitnessed_bounces", ">=", 1.0),
}
CHECKS_SHA256 = "4a93d5d95ac2fa4c9c11f15c952ed58a3f530563e503090ebd2363afd4b5d4ff"
#: The measures the frozen checks read (recorded on each flight).
USED = tuple(sorted({c[1] for c in CHECKS.values()}))


def fired(measures: Mapping[str, float], checks: Mapping | None = None) -> list[str]:
    out = []
    for name, (_family, key, op, threshold) in (checks or CHECKS).items():
        value = _f(measures.get(key))
        if not math.isfinite(value):
            continue
        if (op == ">=" and value >= threshold) or (op == "<=" and value <= threshold):
            out.append(name)
    return out


def mode(environ: Mapping[str, str] | None = None) -> str:
    value = (environ if environ is not None else os.environ).get(SWITCH, "off").strip().lower()
    if value not in MODES:
        raise ValueError(f"{SWITCH} must be one of {MODES}, got {value!r}")
    return value


# --- documents ---------------------------------------------------------------------


def _first_per_start(rows: list[dict]) -> list[dict]:
    """One per-flight verdict row per start frame: the first component scene that scored
    the flight (component order), as the checks were tuned."""
    seen: dict[float, dict] = {}
    for row in rows:
        seen.setdefault(round(_f(row.get("start_frame")), 2), row)
    return list(seen.values())


def result_document(result: dict) -> dict:
    """The portal-shaped inputs of ``flight_measures`` from one final S6 result.

    Mirrors the published export: a component-split attempt's per-flight rows are the
    component scenes' own verdicts (the attempt-level row is not exported); otherwise
    the attempt verdict. Fitted bounces come from every dense flight (frame, xyz,
    velocities); event rows are the attempt's S6 event rows.
    """
    from cv.pipeline import point_end_tag

    components = sorted(
        result.get("component_results") or [], key=lambda c: c.get("component_index") or 0
    )
    if components:
        # A split-fallback slot's row is the split child's own verdict (exported as its own
        # scene), ahead of the component scene that rejected the flight.
        candidates = [
            f for f in (result.get("verdict") or {}).get("flights") or [] if f.get("split_fallback")
        ] + [
            f
            for c in components
            for f in (((c.get("result") or {}).get("verdict") or {}).get("flights") or [])
        ]
    else:
        candidates = list((result.get("verdict") or {}).get("flights") or [])
    rows = _first_per_start(candidates)
    # Fitted bounces of every scene's state, the split child's in place of the rejected
    # component state it replaced.
    replaced = {
        (f.get("component_index"), f.get("local_flight_index"), False)
        for f in (result.get("verdict") or {}).get("flights") or []
        if f.get("split_fallback")
    }
    dense = [
        state
        for key, state in s6_emitted_states.dense_states(result).items()
        if key not in replaced
    ]
    bounces = {}
    for flight in dense:
        for b in flight.get("bounces") or []:
            xyz = b.get("x") or [math.nan] * 3
            bounces.setdefault(
                round(_f(b.get("frame")), 2),
                {
                    "frame": b.get("frame"),
                    "x": xyz[0],
                    "y": xyz[1],
                    "z": xyz[2],
                    "v_in": b.get("v_in"),
                    "v_out": b.get("v_out"),
                },
            )
    return {
        "per_flight": {"flights": rows},
        "bounces": sorted(bounces.values(), key=lambda b: _f(b["frame"])),
        "observed_events": point_end_tag.result_events(result),
    }


def _component_order(stem: str) -> tuple[int, ...]:
    """(component index[, split local index]) of a ``__component_N[__split_L]`` export."""
    if "__component_" not in stem:
        return ()
    tail = stem.rsplit("__component_", 1)[1]
    return tuple(int(part) for part in tail.split("__split_"))


def published_document(folder: Path, key: str) -> dict | None:
    """A published attempt's portal export with its ``__component_N`` exports merged.

    A component-split attempt publishes an empty top-level document; the per-flight
    verdicts, event rows and fitted bounces live in the component documents (same
    native frame base). Lists are concatenated with duplicates dropped.
    """
    data = Path(folder) / "portal" / "3d" / "data"
    # Only the documents the portal index names (``portal_documents``): a refit or beam
    # replacement leaves the first fit's component documents on disk, unindexed.
    main, parts = portal_documents.entry_paths(data, portal_documents.load_index(data).get(key))
    # Split-fallback scenes (``__component_N__split_L``) first: their verdict is the published
    # one for a flight the component scene rejected.
    parts = sorted(parts, key=lambda p: ("__split_" not in p.stem, _component_order(p.stem)))
    docs = ([json.loads(main.read_text())] if main is not None else []) + [
        json.loads(p.read_text()) for p in parts
    ]
    if not docs:
        return None
    # A split scene's child replaces the component scene's flight at the same start: that
    # flight's fitted bounces are the rejected joint fit's, not the published state's
    # (mirrors ``result_document``; cv.validation.render_binding).
    order = [None] * (len(docs) - len(parts)) + [_component_order(p.stem) for p in parts]
    replaced = {
        (o[0], _f(f.get("start_frame")))
        for d, o in zip(docs, order)
        if o is not None and len(o) == 2
        for f in (d.get("per_flight") or {}).get("flights") or []
    }

    def rejected(d: dict, o: tuple | None, segment) -> bool:
        if o is None or len(o) != 1:
            return False
        for f in (d.get("per_flight") or {}).get("flights") or []:
            if segment == f"flight_{int(f.get('flight_index', -1)):02d}":
                start = _f(f.get("start_frame"))
                return any(c == o[0] and abs(start - frame) <= 1 for c, frame in replaced)
        return False

    merged = dict(docs[0])
    events, bounces = {}, {}
    for d, o in zip(docs, order):
        for e in d.get("observed_events") or []:
            events.setdefault((e.get("event_type"), round(_f(e.get("frame")), 2)), e)
        for b in d.get("bounces") or []:
            if not rejected(d, o, b.get("segment")):
                bounces.setdefault(round(_f(b.get("frame")), 2), b)
    merged["per_flight"] = {
        "flights": _first_per_start(
            [f for d in docs for f in (d.get("per_flight") or {}).get("flights") or []]
        )
    }
    merged["observed_events"] = sorted(events.values(), key=lambda e: _f(e.get("frame")))
    merged["bounces"] = sorted(bounces.values(), key=lambda b: _f(b.get("frame")))
    merged["fps"] = next((d.get("fps") for d in docs if d.get("fps")), None)
    return merged


# --- annotation --------------------------------------------------------------------


def judge(flight: dict, neighbours, doc: dict | None, fps: float) -> dict:
    """The ``catastrophic_catcher`` block of one flight record."""
    measures = flight_measures(flight, neighbours, doc, fps)
    hits = fired(measures)
    return {
        "schema": SCHEMA,
        "flagged": bool(hits),
        "checks": hits,
        "families": sorted({CHECKS[h][0] for h in hits}),
        "measures": {
            k: (round(measures[k], 4) if math.isfinite(measures[k]) else None) for k in USED
        },
        "checks_sha256": CHECKS_SHA256,
    }


def annotate(
    flights: list[dict], doc: dict | None, fps: float, demote: bool = False
) -> dict[str, int]:
    """Give each flight record a ``catastrophic_catcher`` block in place; with ``demote``
    a flagged validated flight gets ``confirmed`` False and reason
    ``catastrophic_catcher``. Returns a tally."""
    tally = {"scored": 0, "flagged": 0, "demoted": 0}
    ordered = sorted(flights, key=lambda f: _f(f["start_frame"]))
    for i, flight in enumerate(ordered):
        neighbours = (
            ordered[i - 1] if i else None,
            ordered[i + 1] if i + 1 < len(ordered) else None,
        )
        block = judge(flight, neighbours, doc, fps)
        flight["catastrophic_catcher"] = block
        tally["scored"] += 1
        tally["flagged"] += block["flagged"]
        if demote and block["flagged"] and flight.get("confirmed", True):
            flight["confirmed"] = False
            validation = flight.setdefault("validation", {"ok": False, "reasons": [], "tags": []})
            validation["ok"] = False
            validation["reasons"] = list(validation.get("reasons") or []) + ["catastrophic_catcher"]
            tally["demoted"] += 1
    return tally


def annotate_result(result: dict, flights: list[dict], demote: bool = False) -> dict[str, int]:
    """``annotate`` on the per-flight verdicts, bounces and frame rate of one S6 result."""
    from cv.pipeline import point_end_guard

    events = point_end_guard.point_end_tag.result_events(result)
    fps = point_end_guard.result_fps(result, events)
    if not fps:
        return {"scored": 0, "flagged": 0, "demoted": 0, "no_fps": 1}
    return annotate(flights, result_document(result), float(fps), demote)
