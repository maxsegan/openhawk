"""Point-end / non-play guard: a label-free per-flight classifier (post-processing).

Owner rule (2026-10-22): correctly tracked balls outside active play (a returned
fault serve, balls fed back to the server, taps to ball kids) are fine but must be
filtered out after fitting. This module scores every emitted flight with the
probability that it is non-play, from what assemble already has: the attempt's fitted
flight records and S6 slots, the automatic event rows S6 was fitted on, and the
automatic point-ledger row (segmentation and scoreboard reading). It never reads a
label and never changes a fit. Automatic player tracks were tried and did not help.

Switch ``TENNIS_POINT_END_GUARD``: ``off`` (default, rollback), ``annotate`` (each
flight gets a ``non_play`` block: score, flag, model hash), ``demote`` (annotate, and
a flagged validated flight leaves the validated tier with reason ``non_play``, the
way the post-fit checks demote). The model is a gradient-boosted tree ensemble
exported to JSON (``point_end_guard_model_v1.manifest.json`` names its data path and
hash) and evaluated here with numpy only. Training, the sealed evaluation and the
fresh-panel check: ``cv/experiments/point_end_guard/REPORT.md``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

import numpy as np

from cv.pipeline import paths
from cv.pipeline import point_end_tag
from cv.pipeline import s6_contact_components as components
from cv.pipeline import s6_first_contact_role as role

SCHEMA = "point_end_guard_v1"
MODEL_SCHEMA = "point_end_guard_trees_v1"
SWITCH = "TENNIS_POINT_END_GUARD"
MODES = ("off", "annotate", "demote")
#: ``TENNIS_POINT_END_GUARD_TAIL=cut`` (default ``off``; needs the guard on): a flagged dead
#: tail is cut from the flight record at ``non_play_tail.from_frame`` (the ending bounce kept)
#: and recorded in ``dead_tail_cut``; compact shows the cut part of the viewer path as
#: modelled continuation (``fit_only_bounce_documents`` validated ends). The flight stays in
#: its tier: the tail never demotes.
TAIL_SWITCH = "TENNIS_POINT_END_GUARD_TAIL"
TAIL_MODES = ("off", "cut")
TAIL_CUT_SCHEMA = "point_end_guard_tail_cut_v1"
MODEL_MANIFEST_FILE = Path(__file__).with_name("point_end_guard_model_v1.manifest.json")
NET_Y = 0.5 * components._COURT_LENGTH_M
LENGTH = components._COURT_LENGTH_M
#: ``positions_m`` keep every 4th sample of the 240 Hz dense path.
DENSE_DT_S = 4 / 240
#: Stand-in for "no such call before this flight" in time-since features.
NONE_S = -30.0
ROLES = (
    "serve",
    "return",
    "mid_rally",
    "interior_contact_flight",
    "final",
    "unknown_origin_flight",
)


def _f(value, default=math.nan) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _bounce_out(xyz) -> float:
    return components.singles_out_by_m(float(xyz[0]), float(xyz[1]))


def _side(y: float) -> int:
    return 1 if y > NET_Y else -1


def _serve_box_out(landing, serve_y: float) -> float:
    """Distance outside the receiver's service box (nan on the server's half)."""
    out = point_end_tag._box_out((landing[0], landing[1]), serve_y)
    return math.nan if out is None else out


def _event_measures(events: list[dict], fps: float | None) -> dict:
    """Continuous court readings of the event rows: the serve landing's distance outside
    the receiver's box (signed) and every supported bounce's singles out-by distance."""
    supported = [e for e in events if role.supported(e)]
    contacts = [e for e in supported if e.get("event_type") == "contact"]
    serve_out = math.nan
    if contacts and fps:
        start = float(contacts[0]["frame"])
        horizon = start + point_end_tag.SERVE_WINDOW_S * fps
        if len(contacts) > 1:
            horizon = min(horizon, float(contacts[1]["frame"]))
        landing = next(
            (
                e
                for e in supported
                if e.get("event_type") == "bounce" and start < float(e["frame"]) < horizon
            ),
            None,
        )
        server = components._court_metres(contacts[0])
        ground = components._court_metres(landing) if landing else None
        if server is not None and ground is not None:
            serve_out = _serve_box_out(ground, server[1])
    bounces = []
    for e in supported:
        if e.get("event_type") == "bounce":
            metres = components._court_metres(e)
            if metres is not None:
                bounces.append((float(e["frame"]), components.singles_out_by_m(*metres)))
    return dict(serve_out=serve_out, bounces=bounces)


def _event_calls(events: list[dict], fps: float | None) -> dict[str, float]:
    """Frames of the automatic point-end evidence in the event rows."""
    calls = {}
    serve = point_end_tag.dead_serve_call(events, fps)
    if serve is not None:
        calls["serve_dead"] = float(serve["frame"])
    out = components.out_bounce_call(events)
    if out is not None:
        calls["out_bounce"] = float(out["frame"])
    supported = [e for e in events if role.supported(e)]
    # Second bounce: two supported bounces on the same half with no contact between.
    previous = None
    for event in supported:
        kind = event.get("event_type")
        if kind == "contact":
            previous = None
        elif kind == "bounce":
            metres = components._court_metres(event)
            half = None if metres is None else _side(metres[1])
            if previous is not None and (
                half is None or previous[1] is None or half == previous[1]
            ):
                calls.setdefault("double_bounce", float(event["frame"]))
            previous = (float(event["frame"]), half)
    nets = [float(e["frame"]) for e in supported if e.get("event_type") == "net_hit"]
    if nets:
        calls["net_row"] = nets[0]
    return calls


def _fitted_calls(flights: list[dict]) -> dict[str, float]:
    """Frames of point-end evidence in the fitted flights themselves."""
    calls = {}
    for i, flight in enumerate(flights):
        bounces = flight.get("bounces_xyz_m") or []
        start = flight.get("start_xyz_m")
        end_frame = _f(flight.get("end_frame"))
        if i == 0 and bounces and start and _f(start[2]) >= point_end_tag.SERVE_MIN_HEIGHT_M:
            out = _serve_box_out(bounces[0], float(start[1]))
            if out > point_end_tag.FITTED_SERVE_FAULT_M:
                calls.setdefault("fitted_serve_fault", end_frame)
        if bounces and _bounce_out(bounces[0]) > components.OUT_BOUNCE_MARGIN_M:
            calls.setdefault("fitted_out", end_frame)
        if len(bounces) >= 2:
            calls.setdefault("fitted_double_bounce", end_frame)
        if start and bounces and _side(bounces[0][1]) == _side(float(start[1])):
            # First landing on the hitter's own half: net or mishit.
            calls.setdefault("fitted_own_half", end_frame)
    return calls


def _geometry(flight: dict, fps: float) -> dict[str, float]:
    start = flight.get("start_xyz_m") or [math.nan] * 3
    end = flight.get("end_xyz_m") or [math.nan] * 3
    path = flight.get("positions_m") or []
    bounces = flight.get("bounces_xyz_m") or []
    duration = (_f(flight["end_frame"]) - _f(flight["start_frame"])) / fps
    feats = dict(
        start_z=_f(start[2]),
        start_net_dist=abs(_f(start[1]) - NET_Y),
        start_behind_baseline=max(-_f(start[1]), _f(start[1]) - LENGTH),
        start_x_out=components.singles_out_by_m(_f(start[0]), NET_Y)
        if math.isfinite(_f(start[0]))
        else math.nan,
        end_z=_f(end[2]),
        end_net_dist=abs(_f(end[1]) - NET_Y),
        duration_s=duration,
        n_bounces=float(len(bounces)),
        first_bounce_out=_bounce_out(bounces[0]) if bounces else math.nan,
        bounce_same_half=float(_side(bounces[0][1]) == _side(_f(start[1])))
        if bounces and math.isfinite(_f(start[1]))
        else math.nan,
        crosses_net=math.nan,
        apex_z=math.nan,
        launch_speed=math.nan,
        mean_speed=math.nan,
        horizontal_dist=math.hypot(_f(end[0]) - _f(start[0]), _f(end[1]) - _f(start[1])),
        launch_elev_deg=math.nan,
    )
    if len(path) >= 3:
        ys = [p[1] for p in path]
        feats["crosses_net"] = float(min(ys) < NET_Y < max(ys))
        feats["apex_z"] = max(p[2] for p in path)
        d = [path[1][k] - path[0][k] for k in range(3)]
        feats["launch_speed"] = math.sqrt(sum(v * v for v in d)) / DENSE_DT_S
        feats["launch_elev_deg"] = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
        length = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
        if duration > 0:
            feats["mean_speed"] = length / duration
    return feats


def _ledger_time(ledger: dict, key: str) -> float:
    return _f((ledger or {}).get(key))


def attempt_features(
    flights: list[dict],
    slots: list[dict],
    events: list[dict],
    ledger: dict,
    fps: float,
    origin_t: float | None = None,
    point_attempt_index: int | None = None,
) -> list[dict]:
    """One feature row per fitted flight record of one attempt, in start-frame order.

    ``flights`` are fitted flight records (``product_runner.attempt_flights`` shape:
    ``start_frame``/``end_frame`` and optionally ``start_xyz_m``, ``end_xyz_m``,
    ``bounces_xyz_m``, ``positions_m``, ``role``); a record with ``_s6_accepted``
    False (an anchored best-effort state) gets its own geometry but does not feed the
    fitted point-end calls. ``slots`` are every S6 flight slot of the attempt
    (``start_frame``, ``end_frame``, ``accepted``), accepted or not: the sequence
    features read them so that tiers do not change a flight's position.
    """
    flights = sorted(flights, key=lambda f: _f(f["start_frame"]))
    slots = sorted(slots or flights, key=lambda f: _f(f["start_frame"]))
    events = sorted(events or [], key=lambda e: float(e["frame"]))
    origin = origin_t if origin_t is not None else _ledger_time(ledger, "rally_t_start")
    rally_end = _ledger_time(ledger, "rally_t_end")
    score_t = _ledger_time(ledger, "score_transition_t")
    first_impact = _ledger_time(ledger, "first_impact_t")
    fitted = [f for f in flights if f.get("_s6_accepted", True)]
    calls = _event_calls(events, fps) | _fitted_calls(fitted)
    measures = _event_measures(events, fps)
    serve_box_out = math.nan
    if fitted:
        first = fitted[0]
        b, st = first.get("bounces_xyz_m") or [], first.get("start_xyz_m")
        if b and st and _f(st[2]) >= point_end_tag.SERVE_MIN_HEIGHT_M:
            serve_box_out = _serve_box_out(b[0], float(st[1]))
    contacts = [
        float(e["frame"]) for e in events if e.get("event_type") == "contact" and role.supported(e)
    ]
    copies = [dict(f) for f in flights]
    point_end_tag.tag(events, copies, fps)
    tagged = {id(f): bool(c.get("after_point_end")) for f, c in zip(flights, copies)}
    starts = [_f(s["start_frame"]) for s in slots]
    rows = []
    n = len(slots)
    for flight in flights:
        start = _f(flight["start_frame"])
        end = _f(flight["end_frame"])
        i = min(range(n), key=lambda k: abs(starts[k] - start))
        t0 = origin + (start - 1) / fps
        t1 = origin + (end - 1) / fps
        prev_end = _f(slots[i - 1]["end_frame"]) if i else math.nan
        nxt = _f(slots[i + 1]["start_frame"]) if i + 1 < n else math.nan
        accepted_after = sum(bool(s.get("accepted")) for s in slots[i + 1 :])
        accepted_before = sum(bool(s.get("accepted")) for s in slots[:i])
        earlier = [c for c in contacts if c < start - 0.5]
        later = [c for c in contacts if c > end + 0.5]
        row = dict(
            flight_pos=float(i),
            flights_after=float(n - 1 - i),
            n_flights=float(n),
            is_last=float(i == n - 1),
            accepted_after=float(accepted_after),
            accepted_before=float(accepted_before),
            gap_prev_s=(start - prev_end) / fps if i else math.nan,
            gap_next_s=(nxt - end) / fps if i + 1 < n else math.nan,
            contacts_before=float(len(earlier)),
            contacts_after=float(len(later)),
            last_contact_gap_s=(start - earlier[-1]) / fps if earlier else math.nan,
            t_from_first_impact=t0 - first_impact,
            t_to_rally_end=rally_end - t1,
            t_start_to_rally_end=rally_end - t0,
            t_to_score=score_t - t0,
            has_score_t=float(math.isfinite(score_t)),
            rally_len_s=rally_end - _ledger_time(ledger, "rally_t_start"),
            ledger_impacts=_f((ledger or {}).get("impact_count")),
            attempts_in_point=_f((ledger or {}).get("attempts_in_point")),
            continuation=float((ledger or {}).get("attempt_role") == "continuation"),
            outcome_point=float((ledger or {}).get("outcome_hint") == "point"),
            point_attempt_index=_f(point_attempt_index),
            shipped_tag=float(tagged[id(flight)]),
        )
        for name in ROLES:
            row[f"role_{name}"] = float(flight.get("role") == name)
        for name in (
            "serve_dead",
            "out_bounce",
            "double_bounce",
            "net_row",
            "fitted_serve_fault",
            "fitted_out",
            "fitted_double_bounce",
            "fitted_own_half",
        ):
            frame = calls.get(name)
            row[f"since_{name}"] = (
                (start - frame) / fps if frame is not None and frame < start + 0.5 else NONE_S
            )
        prior = [f for f in fitted if _f(f["start_frame"]) < start - 0.5]
        prior_out = [_bounce_out(b) for f in prior for b in f.get("bounces_xyz_m") or []]
        event_out = [d for frame, d in measures["bounces"] if frame < start + 0.5]
        row.update(
            later_attempts=row["attempts_in_point"] - row["point_attempt_index"],
            serve_box_out=serve_box_out,
            is_first_fitted=float(bool(fitted) and fitted[0] is flight),
            event_serve_box_out=measures["serve_out"],
            prior_max_out=max(prior_out) if prior_out else math.nan,
            prev_first_bounce_out=_bounce_out(prior[-1]["bounces_xyz_m"][0])
            if prior and prior[-1].get("bounces_xyz_m")
            else math.nan,
            prev_n_bounces=float(len(prior[-1].get("bounces_xyz_m") or [])) if prior else math.nan,
            event_prior_max_out=max(event_out) if event_out else math.nan,
            event_bounces_before=float(len(event_out)),
            event_bounces_since_contact=float(
                sum(
                    1
                    for e in events
                    if e.get("event_type") == "bounce"
                    and role.supported(e)
                    and (earlier[-1] if earlier else -1e9) < float(e["frame"]) < start - 0.5
                )
            ),
            event_rows_after=float(
                sum(1 for e in events if role.supported(e) and float(e["frame"]) > end + 0.5)
            ),
        )
        row["since_any_call"] = max([row[k] for k in row if k.startswith("since_")] + [NONE_S])
        row |= _geometry(flight, fps)
        rows.append(row)
    return rows


# --- dead tail -------------------------------------------------------------------

#: ``positions_m`` hold every 4th sample of the 240 Hz dense path: 60 samples a second.
SAMPLES_PER_S = 60.0
#: A tail this long after the ball is dead is flagged (shorter ones are recorded only).
DEAD_TAIL_MIN_S = 0.5


def bounce_frames(flight: dict, fps: float) -> list[float]:
    """Native frame of each fitted bounce: the nearest dense sample to its ground point."""
    path = flight.get("positions_m") or []
    if not path:
        return []
    start = _f(flight["start_frame"])
    frames = []
    for bounce in flight.get("bounces_xyz_m") or []:
        i = min(range(len(path)), key=lambda k: math.dist(path[k], bounce))
        frames.append(start + i * fps / SAMPLES_PER_S)
    return frames


def dead_tail(flight: dict, fps: float, next_start: float | None = None) -> dict | None:
    """Where the published path's ball is already dead, if before the path ends.

    Dead at: a serve's first landing outside the receiver's box by more than
    ``point_end_tag.FITTED_SERVE_FAULT_M`` (a fitted serve starts at 2 m or higher); a
    bounce outside the singles court by more than the shared out margin; the second
    bounce. The path is ``positions_m``, which can run past ``end_frame``: S6 keeps the
    modelled passive continuation after a flight's ending bounce (the ball rolling to
    the back wall, a ball kid catching it). Everything after the dead frame is
    non-play; the flight itself started in play and keeps its span. When another flight
    of the attempt starts (``next_start``) inside the tail, play went on and the call
    is not flagged (``next_flight_inside``).
    """
    bounces = flight.get("bounces_xyz_m") or []
    frames = bounce_frames(flight, fps)
    if not bounces or len(frames) != len(bounces):
        return None
    start_xyz = flight.get("start_xyz_m")
    path = flight.get("positions_m") or []
    path_end = _f(flight["start_frame"]) + (len(path) - 1) * fps / SAMPLES_PER_S
    end = max(_f(flight["end_frame"]), path_end)
    calls = []
    if (
        start_xyz
        and _f(start_xyz[2]) >= point_end_tag.SERVE_MIN_HEIGHT_M
        and flight.get("role") in ("serve", None)
    ):
        out = _serve_box_out(bounces[0], float(start_xyz[1]))
        if out > point_end_tag.FITTED_SERVE_FAULT_M:
            calls.append((frames[0], "serve_fault_landing", out))
    for frame, bounce in zip(frames, bounces):
        out = _bounce_out(bounce)
        if out > components.OUT_BOUNCE_MARGIN_M:
            calls.append((frame, "out_bounce", out))
            break
    if len(frames) >= 2:
        calls.append((frames[1], "second_bounce", math.nan))
    if not calls:
        return None
    frame, reason, out = min(calls)
    tail_s = (end - frame) / fps
    if tail_s <= 0:
        return None
    next_inside = next_start is not None and frame < next_start < end
    return {
        "from_frame": round(frame, 2),
        "path_end_frame": round(end, 2),
        "past_flight_end_s": round((end - _f(flight["end_frame"])) / fps, 3),
        "tail_s": round(tail_s, 3),
        "reason": reason,
        "out_by_m": None if math.isnan(out) else round(out, 3),
        "next_flight_inside": next_inside,
        "flagged": tail_s > DEAD_TAIL_MIN_S and not next_inside,
    }


def cut_tail(flight: dict, fps: float, dense: dict | None = None) -> bool:
    """Cut a flagged dead tail from ``flight`` in place (``positions_m``, ``end_frame``,
    ``end_xyz_m``, bounces after the dead frame, net hits after it when ``dense`` names them).
    The bounce at the dead frame (the out bounce or the second bounce) is kept. Returns
    whether the record changed; the cut is recorded in ``dead_tail_cut``."""
    tail = flight.get("non_play_tail")
    path = flight.get("positions_m") or []
    if not (tail and tail.get("flagged")) or len(path) < 2:
        return False
    start, cut = _f(flight["start_frame"]), float(tail["from_frame"])
    keep = int(math.floor((cut - start) * SAMPLES_PER_S / fps + 1e-6))
    if keep >= len(path) - 1 or keep < 1:
        return False
    frames = bounce_frames(flight, fps)
    end_before = _f(flight["end_frame"])
    flight["dead_tail_cut"] = {
        "schema": TAIL_CUT_SCHEMA,
        "from_frame": cut,
        "end_frame_before": end_before,
        "path_end_frame_before": tail.get("path_end_frame"),
        "reason": tail.get("reason"),
        "samples_cut": len(path) - (keep + 1),
    }
    flight["positions_m"] = path[: keep + 1]
    flight["end_xyz_m"] = flight["positions_m"][-1]
    flight["end_frame"] = min(end_before, cut)
    tolerance = fps / SAMPLES_PER_S + 1e-6
    bounces = flight.get("bounces_xyz_m") or []
    if bounces and len(frames) == len(bounces):
        flight["bounces_xyz_m"] = [b for b, f in zip(bounces, frames) if f <= cut + tolerance]
    if "bounces_spin" in flight:
        flight["bounces_spin"] = [
            b for b in flight["bounces_spin"] if b is None or _f(b["frame"]) <= cut + tolerance
        ]
    if dense is not None and dense.get("net_hits") is not None:
        flight["net_hits"] = sum(_f(h["frame"]) <= cut for h in dense["net_hits"])
    return True


def tail_mode(environ: Mapping[str, str] | None = None) -> str:
    value = (os.environ if environ is None else environ).get(TAIL_SWITCH, "off")
    if value not in TAIL_MODES:
        raise ValueError(f"{TAIL_SWITCH} must be one of {TAIL_MODES}, not {value!r}")
    return value


def mode(environ: Mapping[str, str] | None = None) -> str:
    value = (os.environ if environ is None else environ).get(SWITCH, "off")
    if value not in MODES:
        raise ValueError(f"{SWITCH} must be one of {MODES}, not {value!r}")
    return value


# --- model ---------------------------------------------------------------------


@lru_cache(maxsize=1)
def load_model() -> dict:
    """The runtime tree model named by the manifest, hash-checked."""
    reference = json.loads(MODEL_MANIFEST_FILE.read_text())
    if reference.get("schema") != "point_end_guard_model_reference_v1":
        raise ValueError("incompatible point-end guard model reference")
    path = paths.resolve_data_path(reference["path"])
    original = os.environ.get("TENNIS_DATA_ROOT_ORIGINAL")
    if not path.is_file() and original and not Path(reference["path"]).is_absolute():
        # product_reprocess points TENNIS_DATA_ROOT at a scratch root that holds only the match's
        # own inputs; the model is a shared data artifact, so read it from the original data root
        # (its sha256 is checked below either way).
        path = Path(original) / reference["path"]
    paths.require_paths({"point_end_guard_model": path})
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != reference["sha256"]:
        raise ValueError("point-end guard model artifact hash changed")
    model = json.loads(raw)
    if model.get("schema") != MODEL_SCHEMA:
        raise ValueError("incompatible point-end guard model schema")
    if not 0 < float(model["threshold"]) < 1:
        raise ValueError("point-end guard threshold must be in (0, 1)")
    return {**model, "sha256": digest}


def raw_scores(x: np.ndarray, model: dict) -> np.ndarray:
    """Tree-ensemble log-odds for rows of ``x`` (columns in ``model['features']`` order).

    Each tree is node arrays: ``feature``, ``threshold``, ``left``, ``right``,
    ``missing_left``, ``leaf``, ``value``; ``x <= threshold`` goes left, NaN follows
    ``missing_left`` (the sklearn HistGradientBoosting convention).
    """
    out = np.full(len(x), float(model["baseline"]))
    for tree in model["trees"]:
        feature = tree["feature"]
        for i, row in enumerate(x):
            node = 0
            while not tree["leaf"][node]:
                v = row[feature[node]]
                if math.isnan(v):
                    go_left = tree["missing_left"][node]
                else:
                    go_left = v <= tree["threshold"][node]
                node = tree["left"][node] if go_left else tree["right"][node]
            out[i] += tree["value"][node]
    return out


def probabilities(rows: list[dict], model: dict) -> np.ndarray:
    x = np.array(
        [[float(r.get(n, math.nan)) for n in model["features"]] for r in rows], dtype=float
    ).reshape(len(rows), len(model["features"]))
    return 1.0 / (1.0 + np.exp(-raw_scores(x, model)))


def _next_start(flight: dict, records: list[dict], slots: list[dict]) -> float | None:
    """Start of the attempt's next flight (record or S6 slot) after ``flight``."""
    start = _f(flight["start_frame"])
    later = [_f(f["start_frame"]) for f in list(records) + list(slots or [])]
    later = [v for v in later if v > start + 0.5]
    return min(later) if later else None


def annotate(
    flights: list[dict],
    slots: list[dict],
    events: list[dict],
    ledger: dict,
    fps: float,
    point_attempt_index: int | None,
    model: dict,
    demote: bool = False,
    cut_tails: bool = False,
    dense: dict | None = None,
) -> dict[str, int]:
    """Give each flight record ``non_play`` (classifier) and ``non_play_tail`` (dead tail)
    blocks in place; with ``demote`` a flagged validated flight gets ``confirmed`` False
    and reason ``non_play`` (a tail never demotes: the flight began in play); with
    ``cut_tails`` a flagged tail is cut (:func:`cut_tail`; ``dense``: the result's dense
    flights by rounded start frame). Returns a tally."""
    tally = {"scored": 0, "flagged": 0, "demoted": 0, "tail_flagged": 0}
    if cut_tails:
        tally["tail_cut"] = 0
    if not flights:
        return tally
    ordered = sorted(flights, key=lambda f: _f(f["start_frame"]))
    rows = attempt_features(ordered, slots, events, ledger, fps, None, point_attempt_index)
    for flight, p in zip(ordered, probabilities(rows, model)):
        flagged = bool(p >= float(model["threshold"]))
        flight["non_play"] = {
            "schema": SCHEMA,
            "score": round(float(p), 4),
            "flagged": flagged,
            "threshold": float(model["threshold"]),
            "model_sha256": model["sha256"],
        }
        tail = dead_tail(flight, fps, _next_start(flight, ordered, slots))
        flight["non_play_tail"] = tail
        tally["scored"] += 1
        tally["flagged"] += flagged
        tally["tail_flagged"] += bool(tail and tail["flagged"])
        if cut_tails:
            tally["tail_cut"] += cut_tail(
                flight, fps, (dense or {}).get(round(_f(flight["start_frame"])))
            )
        if demote and flagged and flight.get("confirmed", True):
            flight["confirmed"] = False
            validation = flight.setdefault("validation", {"ok": False, "reasons": [], "tags": []})
            validation["ok"] = False
            validation["reasons"] = list(validation.get("reasons") or []) + ["non_play"]
            tally["demoted"] += 1
    return tally


def result_fps(result: dict, events: list[dict]) -> float | None:
    """The attempt's native frame rate, as ``point_end_tag.tag_result`` reads it."""
    context = point_end_tag._context(result) or {}
    return (context.get("attempt") or {}).get("fps") or point_end_tag._fps(events)


def annotate_result(
    result: dict,
    flights: list[dict],
    ledger: dict,
    point_attempt_index: int | None,
    model: dict,
    demote: bool = False,
    cut_tails: bool = False,
) -> dict[str, int]:
    """``annotate`` on the event rows, slots and frame rate of one final S6 result."""
    events = point_end_tag.result_events(result)
    fps = result_fps(result, events)
    if not fps:
        return {"scored": 0, "flagged": 0, "demoted": 0, "tail_flagged": 0, "no_fps": 1}
    slots = (result.get("verdict") or {}).get("flights") or []
    dense = None
    if cut_tails:
        from cv.pipeline import flight_validation

        dense = flight_validation._dense(result)
    return annotate(
        flights,
        slots,
        events,
        ledger,
        float(fps),
        point_attempt_index,
        model,
        demote,
        cut_tails=cut_tails,
        dense=dense,
    )


def point_attempt_indices(ledgers: list[dict]) -> list[int]:
    """1-based order of each attempt within its ledger point (attempts in ledger order)."""
    seen: dict[str, int] = {}
    out = []
    for ledger in ledgers:
        point = (ledger or {}).get("point_index")
        seen[point] = seen.get(point, 0) + 1
        out.append(seen[point])
    return out


# --- published (frozen) matches --------------------------------------------------


def published_records(attempt: dict) -> list[dict]:
    """A published attempt's flight records: ``accepted_flights`` (every S6-accepted flight)
    plus best-effort-only rows (anchored states, ``_s6_accepted`` False), one per start."""
    seen = {}
    for flight in attempt.get("accepted_flights") or []:
        seen[round(_f(flight["start_frame"]), 1)] = dict(flight, _tier="validated")
    for flight in attempt.get("best_effort_flights") or []:
        key = round(_f(flight["start_frame"]), 1)
        if key not in seen:
            seen[key] = dict(
                flight, _tier=flight.get("tier"), _s6_accepted=bool(flight.get("s6_accepted"))
            )
    return sorted(seen.values(), key=lambda f: _f(f["start_frame"]))


def portal_document(folder: Path, attempt_key: str) -> dict | None:
    """The match portal's per-attempt export (frame rate, timebase, S6 event rows)."""
    path = Path(folder) / "portal" / "3d" / "data" / f"automatic_s6_{attempt_key}.json"
    return json.loads(path.read_text()) if path.is_file() else None


def published_match_rows(folder: Path) -> dict[str, tuple[list[dict], list[dict]]]:
    """attempt key -> (records, feature rows) for one published match folder.

    Reads MATCH_RESULT (records, ledger), OUTCOMES (S6 slots) and the portal exports
    (event rows, frame rate, native timebase). Rows carry ``portal_missing`` (no export:
    no event rows and a 30 fps stand-in), ``event_rows`` and ``fps``.
    """
    folder = Path(folder)
    result = json.loads((folder / "MATCH_RESULT.json").read_text())
    outcomes = json.loads((folder / "OUTCOMES.json").read_text())
    slots = {a["key"]: a.get("flights") or [] for a in outcomes.get("attempts") or []}
    attempts = result.get("attempts") or []
    order = point_attempt_indices([a.get("ledger") or {} for a in attempts])
    out = {}
    for attempt, index in zip(attempts, order):
        records = published_records(attempt)
        if not records:
            continue
        portal = portal_document(folder, attempt["key"])
        events = ((portal or {}).get("original_source_plan") or {}).get("original_events") or []
        fps = (portal or {}).get("fps") or point_end_tag._fps(events) or 30.0
        origin = ((portal or {}).get("native_timebase") or {}).get("origin_t")
        rows = attempt_features(
            records,
            slots.get(attempt["key"]),
            events,
            attempt.get("ledger") or {},
            fps,
            origin,
            index,
        )
        for row in rows:
            row["portal_missing"] = portal is None
            row["event_rows"] = len(events)
            row["fps"] = fps
        out[attempt["key"]] = (records, rows)
    return out
