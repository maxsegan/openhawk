"""Bounce consensus: combine a flight's fitted bounce with S6's own picture-only bounce witness
(fit-integrity lane, 2026-10-24; ``cv/experiments/fit_integrity/REPORT.md``).

Why: the register's ``witness_gap`` flag (published bounce far from its S6 bounce witness, 11% of
validated flights over 0.7 m) is not a composition bug. The published bounce is exactly the bounce
S6 judged, and S6's gate allows it up to ``ray limit + 2 sigma`` from the witness. Against Hawk-Eye
the fitted bounce and the witness behave like two independent estimates of the landing spot with
comparable noise. The witness also sits a few decimetres away from the camera relative to the fit
(every broadcast, size varies). A self-calibrated inverse-variance consensus of the two halves the
large errors:

* development (17 Hawk-Eye matches): bounces > 0.5 m off 21.8% -> 11.9% (test half);
* held back (13 Hawk-Eye matches of dryrun4, scored once): 21.4% -> 13.3%; median 0.21 -> 0.17 m.

Definition (frozen; ``VERSION`` changes if any of it changes):

* Pairing: a published bounce of a validated flight (``bounces_xyz_m``) is matched to its fitted
  bounce in the S6 result (same xy within ``XY_MATCH_M``) for its frame, then to the flight's
  ``bounce_witness`` entry whose ``supplied_frame`` is nearest that frame within
  ``WITNESS_FRAMES``. Unpaired bounces are left unchanged.
* Self-calibration (label-free, per match and court half): the median, over the match's paired
  first bounces, of the witness-minus-fit offset along the court depth (away from the net) is
  removed from every witness of that half.
* Consensus: ``w = S_FIT^2 / (S_FIT^2 + (K_SIGMA * sigma_witness)^2)``;
  ``xy = w * witness' + (1 - w) * fit``; height unchanged.

Switch ``TENNIS_BOUNCE_CONSENSUS``:

* ``off`` (default): today's output, the rollback;
* ``annotate``: each flight with a paired bounce gets a ``bounce_consensus`` record (consensus xy,
  witness, weight, offset); ``bounces_xyz_m`` unchanged;
* ``publish``: as annotate, and ``bounces_xyz_m`` carries the consensus xy; the fitted bounces
  stay in ``bounces_fit_xyz_m``. The dense path (``positions_m``) is not refitted, so it can miss
  the published bounce by the consensus shift (median ~0.1 m).
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping

VERSION = "bounce_consensus_v1"
SCHEMA = "bounce_consensus_v1"
SWITCH = "TENNIS_BOUNCE_CONSENSUS"
MODES = ("off", "annotate", "publish")
NET_Y = 11.885
#: Frozen on the development Hawk-Eye matches (``bounce_consensus_tune --variant selfcal``).
S_FIT_M = 0.462
K_SIGMA = 1.0
#: Witness sigma used when the witness has none.
DEFAULT_SIGMA_M = 0.2
#: A witness pairs with a fitted bounce when its supplied frame is this close (native frames).
WITNESS_FRAMES = 4.0
#: A published bounce is the result's fitted bounce with the same xy within this (metres).
XY_MATCH_M = 0.02
#: A published flight is the verdict flight with the nearest start frame within this.
START_FRAMES = 1.5


def mode(environ: Mapping[str, str] | None = None) -> str:
    value = (environ if environ is not None else os.environ).get(SWITCH, "off").strip().lower()
    if value not in MODES:
        raise ValueError(f"{SWITCH} must be one of {MODES}, got {value!r}")
    return value


def _f(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def depth_sign(y: float) -> float:
    """+1 when moving along y goes away from the net on this half."""
    return 1.0 if y >= NET_Y else -1.0


def result_flights(result: dict) -> tuple[list[dict], list[tuple[float, float, float]]]:
    """Per-flight verdict rows and fitted bounces (frame, x, y) of one final S6 result, as the
    portal exports them: a component-split attempt's rows are its component scenes' verdicts
    (first scene per start frame), otherwise the attempt verdict; bounces from every dense
    flight.

    A slot emitted by a ``failed_component_split_fallback`` child is the attempt verdict's
    ``split_fallback`` row, not the component's rejected joint row at the same start, and its
    fitted state is the child's (``split_fallback.records[*].result.measurement``); those rows
    and bounces take precedence (``s6_emitted_states``)."""
    components = sorted(
        result.get("component_results") or [], key=lambda c: c.get("component_index") or 0
    )
    emitted_children = [
        f for f in (result.get("verdict") or {}).get("flights") or [] if f.get("split_fallback")
    ]
    if components:
        candidates = emitted_children + [
            f
            for c in components
            for f in (((c.get("result") or {}).get("verdict") or {}).get("flights") or [])
        ]
    else:
        candidates = list((result.get("verdict") or {}).get("flights") or [])
    rows: dict[float, dict] = {}
    for row in candidates:
        rows.setdefault(round(_f(row.get("start_frame")), 2), row)
    split_dense = [
        f
        for record in (result.get("split_fallback") or {}).get("records") or []
        for f in (
            ((record.get("result") or {}).get("measurement") or {}).get("dense_flights") or []
        )
    ]
    dense = (
        split_dense
        + [
            f
            for c in components
            for f in (((c.get("result") or {}).get("measurement") or {}).get("dense_flights") or [])
        ]
        + list((result.get("measurement") or {}).get("dense_flights") or [])
    )
    fitted = []
    for flight in dense:
        for b in flight.get("bounces") or []:
            xyz = b.get("x") or [math.nan] * 3
            fitted.append((_f(b.get("frame")), _f(xyz[0]), _f(xyz[1])))
    return list(rows.values()), fitted


def pair_result(result: dict, flights: list[dict]) -> int:
    """Attach the paired witness of every published bounce of ``flights`` (one S6 result) as a
    private ``_bounce_witness`` list (None where unpaired). Returns the number paired."""
    rows, fitted = result_flights(result)
    paired = 0
    for flight in flights:
        bounces = flight.get("bounces_xyz_m") or []
        flight["_bounce_witness"] = [None] * len(bounces)
        start = _f(flight.get("start_frame"))
        entry = min(rows, key=lambda r: abs(_f(r.get("start_frame")) - start), default=None)
        if entry is None or abs(_f(entry.get("start_frame")) - start) > START_FRAMES:
            continue
        witnesses = [
            w
            for w in entry.get("bounce_witness") or []
            if w.get("witness_xyz_m") and w.get("supplied_frame") is not None
        ]
        for i, b in enumerate(bounces):
            near = [
                (math.hypot(x - b[0], y - b[1]), fr) for fr, x, y in fitted if math.isfinite(fr)
            ]
            if not near or min(near)[0] > XY_MATCH_M:
                continue
            frame = min(near)[1]
            timed = [(abs(_f(w["supplied_frame"]) - frame), j) for j, w in enumerate(witnesses)]
            timed = [t for t in timed if t[0] <= WITNESS_FRAMES]
            if not timed:
                continue
            dt, j = min(timed)
            w = witnesses[j]
            sigma = _f(w.get("uncertainty_sigma_m"))
            flight["_bounce_witness"][i] = {
                "witness_xy_m": [float(w["witness_xyz_m"][0]), float(w["witness_xyz_m"][1])],
                "witness_sigma_m": sigma if math.isfinite(sigma) else None,
                "frame": frame,
                "frame_delta": dt,
            }
            paired += 1
    return paired


def selfcal_offsets(flights: list[dict]) -> dict[bool, float]:
    """Per court half (near = y < net): median witness-minus-fit depth offset over the paired
    first bounces of ``flights`` (all of one match; flights after a point-end call excluded)."""
    rel: dict[bool, list[float]] = {True: [], False: []}
    for flight in flights:
        pairs = flight.get("_bounce_witness") or []
        bounces = flight.get("bounces_xyz_m") or []
        if not pairs or pairs[0] is None or flight.get("after_point_end"):
            continue
        b, w = bounces[0], pairs[0]["witness_xy_m"]
        rel[b[1] < NET_Y].append((w[1] - b[1]) * depth_sign(b[1]))
    out = {}
    for near, values in rel.items():
        values.sort()
        n = len(values)
        out[near] = (
            0.0
            if not n
            else (values[n // 2] if n % 2 else 0.5 * (values[n // 2 - 1] + values[n // 2]))
        )
    return out


def consensus_xy(fit_xy, witness_xy, sigma: float | None, offset: float) -> tuple[list, float]:
    """The consensus xy of one bounce and the witness weight."""
    s = DEFAULT_SIGMA_M if sigma is None else float(sigma)
    sign = depth_sign(float(fit_xy[1]))
    wx, wy = float(witness_xy[0]), float(witness_xy[1]) - offset * sign
    weight = S_FIT_M**2 / (S_FIT_M**2 + (K_SIGMA * s) ** 2)
    return [
        weight * wx + (1 - weight) * float(fit_xy[0]),
        weight * wy + (1 - weight) * float(fit_xy[1]),
    ], weight


def apply(flights: list[dict], publish: bool) -> dict[str, int]:
    """Consensus on every paired bounce of one match's ``flights`` (after :func:`pair_result`
    on each attempt). Removes the private pairing; returns a tally."""
    offsets = selfcal_offsets(flights)
    tally = {"flights": 0, "bounces": 0, "published": 0}
    for flight in flights:
        pairs = flight.pop("_bounce_witness", None) or []
        bounces = flight.get("bounces_xyz_m") or []
        if not any(p is not None for p in pairs):
            continue
        record = {
            "schema": SCHEMA,
            "bounces_xy_m": [],
            "witness_xy_m": [],
            "witness_sigma_m": [],
            "witness_weight": [],
            "fit_witness_gap_m": [],
            "selfcal_offset_m": [],
        }
        consensus = []
        for b, p in zip(bounces, pairs, strict=True):
            if p is None:
                for key in record:
                    if key != "schema":
                        record[key].append(None)
                consensus.append(None)
                continue
            offset = offsets[b[1] < NET_Y]
            xy, weight = consensus_xy(b, p["witness_xy_m"], p["witness_sigma_m"], offset)
            record["bounces_xy_m"].append([round(xy[0], 4), round(xy[1], 4)])
            record["witness_xy_m"].append([round(v, 4) for v in p["witness_xy_m"]])
            record["witness_sigma_m"].append(p["witness_sigma_m"])
            record["witness_weight"].append(round(weight, 4))
            record["fit_witness_gap_m"].append(round(math.dist(b[:2], p["witness_xy_m"]), 4))
            record["selfcal_offset_m"].append(round(offset, 4))
            consensus.append(xy)
            tally["bounces"] += 1
        flight["bounce_consensus"] = record
        tally["flights"] += 1
        if publish:
            flight["bounces_fit_xyz_m"] = [list(b) for b in bounces]
            flight["bounces_xyz_m"] = [
                list(b) if xy is None else [xy[0], xy[1], *b[2:]]
                for b, xy in zip(bounces, consensus, strict=True)
            ]
            tally["published"] += 1
    return tally


def document_block(switch: str, tally: dict[str, int]) -> dict:
    return {
        "switch": switch,
        "version": VERSION,
        "params": {
            "s_fit_m": S_FIT_M,
            "k_sigma": K_SIGMA,
            "witness_frames": WITNESS_FRAMES,
            "default_sigma_m": DEFAULT_SIGMA_M,
        },
        "tally": tally,
        "note": "Each flight with a witnessed bounce carries bounce_consensus (the fitted bounce "
        "combined with S6's self-calibrated picture witness). publish also moves bounces_xyz_m to "
        "the consensus and keeps the fit in bounces_fit_xyz_m; positions_m is not refitted.",
    }
