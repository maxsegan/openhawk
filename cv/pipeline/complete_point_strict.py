"""Strict owner-rule complete point: one connected fit from a real serve to a real ending.

Owner definition (2026-10-27): a complete point is every flight from the serve to the point's
termination in ONE connected fit. Two looser rules are reported today:

* the fit verdict's ``complete_point`` (``per_flight_acceptance``: every retained slot
  accepted and the retained structure connected), copied by ``product_outcomes``; it does not
  look at the first contact, the ending, or whether the retained slots are the whole source;
* ``post_fit_checks.complete_point``: serve-named first flight, all accepted, frame-adjacent,
  not ending at a contact; a groundstroke the attempt names ``serve`` passes, and so does a
  chain of separately fitted pieces whose frames touch.

``strict_complete_point`` requires all of:

1. ``missing_serve``: the first flight is a serve, physically: role ``serve``, launched at
   least ``SERVE_MIN_HEIGHT_M`` above the ground within ``SERVE_BASELINE_DEPTH_M`` inside a
   baseline (or behind it);
2. ``separate_pieces``: every flight belongs to one fit (no independent component pieces);
3. ``chain_gap``: consecutive flights meet in frame (``JOIN_FRAMES``) AND in space
   (``JOIN_METRES`` between the fitted end of one and the fitted start of the next);
4. ``unaccepted_interior_flight``: every original flight slot is accepted (S6 gates and the
   assembled tier);
5. ``contact_ending``: the last flight does not end at a racket contact;
6. ``incomplete_source``: the fit covers the whole original source: the adapters DECLARE
   ``complete_original_source`` (``True`` only for a whole-source fit over every slot or a
   stitch over every slot, ``False`` otherwise) and no original slot is unresolved;
   ``undeclared_source``: nothing declared it (``None`` is never complete);
7. ``no_terminal_evidence``: the last flight ends on terminal evidence the fit agrees with:
   a second bounce after an in bounce, a first bounce out, a picture exit, a wall, or the
   net (ball stopped on the hitter's side). ``net`` is reported apart so it can be excluded.

The checker never changes a fit and reads no label. ``chain_from_documents`` builds its input
from a published match (``OUTCOMES.json`` attempt + the attempt's portal 3D documents).
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

SCHEMA = "strict_complete_point_v1"
SERVE_MIN_HEIGHT_M = 2.0
SERVE_BASELINE_DEPTH_M = 2.0
COURT_LENGTH_M = 23.77
NET_Y_M = 11.885
JOIN_FRAMES = 1.0
JOIN_METRES = 0.30
#: A net ending may rest on the net plane; a let (ball over, landing beyond) is not an ending.
NET_PLANE_TOLERANCE_M = 0.20
#: Primary-reason order: the first failing check names the attempt.
REASONS = (
    "no_fit",
    "missing_serve",
    "separate_pieces",
    "chain_gap",
    "unaccepted_interior_flight",
    "contact_ending",
    "incomplete_source",
    "undeclared_source",
    "no_terminal_evidence",
)
TERMINAL_KINDS = ("second_bounce", "out_bounce", "picture_exit", "wall", "net")
#: Classes of a ``separate_pieces`` attempt (coordinator addendum 2026-10-31 23:52 (2b)): most are
#: pieces that hold an unaccepted flight (no stitched run can span them), not refused joints.
SEPARATE_PIECES_CLASSES = (
    "member_unaccepted_serve",
    "member_unaccepted_terminal_only",
    "member_unaccepted_interior",
    "joint_real_gap",
    "joint_frame_joined",
)


def _serve_like(flight: Mapping) -> bool:
    xyz = flight.get("start_xyz")
    if flight.get("role") != "serve" or xyz is None:
        return False
    x, y, z = (float(v) for v in xyz)
    depth = min(y, COURT_LENGTH_M - y)
    return z >= SERVE_MIN_HEIGHT_M and depth <= SERVE_BASELINE_DEPTH_M


def boundary_gaps(flights: Sequence[Mapping]) -> list[dict]:
    """Frame and metre gap at every joint of the chain (end of one flight, start of the next)."""
    rows = []
    for a, b in zip(flights, flights[1:]):
        frames = abs(float(b["start_frame"]) - float(a["end_frame"]))
        metres = None
        if a.get("end_xyz") is not None and b.get("start_xyz") is not None:
            metres = math.dist(a["end_xyz"], b["start_xyz"])
        rows.append(
            {
                "after_flight": a.get("index"),
                "frames": round(frames, 3),
                "metres": None if metres is None else round(metres, 3),
                "same_fit": a.get("fit") == b.get("fit"),
            }
        )
    return rows


def separate_pieces_class(flights: Sequence[Mapping], gaps: Sequence[Mapping]) -> str | None:
    """Why a multi-fit attempt stayed in pieces, from its own flights (``None``: one fit).

    Some flight unaccepted: ``member_unaccepted_serve`` (the first flight is among them),
    ``member_unaccepted_terminal_only`` (only the last flight), else
    ``member_unaccepted_interior``. Every flight accepted: ``joint_real_gap`` when a joint
    between two different fits is more than ``JOIN_FRAMES`` apart, else ``joint_frame_joined``
    (the pieces meet in frame but were not fitted as one: a refused or unattempted stitch).
    """
    if len({f.get("fit") for f in flights}) <= 1:
        return None
    unaccepted = {i for i, f in enumerate(flights) if not f.get("accepted")}
    if unaccepted:
        if 0 in unaccepted:
            return "member_unaccepted_serve"
        if unaccepted == {len(flights) - 1}:
            return "member_unaccepted_terminal_only"
        return "member_unaccepted_interior"
    if any(not g["same_fit"] and g["frames"] > JOIN_FRAMES for g in gaps):
        return "joint_real_gap"
    return "joint_frame_joined"


def strict_complete_point(chain: Mapping) -> dict:
    """The owner rule on one attempt. ``chain`` (see ``chain_from_documents``):

    ``flights``: original slots in time order, each ``index``, ``role``, ``accepted``,
    ``start_frame``, ``end_frame``, ``fit`` (fit identity), ``start_xyz``, ``end_xyz``;
    ``ends_at_contact``; ``complete_original_source`` (``True``/``False``; ``None`` is
    undeclared and never complete);
    ``unresolved_slots``; ``terminal``: ``None`` or one of ``TERMINAL_KINDS``.
    """
    flights = list(chain.get("flights") or [])
    reasons: list[str] = []
    gaps = boundary_gaps(flights)
    if not flights or not any(f.get("accepted") for f in flights):
        reasons.append("no_fit")
    else:
        if not _serve_like(flights[0]):
            reasons.append("missing_serve")
        if len({f.get("fit") for f in flights}) > 1:
            reasons.append("separate_pieces")
        if any(
            g["frames"] > JOIN_FRAMES or g["metres"] is None or g["metres"] > JOIN_METRES
            for g in gaps
        ):
            reasons.append("chain_gap")
        if not all(f.get("accepted") for f in flights):
            reasons.append("unaccepted_interior_flight")
        if chain.get("ends_at_contact"):
            reasons.append("contact_ending")
        declared = chain.get("complete_original_source")
        if declared is False or chain.get("unresolved_slots"):
            reasons.append("incomplete_source")
        elif declared is not True:
            reasons.append("undeclared_source")
        if chain.get("terminal") not in TERMINAL_KINDS:
            reasons.append("no_terminal_evidence")
    return {
        "schema": SCHEMA,
        "complete": not reasons,
        "primary": reasons[0] if reasons else None,
        "reasons": reasons,
        "terminal": chain.get("terminal"),
        "gaps": gaps,
        "separate_pieces_class": separate_pieces_class(flights, gaps)
        if "separate_pieces" in reasons
        else None,
    }


# ------------------------------------------------------------------ published-document adapter


def _position(doc: Mapping, frame: float) -> list[float] | None:
    """Fitted XYZ at ``frame`` from a portal document's fitted rows (linear in frame)."""
    rows = doc.get("frames") or {}
    fitted = [
        (float(f), float(x), float(y), float(z))
        for f, x, y, z, seg in zip(
            rows.get("frame") or [],
            rows.get("x") or [],
            rows.get("y") or [],
            rows.get("z") or [],
            rows.get("segment") or [],
        )
        if seg is not None and x is not None
    ]
    if not fitted:
        return None
    if frame <= fitted[0][0]:
        return list(fitted[0][1:])
    for (f0, *p0), (f1, *p1) in zip(fitted, fitted[1:]):
        if f0 <= frame <= f1:
            w = 0.0 if f1 == f0 else (frame - f0) / (f1 - f0)
            return [a + w * (b - a) for a, b in zip(p0, p1)]
    return list(fitted[-1][1:])


def _contact_xyz(doc: Mapping, frame: float) -> list[float] | None:
    for contact in doc.get("contacts") or []:
        if abs(float(contact["frame"]) - frame) <= 0.5 and contact.get("x") is not None:
            if contact.get("status") == "fit":
                return [float(contact["x"]), float(contact["y"]), float(contact["z"])]
    return None


def _scope(doc: Mapping) -> dict:
    return (doc.get("review_context") or {}).get("observation_scope") or {}


def _original_index(doc: Mapping, local: int) -> int:
    mapping = ((_scope(doc).get("component") or {}).get("local_to_original") or {}).get("flights")
    return int(mapping[local]) if mapping and local < len(mapping) else local


def _bounces(doc: Mapping, local: int) -> list[dict]:
    segment = f"flight_{local:02d}"
    return [b for b in doc.get("bounces") or [] if b.get("segment") == segment]


def terminal_from(
    declared: str | None,
    receipt: str | None,
    bounces_in_court: Sequence[bool | None],
    start_y: float | None,
    end_y: float | None,
) -> str | None:
    """Terminal evidence of a last flight, kept only where the fit agrees.

    ``declared``: the fit's own ending (``labeled_ending_kind``); ``receipt``: its ball-track
    terminal (``terminal_track_endpoint.kind``); ``bounces_in_court``: the flight's fitted
    bounces in time order. A bounce ending must match the fitted bounces; a net ending must
    leave the ball on the hitter's side. Span limits (camera cut, last visible sample, point
    end, dead ball) are not terminal evidence.
    """
    if declared == "first_bounce_out" or receipt == "terminal_bounce":
        return "out_bounce" if bounces_in_court and bounces_in_court[0] is False else None
    if declared == "second_bounce" or receipt == "second_bounce":
        ok = len(bounces_in_court) >= 2 and bounces_in_court[0] is True
        return "second_bounce" if ok else None
    if declared in ("net_hit", "ground_after_net_hit") or receipt == "net_stop":
        if start_y is None or end_y is None:
            return None
        past_net = (end_y - NET_Y_M) * math.copysign(1.0, NET_Y_M - start_y)
        return "net" if past_net <= NET_PLANE_TOLERANCE_M else None
    if receipt == "fov_exit":
        return "picture_exit"
    if receipt == "wall":
        return "wall"
    return None


def fitted_terminal(doc: Mapping, local: int, start_y: float | None) -> str | None:
    """``terminal_from`` over a portal document's last flight ``local``."""
    end = _position(doc, float("inf"))
    return terminal_from(
        (doc.get("per_flight") or {}).get("labeled_ending_kind"),
        (_scope(doc).get("terminal_track_endpoint") or {}).get("kind"),
        [b.get("in_court") for b in _bounces(doc, local)],
        start_y,
        None if end is None else end[1],
    )


def _evidence_arms(arms) -> frozenset:
    from cv.pipeline import terminal_evidence

    if isinstance(arms, str):
        # frozenset("a,b") is a set of characters: every arm silently off (pin-fix 488 recount).
        raise TypeError("terminal_arms must be a collection of arm names, not a string")
    return terminal_evidence.arms() if arms is None else frozenset(arms)


def chain_from_documents(
    attempt: Mapping,
    documents: Mapping[str, Mapping],
    *,
    terminal_arms=None,
    winner_side: str | None = None,
    published: Sequence[Mapping] | None = None,
    run_receipt: bool = False,
) -> dict:
    """Strict-checker input for one ``OUTCOMES.json`` attempt.

    ``documents``: the attempt's portal 3D documents keyed ``"whole"`` (the attempt document)
    and ``"component_<i>"``. A flight's fit is the document that fitted it.
    ``terminal_arms`` (default: ``TENNIS_TERMINAL_EVIDENCE``): post-fit terminal-evidence arms
    (``terminal_evidence``) read when the fit's own ending is not terminal evidence;
    ``winner_side``: the score ledger's point winner for the ``ledger`` guard;
    ``published``: the attempt's ``MATCH_RESULT.json`` ``accepted_flights`` rows. When given, a flight the
    assembly demoted (``confirmed`` false) is identified by its slot (``original_flight_index``, else its start
    frame); without them the demotion is booked from the END by count (assembly can demote an interior flight,
    so the count rule can misname which flight failed);
    ``run_receipt`` (default False, the document-only reader): when the documents give no terminal evidence, take
    the run's assemble-time receipt (OUTCOMES ``terminal_evidence.terminal``) if every arm it used is among
    ``terminal_arms``. Documents carry no post-flight detector reads, so the net-plane and B2
    (``post_second_bounce``) endings exist only in that receipt. The next6 headline (B2L in
    ``TENNIS_TERMINAL_EVIDENCE``) is counted with ``run_receipt=True``; the document-only reader does not see B2L.
    """
    by_original: dict[int, tuple[str, Mapping, int, Mapping]] = {}
    for name, doc in documents.items():
        for row in (doc.get("per_flight") or {}).get("flights") or []:
            local = int(row["flight_index"])
            original = _original_index(doc, local) if name != "whole" else local
            if name == "whole" or original not in by_original:
                by_original[original] = (name, doc, local, row)
    flights = []
    for slot in attempt.get("flights") or []:
        index = int(slot["index"])
        name, doc, local, row = by_original.get(index, (None, {}, index, {}))
        start = float(slot["start_frame"] or 0.0)
        end = float(slot["end_frame"] or 0.0)
        start_xyz = _contact_xyz(doc, start) if doc else None
        if start_xyz is None and doc:
            start_xyz = _position(doc, start)
        end_xyz = _contact_xyz(doc, end) if doc else None
        if end_xyz is None and doc:
            end_xyz = _position(doc, end)
        flights.append(
            {
                "index": index,
                "role": slot.get("role"),
                "accepted": bool(slot.get("accepted")) and bool(row.get("accepted", True)),
                "start_frame": start,
                "end_frame": end,
                "fit": name,
                "local": local,
                "start_xyz": start_xyz,
                "end_xyz": end_xyz,
            }
        )
    assembled = attempt.get("accepted_flights")
    if published is not None:
        for row in published:
            if row.get("confirmed", True):
                continue
            index = row.get("original_flight_index")
            for flight in flights:
                same = (
                    int(index) == flight["index"]
                    if index is not None
                    else abs(float(row["start_frame"]) - flight["start_frame"]) <= JOIN_FRAMES
                )
                if same and flight["accepted"]:
                    flight["accepted"], flight["demoted"] = False, True
                    break
    elif assembled is not None and assembled < sum(f["accepted"] for f in flights):
        # Assembly demoted a flight the fit accepted (post-fit checks, guards).
        demoted = sum(f["accepted"] for f in flights) - int(assembled)
        for flight in reversed(flights):
            if demoted and flight["accepted"]:
                flight["accepted"], flight["demoted"] = False, True
                demoted -= 1
    terminal = None
    terminal_receipt = None
    ends_at_contact = False
    source_complete = None
    unresolved = 0
    if flights and flights[-1]["fit"] is not None:
        last = flights[-1]
        doc = documents[last["fit"]]
        scope = _scope(doc)
        start_y = last["start_xyz"][1] if last["start_xyz"] else None
        terminal = fitted_terminal(doc, last["local"], start_y)
        arms = _evidence_arms(terminal_arms)
        if terminal is None and arms:
            from cv.pipeline import terminal_evidence

            evidence = terminal_evidence.adjudicate(
                terminal_evidence.view_from_document(doc, last["local"]), arms, winner_side
            )
            terminal_receipt = evidence
            terminal = evidence.get("kind")
        if terminal is None and run_receipt:
            # The run's own assemble-time receipt (OUTCOMES ``terminal_evidence``): it read the arms that need
            # post-flight detector reads (net plane, B2), which portal documents do not carry. Used only for
            # arms the caller asked for.
            record = attempt.get("terminal_evidence") or {}
            receipt = record.get("receipt") or {}
            used = set(receipt.get("arms") or [])
            saved = record.get("terminal")
            guard_ok = True
            if arms and "ledger" in arms and "ledger" not in used:
                # A receipt saved without the ledger guard: apply the guard to its saved ending
                # here, or a recount that adds ``ledger`` would accept an unguarded ending.
                from cv.pipeline import terminal_evidence

                hitter = receipt.get("hitter_side")
                if hitter is None and start_y is not None:
                    hitter = "near" if start_y < terminal_evidence.NET_Y_M else "far"
                guard_ok = winner_side is None or (
                    hitter is not None
                    and (
                        terminal_evidence.ledger_consistent(str(saved), hitter, winner_side)
                        is not False
                    )
                )
            if saved in TERMINAL_KINDS and used <= set(arms or ()) and guard_ok:
                terminal = saved
                terminal_receipt = {**receipt, "source": "run_receipt"}
        per_flight = doc.get("per_flight") or {}
        kind = per_flight.get("right_boundary_kind") or scope.get("right_boundary_kind")
        ends_at_contact = kind == "original_contact" or (
            "original contact" in str((doc.get("review_context") or {}).get("ending_source"))
        )
    for name, doc in documents.items():
        scope = _scope(doc)
        declared = [
            (doc.get("per_flight") or {}).get("complete_original_source"),
            scope.get("complete_original_source"),
            (doc.get("review_context") or {}).get("complete_original_source"),
        ]
        fitted = name != "whole" or (doc.get("per_flight") or {}).get("flights")
        if fitted and False in declared:
            source_complete = False
        unresolved = max(unresolved, int(scope.get("unresolved_original_flight_count") or 0))
    basis = "declared_false" if source_complete is False else None
    if len({f["fit"] for f in flights}) > 1 or any(f["fit"] is None for f in flights):
        source_complete, basis = False, "separate_or_missing_fits"
    if source_complete is None and flights and not unresolved:
        name = flights[0]["fit"]
        doc = documents[name]
        scope = _scope(doc)
        counts = {
            len(flights),
            int(attempt.get("slots") or len(flights)),
            int(
                (doc.get("per_flight") or {}).get(
                    "flight_count", len((doc.get("per_flight") or {}).get("flights") or [])
                )
            ),
        }
        if len(counts) == 1 and name == "whole" and not scope.get("component"):
            source_complete, basis = True, "whole_source_fit"
        elif len(counts) == 1 and scope.get("component_stitch") is not None:
            source_complete = scope.get("complete_original_source") is True
            basis = "stitched_whole_source" if source_complete else "stitched_part"
    return {
        "key": attempt.get("key"),
        "flights": flights,
        "terminal": terminal,
        "ends_at_contact": ends_at_contact,
        "complete_original_source": source_complete,
        "source_basis": basis,
        "unresolved_slots": unresolved,
        "s6_complete_point": bool(attempt.get("complete_point")),
        "attempt_role": attempt.get("attempt_role"),
        "point_end": (attempt.get("point_end") or {}).get("evidence"),
        **({"terminal_evidence": terminal_receipt} if terminal_receipt is not None else {}),
    }


# ------------------------------------------------------------------------- raw S6 result adapter


def _in_court(xy: Sequence[float], margin: float = 0.0) -> bool:
    """Singles court, ball centre (no line width): the out-bounce rule needs a clear out."""
    half = 0.5 * 8.23
    return abs(float(xy[0]) - 0.5 * 10.97) <= half + margin and -margin <= float(xy[1]) <= (
        COURT_LENGTH_M + margin
    )


def chain_from_result(
    result: Mapping, *, terminal_arms=None, winner_side: str | None = None, post_reads=None
) -> dict:
    """Strict-checker input from a raw S6 ``result.json`` (whole fit or contact components).

    A flight's fit is its ``component_index`` (``None``: the whole-source fit). Positions are
    the emitted dense states (``post_fit_checks.point_inputs``). ``terminal_arms`` and
    ``winner_side``: as ``chain_from_documents``. ``post_reads``: ``view -> view`` attaching
    the post-flight reads the net / B2 arms need (``terminal_evidence.with_post_reads``).
    """
    from cv.pipeline import post_fit_checks

    point = post_fit_checks.point_inputs(dict(result))
    verdict = result.get("verdict") or {}
    rows = sorted(verdict.get("flights") or [], key=lambda f: float(f["start_frame"]))
    flights = []
    for row, fitted in zip(rows, point["flights"]):
        dense = fitted.get("dense")
        contacts = {c["end"]: c.get("xyz") for c in fitted["contacts"]}
        start_xyz = contacts.get("start") or (dense["positions"][0] if dense else None)
        end_xyz = contacts.get("end") or (dense["positions"][-1] if dense else None)
        flights.append(
            {
                "index": row.get("original_flight_index", row.get("flight_index")),
                "role": row.get("role"),
                "accepted": bool(row.get("accepted")),
                "start_frame": float(row["start_frame"]),
                "end_frame": float(row["end_frame"]),
                "fit": row.get("component_index"),
                "start_xyz": start_xyz,
                "end_xyz": end_xyz,
                "dense": dense,
                "ends_at_contact": any(
                    c["end"] == "end" and c["kind"] == "contact" for c in fitted["contacts"]
                ),
            }
        )
    plan = result.get("source_plan") or {}
    terminal = None
    terminal_receipt = None
    if flights:
        last = flights[-1]
        holder = result
        component = last["fit"]
        if component is not None:
            holder = next(
                (
                    c.get("result") or {}
                    for c in result.get("component_results") or []
                    if c.get("component_index") == component
                ),
                {},
            )
        scope = ((holder.get("context") or {}).get("observation_scope")) or {}
        dense = last["dense"] or {}
        terminal = terminal_from(
            (holder.get("verdict") or {}).get("labeled_ending_kind"),
            (scope.get("terminal_track_endpoint") or {}).get("kind"),
            [_in_court(b["x"]) for b in dense.get("bounces") or []],
            last["start_xyz"][1] if last["start_xyz"] else None,
            dense["positions"][-1][1] if dense.get("positions") else None,
        )
        arms = _evidence_arms(terminal_arms)
        if terminal is None and arms:
            from cv.pipeline import terminal_evidence

            rows_here = sorted(
                (holder.get("verdict") or {}).get("flights") or [],
                key=lambda f: float(f["start_frame"]),
            )
            view = (
                terminal_evidence.view_from_result(holder, rows_here[-1], last["dense"])
                if rows_here
                else None
            )
            if post_reads is not None and view is not None:
                view = post_reads(view)
            terminal_receipt = terminal_evidence.adjudicate(view, arms, winner_side)
            terminal = terminal_receipt.get("kind")
    unresolved = len(plan.get("unresolved_original_slot_indices") or [])
    slots = verdict.get("original_slot_count") or len(flights)
    source_complete, basis = source_declaration(result, len(flights), slots, unresolved)
    return {
        "key": result.get("key"),
        "flights": [{k: v for k, v in f.items() if k != "dense"} for f in flights],
        "terminal": terminal,
        "ends_at_contact": bool(flights and flights[-1]["ends_at_contact"]),
        "complete_original_source": source_complete,
        "source_basis": basis,
        "unresolved_slots": unresolved,
        "s6_complete_point": bool(verdict.get("complete_point")),
        "slots": slots,
        **({"terminal_evidence": terminal_receipt} if terminal_receipt is not None else {}),
    }


def source_declaration(
    result: Mapping, flights: int, slots: int, unresolved: int
) -> tuple[bool | None, str | None]:
    """(``complete_original_source``, basis) of a raw S6 result; never ``None`` for a fit.

    ``True`` only for a whole-source fit (no component or prefix scope) whose flights are
    every original slot, or a component stitch whose contract declares the whole source.
    """
    verdict = result.get("verdict") or {}
    if not flights:
        return None, None
    component = verdict.get("contact_component_reconstruction")
    if (
        False
        in (
            verdict.get("complete_original_source"),
            result.get("complete_original_source"),
        )
        or verdict.get("contact_prefix_reconstruction") is not None
    ):
        return False, "declared_false"
    if result.get("component_results") is not None:
        return False, "separate_or_missing_fits"
    if component is not None:
        contract = component.get("scope") or {}
        whole = (
            contract.get("component_stitch") is not None
            and component.get("complete_original_source") is True
            and contract.get("retained_flight_indices")
            == list(range(int(contract.get("original_slot_count") or -1)))
            and not contract.get("unresolved_original_slots")
            and flights == contract.get("original_slot_count")
        )
        return whole, "stitched_whole_source" if whole else "component_part"
    if unresolved or flights != slots:
        return False, "slots_not_covered"
    return True, "whole_source_fit"


# ------------------------------------------------------------------ per-match counts

#: Per-match counts schema (``match_counts``); ``OUTCOMES.counts.complete_points_strict`` when the
#: producer writes it, else the production tracker's census cache.
MATCH_SCHEMA = "strict_complete_match_v1"


def attempt_documents(data: Path, key: str, entry: Mapping | None) -> dict[str, dict]:
    """The attempt's portal documents as its index entry names them (``portal_documents``):
    ``whole`` (the entry's own document) and one per component entry, named by its file stem
    after the key; a stitched final fit (``product_final_source`` ``stitch``) is its one
    document, ``stitch``. Unindexed documents (a replaced first fit's) are never read."""
    from cv.pipeline import portal_documents

    if not entry:
        return {}
    main, parts = portal_documents.entry_paths(data, dict(entry))
    if entry.get("product_final_source") == "stitch":
        return {"stitch": json.loads(main.read_text())} if main is not None else {}
    docs = {"whole": json.loads(main.read_text())} if main is not None else {}
    for path in parts:
        docs[path.stem.removeprefix(f"automatic_s6_{key}__")] = json.loads(path.read_text())
    return docs


#: ``point_end_tag.SERVE_CALLS`` (kept here so this reader does not import the S6 geometry).
SERVE_FAULT_CALLS = ("net_serve", "serve_long", "serve_wide", "fitted_serve_fault")


def is_fault(row: Mapping) -> bool:
    """A strictly complete attempt that is a serve fault, not a point: a one-flight serve
    ending at the net or out, or a serve the point-end tag called a fault (``point_end`` in
    ``SERVE_FAULT_CALLS``) that the receiver returned, so the chain has more flights."""
    if not row.get("complete"):
        return False
    one_flight = len(row.get("flights") or []) == 1 and row.get("terminal") in ("net", "out_bounce")
    return one_flight or row.get("point_end") in SERVE_FAULT_CALLS


def scoring_points(attempts: Sequence[Mapping], rows: Mapping[str, Mapping]) -> dict:
    """Group attempts into scoring points (``point_index``); a point is complete when its
    deciding (last, by clip) attempt's row is ``complete``. ``rows``: key -> strict row (with
    ``flights`` and ``terminal`` for the fault rule). ``points`` lists every point's members,
    deciding key and whether a non-deciding member is complete (a fault-then-rally point whose
    complete attempt is the first serve's fault)."""
    members: dict[str, list[Mapping]] = {}
    unindexed = 0
    for attempt in attempts:
        if attempt.get("point_index") is None:
            unindexed += 1
            continue
        members.setdefault(str(attempt["point_index"]), []).append(attempt)
    detail = []
    deciding = deciding_faults = 0
    for index, group in members.items():
        keys = [a["key"] for a in sorted(group, key=lambda a: a.get("clip") or a["key"])]
        last = rows[keys[-1]]
        deciding += bool(last["complete"])
        deciding_faults += is_fault(last)
        detail.append(
            {
                "point_index": index,
                "keys": keys,
                "deciding": keys[-1],
                "complete": bool(last["complete"]),
                "decided_by_fault": is_fault(last),
                "any_complete": any(rows[k]["complete"] for k in keys),
            }
        )
    return {
        "scoring_points": len(members),
        "complete_scoring_points": deciding,
        "complete_scoring_points_decided_by_fault": deciding_faults,
        "scoring_points_with_any_complete_attempt": sum(d["any_complete"] for d in detail),
        "attempts_without_point_index": unindexed,
        "points": detail,
    }


def published_flights(folder: Path) -> dict[str, list]:
    """``MATCH_RESULT.json`` ``accepted_flights`` rows per attempt key (empty without the file)."""
    path = Path(folder) / "MATCH_RESULT.json"
    if not path.is_file():
        return {}
    return {
        a["key"]: list(a.get("accepted_flights") or [])
        for a in json.loads(path.read_text()).get("attempts") or []
    }


def match_counts(
    folder: Path, outcomes: Mapping, *, terminal_arms=None, run_receipt: bool = False
) -> dict:
    """Strict complete ATTEMPTS and complete SCORING POINTS of one published match.

    An attempt is one serve-to-end window of OUTCOMES. A scoring point is one ``point_index``
    of the point ledger; it is complete when its deciding (last, by clip) attempt is strictly
    complete (a double fault counts: its deciding attempt is the fault ending the point).
    ``complete_attempts`` includes serve faults (``single_serve_faults``: one-flight net/out
    serves and returned serves the point-end tag called a fault), which are complete attempts
    but not points. Attempts without a ``point_index`` are not in any
    scoring point (``attempts_without_point_index``). Reads only index-named documents.
    """
    from cv.pipeline import portal_documents

    data = Path(folder) / "portal" / "3d" / "data"
    index = portal_documents.load_index(data)
    attempts = list(outcomes.get("attempts") or [])
    published = published_flights(Path(folder))
    # The ledger guard reads the point winner assemble recorded with its receipt (no receipt: never blocks).
    ledger = "ledger" in (_evidence_arms(terminal_arms) or ())
    rows: dict[str, dict] = {}
    for attempt in attempts:
        key = attempt["key"]
        chain = chain_from_documents(
            attempt,
            attempt_documents(data, key, index.get(key)),
            terminal_arms=terminal_arms,
            winner_side=(attempt.get("terminal_evidence") or {}).get("winner_side")
            if ledger
            else None,
            published=published.get(key),
            run_receipt=run_receipt,
        )
        rows[key] = {
            **strict_complete_point(chain),
            "flights": chain.get("flights") or [],
            "point_end": chain.get("point_end"),
        }
    points = scoring_points(attempts, rows)
    return {
        "schema": MATCH_SCHEMA,
        "rule": SCHEMA,
        "terminal_arms": sorted(_evidence_arms(terminal_arms)),
        "attempts": len(attempts),
        "complete_attempts": sum(r["complete"] for r in rows.values()),
        "single_serve_faults": sum(is_fault(r) for r in rows.values()),
        "scoring_points": points["scoring_points"],
        "complete_scoring_points": points["complete_scoring_points"],
        "complete_scoring_points_decided_by_fault": points[
            "complete_scoring_points_decided_by_fault"
        ],
        "attempts_without_point_index": points["attempts_without_point_index"],
        "primary_reasons": dict(
            sorted(
                Counter(r["primary"] for r in rows.values() if r["primary"]).items(),
                key=lambda kv: -kv[1],
            )
        ),
        # primary_reasons.separate_pieces split by class (SEPARATE_PIECES_CLASSES).
        "separate_pieces_split": dict(
            sorted(
                Counter(
                    r["separate_pieces_class"]
                    for r in rows.values()
                    if r["primary"] == "separate_pieces"
                ).items(),
                key=lambda kv: -kv[1],
            )
        ),
    }
