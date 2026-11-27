"""Default-off final-flight terminal waiver (lane cp-ending-20261103): accept a point's last flight that fails
an S6 gate only for a reason its ending explains, when the fit carries terminal evidence.

Why (owner 2026-11-03: whole-point yield first): a strict complete point needs every flight from the serve to the
ending in one fit. Many attempts stop only because the FINAL flight is refused, and two of its gates are known to
misread a terminal flight:

* ``flight_reprojection_supported`` counts training rows AFTER the flight's end (the ball after the out bounce, the
  ball kid, the next serve; ``projection_scope_diagnostics.after_flight``). The waiver requires the IN-FLIGHT
  training rms to pass the unchanged limit (``thresholds.flight_reprojection_rms_limit_px``).
* ``bounce_count_timing`` (mode ``on`` only) fails when the fit models one ground contact the detector never
  supplied. On the last flight that is the missed terminal bounce (detector terminal-bounce recall is the lowest of
  all events, s6-terminal-recovery). The waiver requires every supplied bounce to be modelled within
  ``thresholds.bounce_uncertainty_frames``, exactly ONE extra modelled ground after the last supplied one, an
  INDEPENDENT track witness of it (the ball track follows the fit past it: ``s6_terminal_latent_grounds``'
  ``TRACK_PICTURES`` pictures after it at rms <= ``TRACK_RMS_PX``; a terminal read from the waived fit alone is not
  a witness), not at the attempt's window end (dead-ball guard, ``WINDOW_END_FRAMES``; s6-terminal-lastvisible:
  7 of 12 window-end terminals were dead balls or not shots), and a ball-track terminal receipt that
  ``terminal_latent_grounds`` does NOT already cover (its ``KINDS``: there main's own latent rule accepts the
  extra ground, so a waiver would only re-implement it on pre-latent fits).
* ``directional_windows_supported`` is waived only beside one of the two above and only up to the owner's
  directional waiver (``thresholds.directional_only_waiver_px``, 48 px).

Every other failure, any other unaccepted flight, a serve, or a final flight without terminal evidence keeps the
verdict as it is. Terminal evidence is the strict owner rule's own reading of the amended fit
(``complete_point_strict.chain_from_result``) with the post-fit arms that need no post-flight read
(``fit_bounces``, ``picture_exit``; net endings are never waived). Nothing is refitted; the fit's states are unchanged.
Accepted flights then pass the product's flight validation, fit-only bounce rules, post-fit checks and guards as
any other flight (they may still demote it).

Where it acts (switch on only):
1. ``s6_component_stitch.stitch_runs``: the plan's LAST component counts as joinable when only its final flight is
   refused and the refusal is gate-waivable (``gate_waivable``), so the stitch can fit it with the others;
2. ``s6_component_stitch.run``: a stitched run whose final flight is refused is amended (``amend``) before its
   covering test;
3. ``product_waive`` after the beam step's stitch: every attempt's final result (``result.json``) is amended in
   place; the original stays as ``result.unwaived.json`` and ``terminal_waiver/WAIVER.json`` lists every decision.
   A first-fit result's binding in ``fit/summary.json`` (verified by the portal exporter) is moved to the amended
   file, keeping the original as ``unwaived_sha256`` (``rebind_amended``).

Switch ``TENNIS_S6_TERMINAL_WAIVER``: ``off`` (default, rollback), ``reprojection`` (the post-flight-rows subset
only, with its directional companion) or ``on`` (``reprojection`` plus the witnessed missed-bounce subset).
"""

from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path

SWITCH = "TENNIS_S6_TERMINAL_WAIVER"
MODES = ("off", "reprojection", "on")
SCHEMA = "s6_terminal_waiver_v1"
RECEIPT_FIELD = "terminal_waiver"
REPROJECTION = "flight_reprojection_supported"
BOUNCE_COUNT = "bounce_count_timing"
DIRECTIONAL = "directional_windows_supported"
WAIVABLE = (REPROJECTION, BOUNCE_COUNT, DIRECTIONAL)
#: A waived missed bounce may not sit on a flight ending this close to the attempt's window end.
WINDOW_END_FRAMES = 2.0
#: Terminal kinds a waiver may rest on (strict ``TERMINAL_KINDS`` without the net).
WAIVER_TERMINALS = ("second_bounce", "out_bounce", "picture_exit", "wall")
#: Post-fit arms read without post-flight detector reads.
READ_ARMS = ("fit_bounces", "picture_exit")
DEFAULT_RMS_LIMIT_PX = 32.0
DEFAULT_DIRECTIONAL_WAIVER_PX = 48.0
DEFAULT_BOUNCE_FRAMES = 3.5


def mode(environ=None) -> str:
    value = (os.environ if environ is None else environ).get(SWITCH, "off")
    if value not in MODES:
        raise ValueError(f"{SWITCH} must be one of {MODES}, not {value!r}")
    return value


def _ordered(flights) -> list[dict]:
    return sorted(flights or [], key=lambda f: float(f["start_frame"]))


def _in_flight_rms(row: dict) -> float | None:
    scopes = (row.get("projection_scope_diagnostics") or {}).get("scopes") or {}
    after = (scopes.get("after_flight") or {}).get("training") or {}
    inside = (scopes.get("in_flight") or {}).get("training") or {}
    if not after.get("pictures"):
        return None  # no rows after the flight: the gate rms already is the in-flight rms
    return inside.get("rms_px")


def gate_reasons(
    row: dict,
    thresholds: dict,
    modelled: list[float],
    window_end: float | None,
    *,
    level: str = "on",
    projection: list[dict] | None = None,
    receipt_kind: str | None = None,
) -> tuple[bool, dict]:
    """Whether one refused verdict row's failures are all waivable for a final flight at ``level``
    (``reprojection`` or ``on``), with the measures. ``projection``: the case's per-picture rows
    (``measurement.native_projection``) for the missed bounce's track witness; ``receipt_kind``: the
    flight's ball-track terminal receipt (``observation_scope.terminal_track_endpoint.kind``)."""
    from cv.pipeline import s6_terminal_latent_grounds as latent

    failures = list(row.get("failures") or [])
    rms_limit = float(thresholds.get("flight_reprojection_rms_limit_px") or DEFAULT_RMS_LIMIT_PX)
    directional = float(
        thresholds.get("directional_only_waiver_px") or DEFAULT_DIRECTIONAL_WAIVER_PX
    )
    tolerance = float(thresholds.get("bounce_uncertainty_frames") or DEFAULT_BOUNCE_FRAMES)
    supplied = sorted(
        float(w["supplied_frame"])
        for w in row.get("bounce_witness") or []
        if w.get("supplied_frame") is not None
    )
    measures = {
        "failures": failures,
        "in_flight_rms_px": _in_flight_rms(row),
        "gate_rms_px": row.get("reprojection_rms_px"),
        "max_window_px": row.get("maximum_window_rms_px"),
        "supplied_bounces": supplied,
        "modelled_bounces": sorted(modelled),
        "end_frame": float(row["end_frame"]),
        "window_end": window_end,
        "level": level,
        "receipt_kind": receipt_kind,
    }
    why = []
    if not failures:
        why.append("no_failure")
    if any(f not in WAIVABLE for f in failures):
        why.append("unwaivable_failure")
    if row.get("role") == "serve":
        why.append("serve")
    if REPROJECTION in failures and (
        measures["in_flight_rms_px"] is None or float(measures["in_flight_rms_px"]) > rms_limit
    ):
        why.append("in_flight_rms")
    if DIRECTIONAL in failures:
        if REPROJECTION not in failures and BOUNCE_COUNT not in failures:
            why.append("directional_alone")
        if measures["max_window_px"] is None or float(measures["max_window_px"]) > directional:
            why.append("directional_rms")
    if BOUNCE_COUNT in failures:
        model = sorted(modelled)
        matched = all(any(abs(m - s) <= tolerance for m in model) for s in supplied)
        last = supplied[-1] + tolerance if supplied else float(row["start_frame"])
        extra = [m for m in model if m > last]
        if level != "on":
            why.append("bounce_count_not_in_level")
        if not matched or len(model) - len(supplied) != 1 or len(extra) != 1:
            why.append("bounce_count_shape")
        if window_end is not None and float(row["end_frame"]) >= window_end - WINDOW_END_FRAMES:
            why.append("window_end")
        if receipt_kind in latent.KINDS:
            why.append("latent_rule_covers")
        witness = (
            latent.track_evidence(
                projection or [], float(row["start_frame"]), float(row["end_frame"]), extra[0]
            )
            if len(extra) == 1
            else None
        )
        measures["track_witness"] = witness
        if not (
            witness
            and witness["pictures_after"] >= latent.TRACK_PICTURES
            and witness["rms_after_px"] is not None
            and witness["rms_after_px"] <= latent.TRACK_RMS_PX
        ):
            why.append("no_track_witness")
    return not why, {**measures, "refused": why}


def _final(result: dict) -> tuple[int, dict, dict] | None:
    """(position, top-level verdict row, detailed row) of the result's last flight, or None."""
    rows = _ordered((result.get("verdict") or {}).get("flights"))
    if not rows:
        return None
    top = rows[-1]
    component = top.get("component_index")
    detail = top
    if component is not None:
        for c in result.get("component_results") or []:
            if c.get("component_index") == component:
                local = _ordered(((c.get("result") or {}).get("verdict") or {}).get("flights"))
                index = int(top.get("flight_index", len(local) - 1))
                if 0 <= index < len(local):
                    detail = local[index]
    return len(rows) - 1, top, detail


def _modelled(result: dict, top: dict) -> list[float]:
    from cv.pipeline import s6_emitted_states

    dense = s6_emitted_states.dense_states(result)
    component, index = top.get("component_index"), int(top.get("flight_index", 0))
    state = dense.get((component, index, False)) or next(
        (v for k, v in dense.items() if k[0] == component and k[1] == index), None
    )
    return [float(b["frame"]) for b in (state or {}).get("bounces") or []]


def _thresholds(result: dict, detail: dict) -> dict:
    for holder in (result.get("verdict") or {}, detail):
        if isinstance(holder.get("thresholds"), dict):
            return holder["thresholds"]
    for c in result.get("component_results") or []:
        thresholds = ((c.get("result") or {}).get("verdict") or {}).get("thresholds")
        if isinstance(thresholds, dict):
            return thresholds
    return {}


def _holder(result: dict, top: dict) -> dict:
    """The (component) result that fitted the last flight: its projection rows and observation scope."""
    component = top.get("component_index")
    if component is not None:
        for c in result.get("component_results") or []:
            if c.get("component_index") == component and c.get("result"):
                return c["result"]
    return result


def gate_waivable(result: dict, level: str | None = None) -> dict | None:
    """Gate part of the waiver on one S6 result: the measures when its last flight is the only refused flight
    and every failure is waivable at ``level`` (default: the switch; ``gate_reasons``), else None. Reads no
    terminal evidence."""
    from cv.pipeline import s6_terminal_latent_grounds as latent

    level = mode() if level is None else level
    if level == "off":
        return None
    found = _final(result)
    if found is None:
        return None
    position, top, detail = found
    rows = _ordered((result.get("verdict") or {}).get("flights"))
    if top.get("accepted") or not all(r.get("accepted") for r in rows[:position]):
        return None
    holder = _holder(result, top)
    scope = (holder.get("context") or {}).get("observation_scope") or {}
    ok, measures = gate_reasons(
        detail,
        _thresholds(result, detail),
        _modelled(result, top),
        latent.window_end(result),
        level=level,
        projection=(holder.get("measurement") or {}).get("native_projection") or [],
        receipt_kind=(scope.get("terminal_track_endpoint") or {}).get("kind"),
    )
    return measures if ok else None


def component_waivable(plan: dict, record: dict, level: str | None = None) -> bool:
    """Stitch eligibility: ``record`` (a ``component_results`` entry) is the plan's last component and its only
    refusal is a gate-waivable final flight."""
    if record.get("component_index") != len(plan.get("components") or []) - 1:
        return False
    holder = dict(record.get("result") or {})
    if not holder:
        return False
    return gate_waivable(holder, level) is not None


def _accept(verdict: dict, start: float) -> None:
    for row in verdict.get("flights") or []:
        if abs(float(row["start_frame"]) - start) <= 1e-6:
            row["accepted"] = True
    accepted = [
        int(r.get("original_flight_index", r.get("flight_index", i)) or 0)
        for i, r in enumerate(_ordered(verdict.get("flights")))
        if r.get("accepted")
    ]
    if "accepted_flight_count" in verdict:
        verdict["accepted_flight_count"] = len(accepted)
    if "accepted_flight_indices" in verdict:
        verdict["accepted_flight_indices"] = accepted
    if "rejected_flight_indices" in verdict:
        verdict["rejected_flight_indices"] = [
            i for i in verdict["rejected_flight_indices"] if i not in accepted
        ]


def amend(result: dict, terminal_arms=None, level: str | None = None) -> tuple[dict | None, dict]:
    """(amended copy or None, receipt). The copy has the last flight accepted with a ``terminal_waiver``
    receipt on its verdict row(s) when ``gate_waivable`` holds AND the strict reading of the amended fit names a
    ``WAIVER_TERMINALS`` ending. ``terminal_arms``: the run's post-fit arms (default ``TENNIS_TERMINAL_EVIDENCE``),
    restricted to ``READ_ARMS``."""
    from cv.pipeline import complete_point_strict as strict
    from cv.pipeline import terminal_evidence

    measures = gate_waivable(result, level)
    if measures is None:
        return None, {"schema": SCHEMA, "waived": False, "reason": "not_gate_waivable"}
    _, top, _ = _final(result)
    start = float(top["start_frame"])
    amended = deepcopy(result)
    _accept(amended.get("verdict") or {}, start)
    component = top.get("component_index")
    for c in amended.get("component_results") or []:
        if component is not None and c.get("component_index") == component and c.get("result"):
            local = _ordered((c["result"].get("verdict") or {}).get("flights"))
            if local:
                _accept(c["result"]["verdict"], float(local[-1]["start_frame"]))
    arms = terminal_evidence.arms() if terminal_arms is None else frozenset(terminal_arms)
    chain = strict.chain_from_result(
        amended, terminal_arms=tuple(a for a in arms if a in READ_ARMS)
    )
    terminal = chain.get("terminal")
    receipt = {"schema": SCHEMA, "terminal": terminal, **measures}
    if terminal not in WAIVER_TERMINALS:
        return None, {**receipt, "waived": False, "reason": "no_waiver_terminal"}
    receipt = {**receipt, "waived": True}
    for row in (amended.get("verdict") or {}).get("flights") or []:
        if abs(float(row["start_frame"]) - start) <= 1e-6:
            row[RECEIPT_FIELD] = receipt
    holders = [amended]
    for c in amended.get("component_results") or []:
        if component is not None and c.get("component_index") == component and c.get("result"):
            local = _ordered((c["result"].get("verdict") or {}).get("flights"))
            if local:
                local[-1][RECEIPT_FIELD] = receipt
            holders.append(c["result"])
    for holder in holders:
        bind(holder)
    return amended, receipt


def value_sha256(value) -> str:
    """The exporter's value digest (``export_local_s6.value_sha256``)."""
    import hashlib

    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


BINDING_FIELD = "terminal_waiver_binding"
BINDING_SCHEMA = "s6_terminal_waiver_binding_v1"


def bind(holder: dict) -> None:
    """Hash-chain an amended verdict to the S6 invocation's own binding: the invocation's verdict digest
    (``final_state_binding.sha256.verdict``, left unchanged) and the amended verdict's digest. The exporter
    (``waived_verdict_ok``) accepts a verdict that differs from the invocation binding only through this."""
    binding = (holder.get("final_state_binding") or {}).get("sha256") or {}
    if "verdict" not in binding or not isinstance(holder.get("verdict"), dict):
        return
    holder[BINDING_FIELD] = {
        "schema": BINDING_SCHEMA,
        "unwaived_verdict_sha256": (holder.get(BINDING_FIELD) or {}).get("unwaived_verdict_sha256")
        or binding["verdict"],
        "verdict_sha256": value_sha256(holder["verdict"]),
    }


def waived_verdict_ok(result: dict) -> bool:
    """True when ``result``'s verdict is a recorded terminal waiver of the verdict its invocation bound."""
    record = result.get(BINDING_FIELD) or {}
    binding = (result.get("final_state_binding") or {}).get("sha256") or {}
    return bool(
        record.get("schema") == BINDING_SCHEMA
        and record.get("unwaived_verdict_sha256") == binding.get("verdict")
        and record.get("verdict_sha256") == value_sha256(result.get("verdict"))
    )


def amend_file(path: Path, terminal_arms=None, level: str | None = None) -> dict:
    """Amend one ``result.json`` in place (atomic rename); the original is kept as ``result.unwaived.json``.
    Idempotent: a result already amended (an ``unwaived`` copy beside it) is read back, not amended twice."""
    path = Path(path)
    original = path.with_name("result.unwaived.json")
    if original.is_file():
        return {"schema": SCHEMA, "waived": True, "reason": "already_amended"}
    result = json.loads(path.read_text())
    amended, receipt = amend(result, terminal_arms, level)
    if amended is None:
        return receipt
    tmp = path.with_name(f".result.waiver.{os.getpid()}.json")
    tmp.write_text(json.dumps(amended, default=str) + "\n")
    os.replace(path, original)
    os.replace(tmp, path)
    return receipt


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rebind_amended(out: Path) -> int:
    """First-fit result bindings (``fit/summary.json``) of amended results: the exporter verifies each first
    fit against its recorded sha256, so a binding whose file now holds the amended verdict (a
    ``result.unwaived.json`` beside it with the recorded sha256) gets the amended file's sha256; the original
    stays in ``unwaived_sha256``. Idempotent; returns the number of bindings changed."""
    from cv.pipeline import event_beam

    summary_path = Path(out) / "fit" / "summary.json"
    if not summary_path.is_file():
        return 0
    summary = json.loads(summary_path.read_text())
    changed = 0

    def visit(node):
        nonlocal changed
        if isinstance(node, dict):
            if isinstance(node.get("path"), str) and isinstance(node.get("sha256"), str):
                path = Path(event_beam._resolve(node))
                original = path.with_name("result.unwaived.json")
                if path.name == "result.json" and original.is_file():
                    unwaived = _sha256(original)
                    if unwaived in (node["sha256"], node.get("unwaived_sha256")):
                        current = _sha256(path)
                        if node["sha256"] != current:
                            node["unwaived_sha256"] = unwaived
                            node["sha256"] = current
                            changed += 1
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(summary)
    if changed:
        tmp = summary_path.with_name(f".summary.waiver.{os.getpid()}.json")
        tmp.write_text(json.dumps(summary, indent=2) + "\n")
        os.replace(tmp, summary_path)
    return changed


def reamend_tree(out: Path, terminal_arms=None, level: str | None = None) -> int:
    """Recompute every amended result under ``out`` from its preserved ``result.unwaived.json`` (the
    amendment is deterministic), so results written by an earlier version of this module carry the current
    receipt and binding; then ``rebind_amended``. Returns the number of results rewritten."""
    rewritten = 0
    for original in Path(out).rglob("result.unwaived.json"):
        amended, _ = amend(json.loads(original.read_text()), terminal_arms, level)
        if amended is None:
            continue
        path = original.with_name("result.json")
        text = json.dumps(amended, default=str) + "\n"
        if path.read_text() != text:
            tmp = path.with_name(f".result.waiver.{os.getpid()}.json")
            tmp.write_text(text)
            os.replace(tmp, path)
            rewritten += 1
    rebind_amended(out)
    return rewritten


def product_waive(out: Path, finals: list[tuple[str, Path | None]]) -> dict:
    """``TENNIS_S6_TERMINAL_WAIVER=on`` in the product runner, after the beam step's stitch: amend every
    attempt's final result. ``finals``: (attempt key, final stage folder). Writes ``terminal_waiver/WAIVER.json``."""
    decisions = {}
    for key, folder in finals:
        path = None if folder is None else Path(folder) / "result.json"
        if path is None or not path.is_file():
            continue
        try:
            decisions[key] = amend_file(path)
        except (KeyError, ValueError, TypeError) as error:
            decisions[key] = {"schema": SCHEMA, "waived": False, "reason": f"error: {error}"[:200]}
        decisions[key]["result"] = str(path)
    summary = {
        "schema": SCHEMA,
        "switch": SWITCH,
        "level": mode(),
        "rebound_first_fit_bindings": rebind_amended(out),
        "attempts": len(decisions),
        "waived": sum(bool(d.get("waived")) for d in decisions.values()),
        "gate_waivable": sum(d.get("reason") != "not_gate_waivable" for d in decisions.values()),
        "decisions": {k: v for k, v in decisions.items() if v.get("reason") != "not_gate_waivable"},
    }
    target = Path(out) / "terminal_waiver" / "WAIVER.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=1, default=str) + "\n")
    return summary
