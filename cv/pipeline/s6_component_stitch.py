"""Default-off joint refit of adjacent accepted contact components (complete-point stitch).

Why (owner 2026-10-27): a complete point is every flight from the serve to the ending in ONE
connected fit. ``s6_contact_components.prepare`` deliberately makes a flight that closes on a
ball-track terminal its own component, and a whole-point seed can fail on the final flight,
so many attempts are fitted as separate pieces that each pass (frame-joined, but with 0.4-2 m
between the pieces' shared contact). The stitch refits every maximal run of adjacent
components whose flights were ALL accepted as one component, over exactly the members'
original events, ending on the last member's right boundary. The acceptance rules are
unchanged (``per_flight_acceptance``); the joint fit adds the constraint that the pieces meet.
When the stitched verdict accepts every flight it replaces the members; otherwise the members
stay as they were. Frame-joined components are never counted as one fit.

Switch ``TENNIS_S6_STITCH``: ``off`` (default, rollback) or ``on``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

from cv.experiments.connected_shooting.labeled_event_occurrence import record_hash
from cv.pipeline import s6_component_orchestration as orchestration
from cv.pipeline import s6_component_scope as scope
from cv.pipeline import s6_contact_components as preparation
from cv.pipeline import s6_labeled_stage as stage

SWITCH = "TENNIS_S6_STITCH"
MODES = ("off", "on")
SCHEMA = "s6_component_stitch_run_v1"


def mode(environ=None) -> str:
    value = (os.environ if environ is None else environ).get(SWITCH, "off")
    if value not in MODES:
        raise ValueError(f"{SWITCH} must be one of {MODES}, not {value!r}")
    return value


def _all_accepted(record: dict) -> bool:
    verdict = (record.get("result") or {}).get("verdict") or {}
    flights = verdict.get("flights") or []
    return bool(flights) and all(f.get("accepted") for f in flights)


def stitch_runs(plan: dict, component_results: list[dict]) -> list[tuple[int, int]]:
    """Maximal runs (first, last) of >= 2 adjacent components, every flight accepted."""
    from cv.pipeline import s6_terminal_waiver as waiver

    waive = waiver.mode() != "off"
    accepted = {
        r["component_index"]
        for r in component_results
        if _all_accepted(r) or (waive and waiver.component_waivable(plan, r))
    }
    runs: list[tuple[int, int]] = []
    start = None
    for index in range(len(plan["components"]) + 1):
        joined = (
            start is not None
            and index < len(plan["components"])
            and index in accepted
            and _joins(plan, index - 1, index)
        )
        if joined:
            continue
        if start is not None and index - 1 > start:
            runs.append((start, index - 1))
        start = index if index < len(plan["components"]) and index in accepted else None
    return runs


def _joins(plan: dict, a: int, b: int) -> bool:
    try:
        preparation.stitch_component(plan, a, b)
    except ValueError:
        return False
    return True


def source_packet(row: dict, case: Path, plan: dict) -> dict:
    """The exact packet the plan was prepared from (row packet, seed-failure copy, the
    abstained-scope route's viewed packet, or inventory)."""
    want = plan["source_bindings"]["packet"]
    candidates = []
    for name in ("seed_failure_source_packet.json", orchestration.VIEWED_PACKET):
        if (case / name).is_file():
            candidates.append(json.loads((case / name).read_text()))
    packet = json.loads(stage.resolve(row["packet"]).read_text())
    candidates.append(packet)
    try:
        candidates.append(preparation.as_unresolved_source(deepcopy(packet)))
    except ValueError:
        pass
    for candidate in candidates:
        if record_hash(candidate) == want:
            return candidate
    raise ValueError("no packet matches the component plan's source binding")


def run(
    case: Path,
    execute: Callable[[dict, Path, dict, float], dict],
    *,
    timeout: float | None = None,
    output: Path | None = None,
) -> dict:
    """Stitch every eligible run of one component source case directory.

    ``case``: ``.../cases/<key>`` holding ``component_plan.json``, ``component_budget.json``,
    ``component_execution.json`` and ``result.json``. Writes under ``output`` (default
    ``case/stitch``) and returns one record per run with the stitched result.
    """
    output = output or case / "stitch"
    execution = json.loads((case / "component_execution.json").read_text())
    plan = json.loads((case / "component_plan.json").read_text())
    budget = json.loads((case / "component_budget.json").read_text())
    result = json.loads((case / "result.json").read_text())
    row, policy = execution["row"], execution["policy"]
    packet = source_packet(row, case, plan)
    labels = json.loads(stage.resolve(row["labels"]).read_text())
    cameras = json.loads(stage.resolve(row["cameras"]).read_text())
    from cv.pipeline import s6_terminal_waiver as waiver

    records = []
    for first, last in stitch_runs(plan, result.get("component_results") or []):
        name = f"{first}_{last}"
        child_packet, child_labels = scope.bind_stitch(plan, packet, labels, cameras, first, last)
        input_dir = output / "inputs" / name
        stage.save(input_dir / "labels.json", child_labels)
        label_record = orchestration._record(input_dir / "labels.json")
        child_packet["external_label_binding"] = dict(record=label_record)
        stage.save(input_dir / "packet.json", child_packet)
        stage.save(output / "component_plan.json", plan)
        members = list(range(first, last + 1))
        flights = [i for m in members for i in plan["components"][m]["original_flight_indices"]]
        child_row = (
            deepcopy(row)
            | dict(
                key=f"{row['key']}__stitch_{name}",
                labels=label_record,
                packet=orchestration._record(input_dir / "packet.json"),
                declared_flights=None
                if row.get("observation_origin") == "automatic"
                else len(flights),
            )
            | orchestration._child_producer(
                row,
                input_dir,
                output / "component_plan.json",
                {"component_index": first, "stitch_members": members},
            )
        )
        allocation = orchestration.stitched_allocation(budget, first, last)
        recipe = orchestration.stitch_child_policy(policy, child_packet, budget, first, allocation)
        # The exporter's manifest, as the orchestration writes one per component.
        manifest_path = input_dir / "manifest.json"
        stage.save(
            manifest_path,
            dict(
                schema="labeled_s6_observations_v1",
                rows=[child_row],
                policy=recipe,
                source_row=deepcopy(row),
                source_plan=orchestration._record(output / "component_plan.json"),
            ),
        )
        cap = float(allocation["wall_seconds"] if timeout is None else timeout)
        try:
            stitched = execute(child_row, output / "runs" / name, recipe, cap)
        except Exception as error:  # a failed stitch keeps the members
            stitched = dict(status="execution_failed", verdict={}, reason=f"{error}")
        verdict = stitched.get("verdict") or {}
        rows = verdict.get("flights") or []
        result_path = output / "runs" / name / "cases" / child_row["key"] / "result.json"
        waived = None
        if (
            waiver.mode() != "off"
            and rows
            and not all(f.get("accepted") for f in rows)
            and result_path.is_file()
        ):
            # Final-flight terminal waiver (default off): the stitched run's last flight.
            waived = waiver.amend_file(result_path)
            if waived.get("waived"):
                verdict = json.loads(result_path.read_text()).get("verdict") or {}
                rows = verdict.get("flights") or []
        records.append(
            dict(
                schema=SCHEMA,
                members=members,
                original_flight_indices=flights,
                status=stitched.get("status"),
                reason=stitched.get("reason"),
                accepted_all=len(rows) == len(flights) and all(f.get("accepted") for f in rows),
                accepted_flights=sum(bool(f.get("accepted")) for f in rows),
                flights=len(flights),
                # Declared by the stitched contract (``stitch_component``), never left implicit.
                complete_original_source=preparation.stitch_component(plan, first, last)[
                    "complete_original_source"
                ],
                manifest_path=str(manifest_path),
                result_path=str(result_path),
                **({"terminal_waiver": waived} if waived is not None else {}),
            )
        )
    stage.save(output / "STITCH.json", dict(schema=SCHEMA, case=str(case), runs=records))
    return dict(schema=SCHEMA, runs=records)


def covering_run(case: Path, record: dict) -> dict | None:
    """The stitched run that replaces the attempt's fit: one run over EVERY original slot,
    every flight accepted, no unresolved slot (else the members stay)."""
    plan = json.loads((case / "component_plan.json").read_text())
    if any(s["status"] == "unresolved" for s in plan["original_slots"]):
        return None
    for run_record in record.get("runs") or []:
        if (
            run_record["accepted_all"]
            and run_record["original_flight_indices"] == list(range(plan["original_slot_count"]))
            and run_record.get("complete_original_source") is True
        ):
            return run_record
    return None


def _product_job(key: str, folder: str, out: str) -> tuple[str, dict]:
    """One attempt's stitch in a product worker (module-level so a spawn pool can run it)."""
    from cv.pipeline import s6_attempt_execution

    try:
        record = run(Path(folder), s6_attempt_execution.execute, output=Path(out) / "stitch" / key)
    except (ValueError, KeyError, FileNotFoundError) as error:
        return key, {"error": f"{type(error).__name__}: {error}", "runs": []}
    return key, record


def product_stitch(out: Path, finals: list[tuple[str, Path | None]], pool) -> dict:
    """``TENNIS_S6_STITCH=on`` in the product runner: stitch each attempt's final case.

    ``finals``: (attempt key, final stage folder) after first fit, refit and beam; ``pool``:
    the step's attempt executor. Writes ``out/stitch/<key>/`` and ``out/stitch/STITCH.json``
    ({key: the replacing run or null}).
    """
    jobs = [
        (key, folder)
        for key, folder in finals
        if folder is not None and (folder / "component_plan.json").is_file()
    ]
    records = (
        dict(
            pool.map(
                _product_job,
                [k for k, _ in jobs],
                [str(f) for _, f in jobs],
                [str(out)] * len(jobs),
            )
        )
        if jobs
        else {}
    )
    replacing = {}
    for key, folder in jobs:
        chosen = covering_run(folder, records.get(key) or {})
        if chosen is not None:
            result = Path(chosen["result_path"])
            chosen = dict(
                chosen, job=str(result.parents[2] / "jobs" / f"{result.parent.name}.json")
            )
        replacing[key] = chosen
    summary = dict(
        schema=SCHEMA,
        switch=SWITCH,
        attempts=len(jobs),
        runs=sum(len((records.get(k) or {}).get("runs") or []) for k, _ in jobs),
        replaced=sum(v is not None for v in replacing.values()),
        replacing=replacing,
        errors={k: r["error"] for k, r in records.items() if r.get("error")},
    )
    stage.save(out / "stitch" / "STITCH.json", summary)
    return summary
