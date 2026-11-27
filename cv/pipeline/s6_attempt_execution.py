"""Execute one shared S6 attempt row, with component orchestration and seed-failure fallback.

The per-attempt dispatch used by the labeled harness (cv.validation.run_labeled_s6) and by
the automatic broadcast backend, so production component policy runs identically in both.
Writes ``<output>/jobs/<key>.json``, ``<output>/logs/<key>.log`` and the case under
``<output>/cases/<key>/`` (``result.json``, plus ``component_plan.json`` for component runs).

GPU-fit CPU retry (``TENNIS_S6_GPU_FIT_CPU_RETRY``, default off; gpu-parity 2026-10-27): with
``TENNIS_S6_GPU_FIT=on``, a worker that dies of numerical seed death (the GPU float32 walk can
leave every refine start without complete observation support, a solution-space difference the
CPU walk does not share) is run once more with the GPU fit off for that attempt only (``cpu``)
or with only the GPU structure-aware walk off (``walk``), under the attempt's remaining budget
capped by ``TENNIS_S6_GPU_FIT_CPU_RETRY_SECONDS`` (default 1200). The failed GPU case is kept as
``cases/<key>__gpu_fit_failure`` and the result carries a ``gpu_fit_cpu_retry`` receipt. The
retry runs before the component seed-failure fallback, which still sees a retry that also dies.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from cv.pipeline import s6_labeled_stage as stage
from cv.pipeline import s6_stage_forkserver as forkserver
from cv.pipeline import s6_work_clock as work_clock


def failure(row: dict, status: str, reason: str) -> dict:
    return {
        "key": row["key"],
        "surface": row["surface"],
        "status": status,
        "reason": reason,
        "declared_flights": row["declared_flights"],
        "verdict": {"complete_point": False, "accepted_flight_count": 0, "flight_count": 0},
    }


GPU_FIT_CPU_RETRY_ENV = "TENNIS_S6_GPU_FIT_CPU_RETRY"
GPU_FIT_CPU_RETRY_SECONDS_ENV = "TENNIS_S6_GPU_FIT_CPU_RETRY_SECONDS"
#: Environment overrides of the retried worker, per switch value.
GPU_FIT_CPU_RETRY_OVERRIDES = {
    "cpu": {"TENNIS_S6_GPU_FIT": "off"},
    "walk": {"TENNIS_S6_GPU_FIT_WALK": "off"},
}


def gpu_fit_cpu_retry_mode(result: dict, env: dict) -> str | None:
    """The retry switch value when this failed worker qualifies for a CPU retry, else None."""
    from cv.experiments.connected_shooting import candidate_attempts as attempts

    mode = env.get(GPU_FIT_CPU_RETRY_ENV, "off")
    if mode == "off":
        return None
    if mode not in GPU_FIT_CPU_RETRY_OVERRIDES:
        raise ValueError(f"{GPU_FIT_CPU_RETRY_ENV} must be off, cpu or walk")
    if env.get("TENNIS_S6_GPU_FIT", "off") != "on" or result.get("status") != "execution_failed":
        return None
    if mode == "walk" and env.get("TENNIS_S6_GPU_FIT_WALK", "on") != "on":
        return None
    reason = str(result.get("reason") or "")
    if attempts.is_fatal_attempt_failure(reason):
        return None
    return mode if any(m in reason for m in attempts.NUMERICAL_SEED_DEATH_MARKERS) else None


def _run_worker(row: dict, command: list[str], log: Path, env: dict, timeout: float) -> dict:
    destination = Path(command[-1])
    with log.open("w") as stream:
        process = forkserver.popen(command, stream=stream, log=log, env=env, start_new_session=True)
        try:
            # With work budgets the kill stays a real-time safety net, not the budget.
            returncode = process.wait(timeout=timeout * work_clock.kill_factor())
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            return failure(row, "timeout", f"shared per-attempt budget {timeout:g}s exhausted")
    path = destination / "result.json"
    if returncode == 0 and path.is_file():
        return json.loads(path.read_text())
    lines = log.read_text().splitlines()
    detail = lines[-1][:1000] if lines else "no diagnostic output"
    return failure(row, "execution_failed", f"worker exit {returncode}: {detail}")


def _pose_abstain_retry(
    row: dict, output: Path, policy: dict, env: dict, first: dict, timeout: float, started: float
) -> dict:
    """TENNIS_S6_CONTRACT_RECOVERY=pose: one re-run on the existing no-pose path."""
    key = row["key"]
    destination = output / "cases" / key
    stash = output / "cases" / f"{key}__pose_absent_failure"
    if stash.exists():
        shutil.rmtree(stash)
    if destination.exists():
        destination.rename(stash)
    log = output / "logs" / f"{key}.log"
    if log.exists():
        log.rename(log.with_name(f"{key}__pose_absent_failure.log"))
    retry_policy = {**policy, "missing_player_position": "abstain"}
    job = output / "jobs" / f"{key}__pose_abstain.json"
    # Same job document as the first run, with only the pose policy changed.
    first_job = json.loads((output / "jobs" / f"{key}.json").read_text())
    stage.save(job, {**first_job, "policy": retry_policy})
    command = [
        sys.executable,
        "-m",
        "cv.pipeline.s6_labeled_stage",
        "--job",
        str(job),
        "--output",
        str(destination),
    ]
    first_seconds = time.monotonic() - started
    retry_started = time.monotonic()
    result = _run_worker(row, command, log, env, max(1.0, timeout - first_seconds))
    result["contract_recovery"] = {
        "class": "pose",
        "route": "missing_player_position=abstain",
        "first_status": first.get("status"),
        "first_reason": first.get("reason"),
        "first_wall_seconds": first_seconds,
        "retry_wall_seconds": time.monotonic() - retry_started,
        "status": result.get("status"),
        "accepted_flight_count": (result.get("verdict") or {}).get("accepted_flight_count"),
        "failed_case": str(stash.relative_to(output)) if stash.exists() else None,
        # The one declared policy delta, bound to the retry job by hash so portal export can
        # accept exactly this change and nothing else.
        "policy_delta": {"missing_player_position": "abstain"},
        "job": {
            "path": str(job.relative_to(output)),
            "sha256": hashlib.sha256(job.read_bytes()).hexdigest(),
        },
    }
    return result


def execute(row: dict, output: Path, policy: dict, timeout: float) -> dict:
    component_started = (
        work_clock.now("execute") if policy.get("contact_components", "off") != "off" else None
    )
    try:
        _, packet = stage.validated_row(row)
    except (ValueError, KeyError, FileNotFoundError) as error:
        result = failure(row, "preparation_failed", str(error))
        stage.save(output / "cases" / row["key"] / "result.json", result)
        return result
    if policy.get("contact_components", "off") == "unresolved_ending":
        from cv.pipeline import s6_component_scope, s6_component_orchestration

        if not s6_component_scope.active(packet["attempts"][0]):
            try:
                return s6_component_orchestration.run_source(
                    row, output, policy, timeout, execute=execute, started=component_started
                )
            except (ValueError, KeyError, FileNotFoundError) as error:
                result = failure(row, "component_source_failed", str(error))
                stage.save(output / "cases" / row["key"] / "result.json", result)
                return result
    job = output / "jobs" / f"{row['key']}.json"
    stage.save(
        job,
        {
            "row": row,
            "policy": policy,
            **({"timeout_seconds": timeout} if component_started is not None else {}),
        },
    )
    destination = output / "cases" / row["key"]
    log = output / "logs" / f"{row['key']}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    command = [
        sys.executable,
        "-m",
        "cv.pipeline.s6_labeled_stage",
        "--job",
        str(job),
        "--output",
        str(destination),
    ]
    started, budget_started = time.monotonic(), work_clock.now("execute")
    result = _run_worker(row, command, log, env, timeout)
    retry_mode = gpu_fit_cpu_retry_mode(result, env)
    if retry_mode is not None:
        first_seconds = time.monotonic() - started
        cap = float(env.get(GPU_FIT_CPU_RETRY_SECONDS_ENV, "1200"))
        retry_timeout = max(1.0, min(cap, timeout - first_seconds))
        stash = output / "cases" / f"{row['key']}__gpu_fit_failure"
        if stash.exists():
            shutil.rmtree(stash)
        if destination.exists():
            destination.rename(stash)
        if log.exists():
            log.rename(log.with_name(f"{log.stem}__gpu_fit_failure.log"))
        overrides = GPU_FIT_CPU_RETRY_OVERRIDES[retry_mode]
        retry_started = time.monotonic()
        first = result
        result = _run_worker(row, command, log, {**env, **overrides}, retry_timeout)
        result["gpu_fit_cpu_retry"] = {
            "mode": retry_mode,
            "overrides": overrides,
            "first_status": first.get("status"),
            "first_reason": first.get("reason"),
            "first_wall_seconds": first_seconds,
            "retry_timeout_seconds": retry_timeout,
            "retry_wall_seconds": time.monotonic() - retry_started,
            "status": result.get("status"),
            "accepted_flight_count": (result.get("verdict") or {}).get("accepted_flight_count"),
            "failed_case": str(stash.relative_to(output)) if stash.exists() else None,
        }
    from cv.pipeline import s6_contract_recovery as recovery

    if result.get("status") == "execution_failed" and recovery.pose_retry(
        result.get("reason", ""), policy, env
    ):
        result = _pose_abstain_retry(row, output, policy, env, result, timeout, started)
    result["wall_seconds"] = time.monotonic() - started
    # Work budgets: the worker's own clock units join this process's clock (deterministic).
    work_clock.advance(float((result.get("work_clock") or {}).get("units", 0)), "worker")
    if component_started is not None:
        result["execution_timeout_seconds"] = timeout
    from cv.experiments.connected_shooting import candidate_attempts as attempts

    if attempts.should_fallback_to_components(result.get("reason", ""), policy):
        from cv.pipeline import s6_component_orchestration, s6_component_scope
        from cv.pipeline import s6_contact_components as components
        from cv.pipeline import s6_contact_prefix_scope as prefix

        packet = json.loads(stage.resolve(row["packet"]).read_text())
        first_reason = result.get("reason", "")
        # A no-pose retry that then died numerically keeps its receipt through the unchanged
        # seed-failure fallback (no contract inventory field, no hold).
        pose_receipt = result.get("contract_recovery")
        if not s6_component_scope.active(packet["attempts"][0]):
            stash = output / "cases" / f"{row['key']}__whole_point_seed_failure"
            if destination.exists():
                if stash.exists():
                    raise ValueError("seed-failure stash already present")
                destination.rename(stash)
            remaining = max(1.0, timeout - (work_clock.now("execute") - budget_started))
            fallback_policy = dict(policy)
            fallback_policy["contact_components"] = components.MODE
            if fallback_policy.get("contact_prefix_scope", "off") == "off":
                fallback_policy["contact_prefix_scope"] = prefix.UNRESOLVED_ENDING
            try:
                result = s6_component_orchestration.run_source(
                    row,
                    output,
                    fallback_policy,
                    remaining,
                    execute=execute,
                    # The orchestrator measures elapsed time on the budget clock, so it gets
                    # the budget-clock start (mixing in time.monotonic() broke work budgets).
                    started=budget_started if component_started is None else component_started,
                    source_packet=components.as_unresolved_source(
                        packet, recovery.component_class(first_reason)
                    ),
                    seed_failure=str(result.get("reason") or "no completed candidate"),
                    whole_point=result,
                )
                receipt = recovery.component_receipt(first_reason)
                if receipt:
                    result.update(receipt)
                    result = recovery.hold_unknown_origin(result)
                elif pose_receipt:
                    result["contract_recovery"] = {**pose_receipt, "then": "seed_failure_fallback"}
                result["wall_seconds"] = time.monotonic() - started
            except (ValueError, KeyError, FileNotFoundError, TypeError) as error:
                if stash.exists() and not destination.exists():
                    stash.rename(destination)
                result["seed_failure_fallback"] = {
                    "status": "unavailable",
                    "reason": str(error),
                }
    stage.save(destination / "result.json", result)
    return result
