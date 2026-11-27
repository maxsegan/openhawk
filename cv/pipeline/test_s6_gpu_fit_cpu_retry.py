"""TENNIS_S6_GPU_FIT_CPU_RETRY: a GPU-fit worker's numerical seed death is retried on the CPU."""

import json

import pytest

from cv.pipeline import s6_attempt_execution as execution

SIGNATURE = (
    "worker exit 1: cv.experiments.connected_shooting.candidate_attempts.CandidateFailure: "
    "no completed candidate after 20 numerical failures"
)
ROW = {"key": "k__AA", "surface": "clay", "declared_flights": 3, "packet": "p"}


def _run(tmp_path, monkeypatch, env, first_reason=SIGNATURE):
    monkeypatch.setattr(execution.stage, "validated_row", lambda row: (None, {"attempts": [{}]}))
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    calls = []

    def worker(row, command, log, worker_env, timeout):
        calls.append(
            {k: worker_env.get(k) for k in ("TENNIS_S6_GPU_FIT", "TENNIS_S6_GPU_FIT_WALK")}
        )
        log.write_text("x\n")
        destination = execution.Path(command[-1])
        destination.mkdir(parents=True, exist_ok=True)
        if len(calls) == 1:
            return execution.failure(row, "execution_failed", first_reason)
        return {"key": row["key"], "status": "measured", "verdict": {"accepted_flight_count": 2}}

    monkeypatch.setattr(execution, "_run_worker", worker)
    result = execution.execute(dict(ROW), tmp_path, {}, 600.0)
    return result, calls


def test_cpu_retry_recovers_and_keeps_the_failed_case(tmp_path, monkeypatch) -> None:
    env = {"TENNIS_S6_GPU_FIT": "on", "TENNIS_S6_GPU_FIT_CPU_RETRY": "cpu"}
    result, calls = _run(tmp_path, monkeypatch, env)
    assert [c["TENNIS_S6_GPU_FIT"] for c in calls] == ["on", "off"]
    receipt = result["gpu_fit_cpu_retry"]
    assert receipt["mode"] == "cpu" and receipt["first_reason"] == SIGNATURE
    assert receipt["status"] == "measured" and receipt["accepted_flight_count"] == 2
    assert (tmp_path / receipt["failed_case"]).is_dir()
    assert (tmp_path / "logs/k__AA__gpu_fit_failure.log").is_file()
    saved = json.loads((tmp_path / "cases/k__AA/result.json").read_text())
    assert saved["gpu_fit_cpu_retry"]["mode"] == "cpu"


def test_walk_retry_turns_off_only_the_walk(tmp_path, monkeypatch) -> None:
    env = {"TENNIS_S6_GPU_FIT": "on", "TENNIS_S6_GPU_FIT_CPU_RETRY": "walk"}
    _, calls = _run(tmp_path, monkeypatch, env)
    assert calls[1] == {"TENNIS_S6_GPU_FIT": "on", "TENNIS_S6_GPU_FIT_WALK": "off"}


@pytest.mark.parametrize(
    "env, reason",
    [
        ({"TENNIS_S6_GPU_FIT": "on"}, SIGNATURE),  # switch off (default)
        ({"TENNIS_S6_GPU_FIT": "off", "TENNIS_S6_GPU_FIT_CPU_RETRY": "cpu"}, SIGNATURE),
        (
            {"TENNIS_S6_GPU_FIT": "on", "TENNIS_S6_GPU_FIT_CPU_RETRY": "cpu"},
            "worker exit 1: ValueError: automatic far-side player pose is absent at contact",
        ),
    ],
)
def test_no_retry(tmp_path, monkeypatch, env, reason) -> None:
    monkeypatch.delenv("TENNIS_S6_GPU_FIT_CPU_RETRY", raising=False)
    result, calls = _run(tmp_path, monkeypatch, env, first_reason=reason)
    assert len(calls) == 1 and "gpu_fit_cpu_retry" not in result
