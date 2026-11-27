"""The GPU refine hook falls back to the unchanged SLSQP when the GPU cannot be used."""

import json
import os
import pickle
from pathlib import Path

import numpy as np
import pytest

from cv.experiments.gpu_fit import gpu_fit, refine_hook

CAPTURE = Path("data/processed/gpu-fit-20260930/cap1/refine/1976090_0000.pkl")


@pytest.mark.skipif(not CAPTURE.is_file(), reason="captured refine problem not available")
def test_unusable_device_falls_back_to_cpu(monkeypatch, tmp_path):
    record = pickle.loads(CAPTURE.read_bytes())
    cpu = gpu_fit.probe(record)
    names = ("scene", "initial", "bounces", "native", "axes", "duration", "maxiter")
    call = dict(zip(names, record["args"])) | dict(record["kwargs"])
    monkeypatch.setenv("TENNIS_S6_GPU_FIT", "on")
    monkeypatch.setenv("TENNIS_S6_GPU_FIT_DEVICE", "99")
    monkeypatch.setenv("TENNIS_S6_GPU_FIT_LOG", str(tmp_path))
    result = refine_hook.solver(call)(
        cpu.cost,
        cpu.x0,
        method="SLSQP",
        bounds=list(zip(cpu.lo, cpu.hi)),
        constraints=cpu.constraints,
        options=cpu.options,
    )
    assert np.isfinite(result.fun) and result.nit >= 1
    row = next(tmp_path.glob("*.jsonl")).read_text()
    assert '"route": "cpu"' in row and "gpu_error" in row


@pytest.mark.skipif(not CAPTURE.is_file(), reason="captured refine problem not available")
def test_launches_follow_the_device_variable(monkeypatch):
    """Diagnostics (parity.compare -> evaluate) must not fall back to card 0."""
    record = pickle.loads(CAPTURE.read_bytes())
    problem = gpu_fit.pack(record, gpu_fit.probe(record))
    monkeypatch.setenv("TENNIS_S6_GPU_FIT_DEVICE", "99")
    with pytest.raises(RuntimeError):
        gpu_fit.evaluate(problem, np.zeros((1, gpu_fit.MAX_P)))


FIXED = Path(
    "data/processed/gpu-fit/fixtures/refine_v1/netcases__2113730_0003.pkl"
)


@pytest.mark.skipif(not FIXED.is_file(), reason="parity fixture not available")
@pytest.mark.skipif(
    "TENNIS_S6_GPU_FIT_DEVICE" not in os.environ,
    reason="needs an explicit GPU (TENNIS_S6_GPU_FIT_DEVICE)",
)
def test_fused_gradient_launch_is_bit_identical(monkeypatch, tmp_path):
    """One launch per SLSQP iterate returns exactly the unfused polish (fixture has a fixed variable)."""
    record = pickle.loads(FIXED.read_bytes())
    cpu = gpu_fit.probe(record)
    assert np.any(cpu.lo == cpu.hi)
    names = ("scene", "initial", "bounces", "native", "axes", "duration", "maxiter")
    call = dict(zip(names, record["args"])) | dict(record["kwargs"])
    monkeypatch.setenv("TENNIS_S6_GPU_FIT", "on")
    monkeypatch.setenv("TENNIS_S6_GPU_FIT_POLISH", "all")
    answers = {}
    for fuse in ("off", "on"):
        monkeypatch.setenv("TENNIS_S6_GPU_FIT_GRAD_FUSE", fuse)
        monkeypatch.setenv("TENNIS_S6_GPU_FIT_LOG", str(tmp_path / fuse))
        result = refine_hook.solver(call)(
            cpu.cost,
            cpu.x0,
            method="SLSQP",
            bounds=list(zip(cpu.lo, cpu.hi)),
            constraints=cpu.constraints,
            options=cpu.options,
        )
        row = json.loads(next((tmp_path / fuse).glob("*.jsonl")).read_text())
        assert "gpu_grad" in row, json.dumps(row)
        answers[fuse] = (result.x, row["gpu_grad"]["launches"])
    assert np.array_equal(answers["on"][0], answers["off"][0])
    assert answers["on"][1] < answers["off"][1]


@pytest.mark.skipif(not FIXED.is_file(), reason="parity fixture not available")
@pytest.mark.skipif(
    "TENNIS_S6_GPU_FIT_DEVICE" not in os.environ,
    reason="needs an explicit GPU (TENNIS_S6_GPU_FIT_DEVICE)",
)
def test_x0_guard_never_returns_worse_than_the_cpu_fit(monkeypatch, tmp_path):
    """X0_GUARD=on: the polished answer is at most the CPU SLSQP's from refine's start."""
    from scipy.optimize import minimize

    record = pickle.loads(FIXED.read_bytes())
    cpu = gpu_fit.probe(record)
    names = ("scene", "initial", "bounces", "native", "axes", "duration", "maxiter")
    call = dict(zip(names, record["args"])) | dict(record["kwargs"])
    arguments = dict(
        method="SLSQP",
        bounds=list(zip(cpu.lo, cpu.hi)),
        constraints=cpu.constraints,
        options=cpu.options,
    )
    monkeypatch.setenv("TENNIS_S6_GPU_FIT", "on")
    monkeypatch.setenv("TENNIS_S6_GPU_FIT_POLISH", "all")
    monkeypatch.setenv("TENNIS_S6_GPU_FIT_X0_GUARD", "on")
    monkeypatch.setenv("TENNIS_S6_GPU_FIT_LOG", str(tmp_path))
    guarded = refine_hook.solver(call)(cpu.cost, cpu.x0, **arguments)
    plain = minimize(cpu.cost, cpu.x0, **arguments)
    row = json.loads(next(tmp_path.glob("*.jsonl")).read_text())
    assert "x0_guard" in row, json.dumps(row)
    feasible = refine_hook._feasible(cpu.constraints, plain.x)
    if feasible == refine_hook._feasible(cpu.constraints, guarded.x):
        assert guarded.fun <= plain.fun * (1 + 1e-9)


def test_coarse_finish_count_applies_to_coarse_requests_only(monkeypatch):
    """FINISH64_COARSE (efficiency-r3): coarse requests get their own float64 finish count;
    unset, every request keeps FINISH64 in one finish launch as before."""
    launches = []

    def fake_solve(problems, index, starts, *, device=None, **options):
        launches.append((options.get("max_iter", 200), options.get("max_iter64", 0), list(index)))
        results = np.zeros(len(index), gpu_fit.RESULT)
        results["cost_final"] = np.arange(len(index), dtype=float)
        return results, 1.0, 1.0

    monkeypatch.setattr(gpu_fit, "solve", fake_solve)
    problem = np.zeros(1, gpu_fit.PROBLEM)[0]
    seeds = [np.zeros(3), np.ones(3)]
    requests = [(problem, seeds, "coarse"), (problem, seeds, "refined"), (problem, seeds)]
    monkeypatch.delenv("TENNIS_S6_GPU_FIT_FINISH64_COARSE", raising=False)
    refine_hook.solve_requests(requests)
    assert [launch[:2] for launch in launches] == [(60, 0), (0, 6)]
    assert launches[1][2] == [0, 1, 2]
    launches.clear()
    monkeypatch.setenv("TENNIS_S6_GPU_FIT_FINISH64_COARSE", "0")
    answers = refine_hook.solve_requests(requests)
    assert [launch[:2] for launch in launches] == [(60, 0), (0, 6)]
    assert launches[1][2] == [1, 2]  # the coarse request keeps its float32 point
    assert "gpu_status" not in answers[0] and answers[1]["gpu_status"] == 0
    launches.clear()
    monkeypatch.setenv("TENNIS_S6_GPU_FIT_FINISH64_COARSE", "2")
    refine_hook.solve_requests(requests)
    assert [launch[1:] for launch in launches[1:]] == [(6, [1, 2]), (2, [0])]
