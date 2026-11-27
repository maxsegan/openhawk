"""TENNIS_S6_FIT_FINISH: restarts only non-converged SLSQP answers, only while the cost falls."""

import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import minimize

from cv.experiments.connected_shooting import fit_finish


def _fake(statuses_and_costs):
    calls = []
    queue = list(statuses_and_costs)

    def minimize(fun, x, **kwargs):
        calls.append(np.asarray(x, float).copy())
        status, cost = queue.pop(0)
        return SimpleNamespace(x=np.asarray(x, float) + 1, fun=cost, status=status, nit=5)

    return minimize, calls


def test_off_returns_the_result_unchanged(monkeypatch):
    monkeypatch.delenv(fit_finish.VARIABLE, raising=False)
    first = SimpleNamespace(x=np.zeros(2), fun=3.0, status=9, nit=100)
    fake, calls = _fake([(0, 1.0)])
    assert fit_finish.finish(fake, None, first) is first and not calls
    assert fit_finish.options({"maxiter": 100, "ftol": 1e-8}) == {"maxiter": 100, "ftol": 1e-8}


def test_restart_continues_while_unconverged_and_falling(monkeypatch):
    monkeypatch.setenv(fit_finish.VARIABLE, "restart")
    first = SimpleNamespace(x=np.zeros(2), fun=10.0, status=9, nit=500)
    fake, calls = _fake([(8, 7.0), (0, 6.0), (0, 1.0)])
    result = fit_finish.finish(fake, None, first)
    assert result.fun == 6.0 and result.status == 0 and len(calls) == 2
    assert np.array_equal(calls[1], calls[0] + 1)  # each restart starts from the last answer
    assert result.nit == 510 and result.finish_restarts == 2
    assert fit_finish.options({"maxiter": 100})["maxiter"] == fit_finish.MAXITER


def test_restart_keeps_converged_and_non_improving_answers(monkeypatch):
    monkeypatch.setenv(fit_finish.VARIABLE, "restart")
    converged = SimpleNamespace(x=np.zeros(2), fun=2.0, status=0, nit=20)
    fake, calls = _fake([(0, 1.0)])
    assert fit_finish.finish(fake, None, converged) is converged and not calls
    stalled = SimpleNamespace(x=np.zeros(2), fun=2.0, status=8, nit=20)
    fake, calls = _fake([(8, 2.0)])
    assert fit_finish.finish(fake, None, stalled).fun == 2.0 and len(calls) == 1


def test_unknown_mode_is_refused(monkeypatch):
    monkeypatch.setenv(fit_finish.VARIABLE, "always")
    with pytest.raises(ValueError):
        fit_finish.mode()


FIXTURES = Path("data/processed/gpu-fit/fixtures/refine_v1")


@pytest.mark.skipif(not FIXTURES.is_dir(), reason="refine_v1 fixtures not available")
def test_restart_never_raises_the_cost_on_real_problems(monkeypatch):
    from cv.experiments.gpu_fit import gpu_fit

    monkeypatch.setenv(fit_finish.VARIABLE, "restart")
    for path in sorted(FIXTURES.glob("refine_f__*.pkl"))[:3]:
        cpu = gpu_fit.probe(pickle.loads(path.read_bytes()))
        arguments = dict(
            method="SLSQP",
            bounds=list(zip(cpu.lo, cpu.hi)),
            constraints=cpu.constraints,
            options=cpu.options,
        )
        plain = minimize(cpu.cost, cpu.x0, **arguments)
        finished = fit_finish.finish(minimize, cpu.cost, plain, **arguments)
        assert finished.fun <= plain.fun
