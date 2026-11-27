"""Converged finish for refine's SLSQP (``TENNIS_S6_FIT_FINISH``, default off).

SciPy's SLSQP in ``real_exposure_replay.refine`` stops before a stationary point on about half
of real problems: at its iteration limit (status 9) or on a failed line search (status 8). Where
it stops then depends on the last bits of its inputs, so the same problem fitted on two machines
(or by the CPU and the GPU fitter) ends at different points (GPU/CPU fit parity lane,
``cv/experiments/gpu_cpu_fit_parity/REPORT.md``).

``restart``: the primary SLSQP runs with at least ``MAXITER`` iterations (500) and, while it stops
with status 8 or 9, restarts from its own answer (same cost, bounds, constraints and options),
at most ``RESTARTS`` times (3) and only while the cost still falls. A restart moves only from a
non-converged answer to a lower cost; a converged answer (status 0) is returned unchanged. The
CPU fit and the GPU fit's polish (``gpu_fit/refine_hook.py``) use the same rule.
Rollback: unset the variable (or ``off``).
"""

from __future__ import annotations

import os

VARIABLE = "TENNIS_S6_FIT_FINISH"
MODES = ("off", "restart")
MAXITER = 500
RESTARTS = 3
UNCONVERGED = (8, 9)  # SLSQP: positive directional derivative in line search; iteration limit


def mode() -> str:
    value = os.environ.get(VARIABLE, "off") or "off"
    if value not in MODES:
        raise ValueError(f"{VARIABLE} must be one of {MODES}")
    return value


def options(base: dict) -> dict:
    """SLSQP options for the primary solve under the active mode."""
    if mode() == "off":
        return base
    return {**base, "maxiter": max(int(base.get("maxiter", 100)), MAXITER)}


def finish(minimize, fun, result, **kwargs):
    """Restart ``minimize(fun, x, **kwargs)`` from a non-converged SLSQP ``result``."""
    if mode() == "off":
        return result
    restarts = 0
    for _ in range(RESTARTS):
        if int(result.status) not in UNCONVERGED:
            break
        again = minimize(fun, result.x, **kwargs)
        if not float(again.fun) < float(result.fun) - 1e-12 * max(abs(float(result.fun)), 1.0):
            break
        again.nit = int(again.nit) + int(result.nit)
        result = again
        restarts += 1
    try:
        result.finish_restarts = restarts
    except AttributeError:  # pragma: no cover - SciPy results accept attributes
        pass
    return result
