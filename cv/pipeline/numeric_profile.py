"""Pinned math-library code paths for pipeline processes (``TENNIS_NUMERIC_PROFILE``).

NumPy and SciPy's bundled OpenBLAS choose SIMD kernels at runtime: on the local Threadripper
(AVX-512) OpenBLAS runs its ``SkylakeX`` kernels and NumPy its ``X86_V4`` loops, on the borrowed
3080/3090 boxes (AVX2) ``Haswell`` and ``X86_V3``. Same binaries, same code, last-bit different
results; SciPy SLSQP in the S6 fit then stops at different points, so the same attempt fitted on
two machines published different flights (GPU/CPU fit parity lane, 2026-10-14:
``cv/experiments/gpu_cpu_fit_parity/REPORT.md``). Single-threaded runs on one machine are
bit-identical run to run.

Unset or ``off`` (default, rollback): every library picks its own kernels.

``portable``: every process gets ``OPENBLAS_CORETYPE=Haswell``, NumPy's AVX-512 dispatch
disabled (``NPY_DISABLE_CPU_FEATURES``) and one math thread (thread count changes reduction
order: 1 vs 8 threads gave 25% bit-identical fits), the code paths every x86-64-v3 machine we use
runs, so fits agree bit for bit across machines (refine_v1 fixtures: 380/380 problems
main box vs 3080, against 17% unpinned). The variables only take effect in processes started
after they are set: the queue puts them in each step's environment (``environment``), runners
call ``apply`` before starting children, and ``report`` records the paths a process really
runs (``verify`` refuses a process whose paths differ from the profile's).
"""

from __future__ import annotations

import os

SWITCH = "TENNIS_NUMERIC_PROFILE"
PROFILES = {
    "portable": {
        "OPENBLAS_CORETYPE": "Haswell",
        "NPY_DISABLE_CPU_FEATURES": "X86_V4 AVX512_ICL AVX512_SPR",
        # threaded BLAS kernels reduce in a thread-count-dependent order (1 vs 8 threads: 25% of
        # fits bit-identical), so the profile also pins one math thread
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    },
}
EXPECTED_BLAS = {"portable": "Haswell"}
FORBIDDEN_NUMPY = {"portable": ("X86_V4", "AVX512_ICL", "AVX512_SPR")}


def profile(environ=None) -> str | None:
    value = (os.environ if environ is None else environ).get(SWITCH, "").strip()
    if value in ("", "off"):
        return None
    if value not in PROFILES:
        raise ValueError(f"{SWITCH} must be off or one of {sorted(PROFILES)}")
    return value


def environment(environ=None) -> dict[str, str]:
    """The variables a child process needs for the profile (empty when it is off)."""
    name = profile(environ)
    return {} if name is None else {SWITCH: name, **PROFILES[name]}


def apply() -> str | None:
    """Pin every child this process starts (this process keeps the paths it loaded)."""
    name = profile()
    if name is not None:
        os.environ.update(environment())
    return name


def report() -> dict:
    """The kernel paths this process runs: OpenBLAS core per loaded copy, NumPy SIMD features."""
    import numpy as np

    blas, threads = [], []
    try:
        from threadpoolctl import threadpool_info

        pools = [p for p in threadpool_info() if p.get("user_api") == "blas"]
        blas = sorted({str(p.get("architecture")) for p in pools})
        threads = sorted({int(p.get("num_threads") or 0) for p in pools})
    except ImportError:  # pragma: no cover - threadpoolctl ships with the cv extra
        pass
    features = sorted(
        name
        for name, on in getattr(np._core._multiarray_umath, "__cpu_features__", {}).items()
        if on
    )
    simd = sorted(
        name
        for name in ("X86_V3", "X86_V4", "AVX512_ICL", "AVX512_SPR")
        if name in getattr(np._core._multiarray_umath, "__cpu_dispatch__", ()) and name in features
    )
    return {
        "profile": profile(),
        "blas_cores": blas,
        "blas_threads": threads,
        "numpy_dispatch": simd,
    }


def verify(row: dict | None = None) -> dict:
    """``report()``; raises when the profile is on but this process runs other paths."""
    row = report() if row is None else row
    name = row.get("profile")
    if name is None:
        return row
    wrong_blas = [core for core in row["blas_cores"] if core != EXPECTED_BLAS[name]]
    wrong_simd = [f for f in row["numpy_dispatch"] if f in FORBIDDEN_NUMPY[name]]
    wrong_threads = [t for t in row.get("blas_threads", []) if t != 1]
    if wrong_blas or wrong_simd or wrong_threads:
        raise RuntimeError(
            f"{SWITCH}={name} but this process runs OpenBLAS {wrong_blas or 'ok'} / NumPy "
            f"{wrong_simd or 'ok'} / BLAS threads {wrong_threads or 'ok'}: it was started "
            "before the profile was set"
        )
    return row
