"""The wide solve block (TENNIS_S6_GPU_FIT_BLOCK=128, efficiency-r3) returns the default block's
answers bit for bit: it only adds threads for the float32 difference columns."""

import glob
import os
import pickle
from pathlib import Path

import numpy as np
import pytest

from cv.experiments.gpu_fit import gpu_fit

ROOT = Path(os.environ.get("TENNIS_DATA_ROOT", "data"))
FIXTURES = sorted(glob.glob(str(ROOT / "processed/gpu-fit/fixtures/refine_v1/*.pkl")))


def wide_problems(limit=6):
    """Packed fixture problems with more central columns (2P) than 64 threads."""
    out = []
    for path in FIXTURES:
        record = pickle.loads(Path(path).read_bytes())
        if len(record["slsqp"][0]["x0"]) <= 32:
            continue
        try:
            registry = gpu_fit.probe(record).registry
            with gpu_fit._record_context(record, registry):
                cpu = gpu_fit.probe(record)
                out.append((gpu_fit.pack(record, cpu), cpu))
        except gpu_fit.Unsupported:
            continue
        if len(out) >= limit:
            break
    return out


@pytest.mark.skipif(
    not FIXTURES or "TENNIS_S6_GPU_FIT_DEVICE" not in os.environ,
    reason="needs refine_v1 fixtures and an explicit GPU (TENNIS_S6_GPU_FIT_DEVICE)",
)
def test_wide_block_answers_are_the_default_block_answers(monkeypatch):
    problems = wide_problems()
    assert problems
    batch = np.array([problem for problem, _ in problems])
    index, starts = [], []
    for k, (_, cpu) in enumerate(problems):
        seeds = gpu_fit.multistart(cpu.x0, cpu.lo, cpu.hi, 8, np.random.default_rng(k))
        index += [k] * len(seeds)
        starts += seeds
    index = np.asarray(index, np.int32)
    answers = {}
    for block in ("64", "128"):
        monkeypatch.setenv("TENNIS_S6_GPU_FIT_BLOCK", block)
        for name, options in (
            ("search", {"max_iter": 30}),
            ("search_finish", {"max_iter": 30, "max_iter64": 3, "report64": True}),
        ):
            results, _, _ = gpu_fit.solve_local(batch, index, starts, **options)
            answers[block, name] = results
    for name in ("search", "search_finish"):
        a, b = answers["64", name], answers["128", name]
        for field in a.dtype.names:
            if field != "cycles":  # clock64 timings
                assert a[field].tobytes() == b[field].tobytes(), (name, field)
