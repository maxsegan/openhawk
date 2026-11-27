"""TENNIS_NUMERIC_PROFILE: pinned OpenBLAS/NumPy code paths for children, verified per process."""

import os
import subprocess
import sys

import pytest

from cv.pipeline import numeric_profile


def test_off_by_default():
    assert numeric_profile.environment({}) == {}
    assert numeric_profile.environment({numeric_profile.SWITCH: "off"}) == {}


def test_portable_environment_and_refusal():
    env = numeric_profile.environment({numeric_profile.SWITCH: "portable"})
    assert env["OPENBLAS_CORETYPE"] == "Haswell" and "X86_V4" in env["NPY_DISABLE_CPU_FEATURES"]
    assert env["OPENBLAS_NUM_THREADS"] == "1"
    with pytest.raises(ValueError):
        numeric_profile.profile({numeric_profile.SWITCH: "fastest"})


def test_verify_refuses_unpinned_paths():
    row = {"profile": "portable", "blas_cores": ["SkylakeX"], "numpy_dispatch": ["X86_V3"]}
    with pytest.raises(RuntimeError):
        numeric_profile.verify(row)
    ok = {"profile": "portable", "blas_cores": ["Haswell"], "numpy_dispatch": ["X86_V3"]}
    assert numeric_profile.verify(ok) is ok
    with pytest.raises(RuntimeError):
        numeric_profile.verify(ok | {"blas_threads": [8]})
    assert numeric_profile.verify({"profile": None, "blas_cores": ["SkylakeX"]})["profile"] is None


def test_a_child_started_with_the_environment_runs_the_pinned_paths():
    env = {**os.environ, **numeric_profile.environment({numeric_profile.SWITCH: "portable"})}
    code = "import scipy.linalg; from cv.pipeline import numeric_profile as n; print(n.verify())"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "Haswell" in out.stdout and "X86_V4" not in out.stdout
