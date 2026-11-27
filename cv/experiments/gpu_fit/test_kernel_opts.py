"""``TENNIS_S6_GPU_FIT_KERNEL_OPTS``: default build unchanged, options become -D flags (fit-kernel-parallel)."""

import pytest

from cv.experiments.gpu_fit import gpu_fit


def test_default_has_no_kernel_defines(monkeypatch):
    monkeypatch.delenv(gpu_fit.KERNEL_OPTS_ENV, raising=False)
    assert not [f for f in gpu_fit.build_flags() if f.startswith("-D")]


def test_options_become_defines_and_rename_the_library(monkeypatch):
    monkeypatch.delenv(gpu_fit.KERNEL_OPTS_ENV, raising=False)
    default = gpu_fit.library_path()
    monkeypatch.setenv(gpu_fit.KERNEL_OPTS_ENV, "lean64")
    assert "-DS6_LEAN64" in gpu_fit.build_flags()
    assert gpu_fit.library_path() != default
    monkeypatch.setenv(gpu_fit.KERNEL_OPTS_ENV, "nonsense")
    with pytest.raises(ValueError):
        gpu_fit.build_flags()
