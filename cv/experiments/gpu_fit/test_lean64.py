"""``lean64``'s magnitude thresholds: sqrt(s) > L exactly when s > SQ_L (fit-kernel-parallel)."""

import re

import numpy as np

from cv.experiments.gpu_fit import gpu_fit

LIMITS = {"SQ_1E_12": 1e-12, "SQ_250": 250.0, "SQ_1000": 1000.0, "SQ_5000": 5000.0}


def test_thresholds_are_the_sqrt_boundary():
    source = gpu_fit.SOURCE.read_text()
    for name, limit in LIMITS.items():
        literal = re.search(rf"#define {name} (\S+)", source).group(1)
        threshold = np.float64(float.fromhex(literal))
        above = np.nextafter(threshold, np.inf)
        assert np.sqrt(threshold) <= np.float64(limit) < np.sqrt(above), name
        # a band of neighbours on each side agrees with the sqrt test
        lo = threshold
        for _ in range(64):
            lo = np.nextafter(lo, -np.inf)
            assert (np.sqrt(lo) > limit) == (lo > threshold)
        hi = threshold
        for _ in range(64):
            hi = np.nextafter(hi, np.inf)
            assert (np.sqrt(hi) > limit) == (hi > threshold)
