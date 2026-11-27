"""The joint posterior's linear racket map reproduces round one's Cross racket model."""

import numpy as np

from cv.experiments.racket_impact import racket_model as rm
from cv.experiments.swing_spin.joint import linear_map


def test_linear_map_matches_forward():
    rng = np.random.default_rng(0)
    n = rm.unit(rng.normal(size=(50, 3)))
    w_in = rng.normal(size=3) * 200
    V = rng.normal(size=(50, 3)) * 20
    v_in = rng.normal(size=3) * 15
    M, c = linear_map(n, w_in)
    z = np.c_[V, np.broadcast_to(v_in, (50, 3))]
    got = np.einsum("nij,nj->ni", M, z) + c
    v_out, w_out = rm.forward(v_in, w_in, n, V)
    assert np.allclose(got[:, :3], v_out, atol=1e-9)
    assert np.allclose(got[:, 3:], w_out, atol=1e-9)


def test_posterior_matches_dense_gaussian():
    """The per-normal Gaussian update equals the textbook conditional."""
    from cv.experiments.swing_spin import joint as J

    rng = np.random.default_rng(1)
    n = rm.unit(rng.normal(size=(3, 3)))
    M, c = J.linear_map(n, np.zeros(3))
    H = np.zeros((5, 6))
    H[:3, :3] = np.eye(3)
    H[3, 3] = H[4, 4] = 1.0
    S0 = np.diag([4.0, 4, 4, 1, 1, 1])
    m0 = rng.normal(size=6)
    Sy = np.eye(5) * 0.5
    i = 1
    A = H @ M[i]
    S = A @ S0 @ A.T + Sy
    K = S0 @ A.T @ np.linalg.inv(S)
    want = S0 - K @ A @ S0
    G = np.einsum("ki,nij->nkj", H, M)
    Sinv = np.linalg.inv(np.einsum("nkj,jl,nml->nkm", G, S0, G) + Sy)
    Kn = np.einsum("jl,nkl,nkm->njm", S0, G, Sinv)
    got = S0 - np.einsum("njk,nkl,lm->njm", Kn, G, S0)
    assert np.allclose(got[i], want)
    del m0
