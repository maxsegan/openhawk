import numpy as np

from cv.experiments.racket_impact import racket_model as rm
from physics import impact


def test_planar_case_matches_scalar_cross_model():
    # Cross Fig. f case (a): 15 m/s ball head-on into a 20 m/s racket, 400 rad/s topspin.
    n = np.array([0.0, 1.0, 0.0])
    v_in = np.array([0.0, -15.0, 0.0])
    V = np.array([0.0, 20.0, 0.0])
    w_in = np.array([400.0, 0.0, 0.0])
    v_out, w_out = rm.forward(v_in, w_in, n, V)
    assert abs(np.linalg.norm(v_out) - 34.9) < 0.5
    # scalar model with the same tangential sign convention (slip = v_t - R w)
    q = rm.R_BALL * np.cross(w_in, n)
    t_axis = q / np.linalg.norm(q)
    scalar = impact.racket_impact(vt1=0.0, vn1=35.0, w1=float(np.linalg.norm(q) / rm.R_BALL))
    assert abs(v_out @ t_axis - scalar.vt2) < 1e-9
    assert abs(abs(w_out @ np.cross(n, t_axis)) - scalar.w2) < 1e-6


def test_upward_brush_gives_topspin():
    v_in = np.array([0.0, -20.0, 0.0])
    v_out, w_out = rm.forward(v_in, np.zeros(3), [0, 1, 0], [0.0, 20.0, 8.0])
    top, _, _ = rm.spin_components(w_out, v_out)
    assert v_out[1] > 30 and v_out[2] > 0
    assert top > 100


def test_inverse_is_exact_for_every_normal():
    rng = np.random.default_rng(0)
    v_in = np.array([1.0, -18.0, -2.0])
    w_in = np.array([-150.0, 30.0, 10.0])
    v_out = np.array([-3.0, 30.0, 5.0])
    fam = rm.solution_family(v_in, w_in, v_out, count=500)
    for i in rng.choice(len(fam.normals), 20, replace=False):
        out, _ = rm.forward(v_in, w_in, fam.normals[i], fam.V[i])
        assert np.allclose(out, v_out, atol=1e-9)
    assert fam.feasible.any()


def test_spin_selects_the_true_normal():
    v_in = np.array([0.5, -20.0, -1.0])
    w_in = np.array([-200.0, 0.0, 0.0])
    n_true = rm.unit(np.array([0.1, 1.0, 0.15]))
    V_true = np.array([1.0, 22.0, 9.0])
    v_out, w_out = rm.forward(v_in, w_in, n_true, V_true)
    fam = rm.solution_family(v_in, w_in, v_out, w_out=w_out, count=20000)
    best = int(np.argmin(fam.spin_residual))
    assert rm.angle_deg(fam.normals[best], n_true) < 3.0
    assert np.linalg.norm(fam.V[best] - V_true) < 1.5
