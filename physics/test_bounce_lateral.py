import math

import numpy as np
import pytest

from physics import bounce_lateral as bl
from physics import bounce_reference, impact

R, A = impact.R_BALL, impact.ALPHA
GRIP = A / (1 + A) * (1 + impact.E_X_COURT)


def _base(v, w, surface="hard"):
    r = bounce_reference.court_bounce(v, w, surface)
    return r.velocity, r.spin, r.restitution


def _kick(v, w, surface="hard", **kw):
    v, w = np.asarray(v, float), np.asarray(w, float)
    vo, wo, e = _base(v, w, surface)
    return bl.apply(v, w, vo, wo, restitution=e, surface=surface, params=bl.LateralParams(**kw))


def _energy(v, w):
    return 0.5 * impact.M_BALL * float(v @ v) + 0.5 * impact.J_BALL * float(w @ w)


@pytest.mark.parametrize("mode", bl.MODES)
def test_no_roll_means_no_kick(mode):
    # topspin about the lateral axis and side spin about the court normal leave the heading
    for w in ([0.0, 300.0, 0.0], [0.0, -150.0, 0.0], [0.0, 200.0, 250.0], [0.0, 0.0, -400.0]):
        k = _kick([22.0, 0.0, -7.0], w, mode=mode)
        assert k.impulse_mps == 0.0
        assert bl.deflection_deg(np.array([22.0, 0.0, -7.0]), k.velocity) == 0.0


def test_off_returns_the_base_law_unchanged():
    v, w = np.array([18.0, 5.0, -6.0]), np.array([120.0, -80.0, 40.0])
    vo, wo, e = _base(v, w)
    k = bl.apply(v, w, vo, wo, restitution=e, surface="hard", params=bl.LateralParams())
    np.testing.assert_array_equal(k.velocity, vo)
    np.testing.assert_array_equal(k.spin, wo)


def test_grip_known_answer_when_the_ball_arrives_rolling():
    # forward slip zero (v_h = R w_top), small roll: the full grip impulse -G * R * w_roll
    v_h, roll = 10.0, 20.0
    w = [roll, v_h / R, 0.0]  # heading +x: roll is w_x, topspin axis is +y
    k = _kick([v_h, 0.0, -6.0], w, mode="coulomb")
    assert k.regime == "grip"
    assert k.impulse_mps == pytest.approx(-GRIP * R * roll, rel=1e-12)
    # tangential restitution: the lateral contact slip is reversed by e_x
    slip_out = k.velocity[1] + R * k.spin[0]
    assert slip_out == pytest.approx(-impact.E_X_COURT * R * roll, rel=1e-9)


def test_slide_known_answer_shares_the_coulomb_budget_with_forward_slip():
    v = np.array([25.0, 0.0, -5.0])
    w = np.array([150.0, 50.0, 0.0])
    vo, wo, e = _base(v, w)
    k = bl.apply(
        v, w, vo, wo, restitution=e, surface="clay", params=bl.LateralParams(mode="coulomb")
    )
    s_f, s_l = 25.0 - R * 50.0, R * 150.0
    budget = impact.SURFACES["clay"][1] * (1 + e) * 5.0
    assert k.regime == "slide"
    assert k.impulse_mps == pytest.approx(-s_l * budget / math.hypot(s_f, s_l), rel=1e-12)
    assert k.velocity[1] == pytest.approx(k.impulse_mps)
    # forward and vertical channels stay the measured law's
    assert k.velocity[0] == vo[0] and k.velocity[2] == vo[2]


def test_slide_branch_matches_the_isotropic_3d_coulomb_bounce():
    # at ratio 1 the sharp form is the lateral channel of impact.court_bounce_vector (slide)
    v = np.array([20.0, 0.0, -6.0])
    w = np.array([80.0, -60.0, 0.0])  # backspin: the ball slides throughout
    ref = impact.court_bounce_vector(v, w, "hard")
    assert ref.regime == "slide"
    e_y = impact.court_ey(math.degrees(math.atan2(6.0, 20.0)), "hard")
    k = bl.apply(
        v,
        w,
        ref.velocity * [1, 0, 1],
        ref.spin,
        restitution=e_y,
        surface="hard",
        params=bl.LateralParams(mode="coulomb"),
    )
    assert k.velocity[1] == pytest.approx(ref.velocity[1], rel=1e-9)


@pytest.mark.parametrize("mode", ["coulomb", "smooth"])
def test_mirror_and_rotation_symmetry(mode):
    v, w = np.array([15.0, 9.0, -6.5]), np.array([70.0, -110.0, 30.0])
    heading, _ = bl.heading_frame(v)
    plus = _kick(v, w, mode=mode)
    w_mirror = w - 2 * float(w @ heading) * heading
    minus = _kick(v, w_mirror, mode=mode)
    assert minus.impulse_mps == pytest.approx(-plus.impulse_mps, rel=1e-12)
    c, s = math.cos(1.1), math.sin(1.1)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    turned = _kick(rot @ v, rot @ w, mode=mode)
    np.testing.assert_allclose(turned.velocity, rot @ plus.velocity, atol=1e-12)
    np.testing.assert_allclose(turned.spin, rot @ plus.spin, atol=1e-9)


@pytest.mark.parametrize("mode", ["coulomb", "smooth"])
def test_lateral_channel_never_creates_energy_even_with_guard(mode):
    rng = np.random.default_rng(20261012)
    for _ in range(2000):
        v = np.r_[rng.uniform(-35, 35, 2), -rng.uniform(0.05, 16)]
        if np.linalg.norm(v[:2]) < 0.05:
            continue
        w = rng.uniform(-600, 600, 3)
        params = dict(
            mode=mode,
            lateral_friction_ratio=float(rng.uniform(0, 2)),
            roll_cap=float(rng.choice([np.inf, 60.0, 0.0])),
            roll_shrink=float(rng.uniform(0, 1)),
        )
        vo, wo, e = _base(v, w)
        # compare against the same base rebound with the incoming roll carried through
        h, _ = bl.heading_frame(v)
        wo_carried = wo - float(wo @ h) * h + float(w @ h) * h
        k = bl.apply(v, w, vo, wo, restitution=e, surface="hard", params=bl.LateralParams(**params))
        assert _energy(k.velocity, k.spin) <= _energy(vo, wo_carried) + 1e-9


def test_sharp_form_is_continuous_and_smooth_form_is_differentiable_at_grip_slide():
    v = np.array([20.0, 0.0, -6.0])
    roll = 60.0
    tops = np.linspace(400.0, 800.0, 40001)  # crosses the grip/slide boundary
    for mode, tol in (("coulomb", 1e-3), ("smooth", 1e-3)):
        j = np.array([_kick(v, [roll, t, 0.0], mode=mode).impulse_mps for t in tops])
        assert np.max(np.abs(np.diff(j))) < tol
    j = np.array([_kick(v, [roll, t, 0.0], mode="smooth").impulse_mps for t in tops])
    slope = np.diff(j)
    assert np.max(np.abs(np.diff(slope))) < 1e-6  # no kink


def test_smooth_form_brackets_the_sharp_form():
    rng = np.random.default_rng(7)
    for _ in range(500):
        s_f, s_l, jn = rng.uniform(-20, 20), rng.uniform(-10, 10), rng.uniform(0.1, 30)
        sharp, _ = bl.lateral_impulse(s_f, s_l, jn, 0.7, bl.LateralParams(mode="coulomb"))
        smooth, _ = bl.lateral_impulse(s_f, s_l, jn, 0.7, bl.LateralParams(mode="smooth"))
        assert abs(smooth) <= abs(sharp) + 1e-12
        assert abs(smooth) >= abs(sharp) / math.sqrt(2) - 1e-12


def test_guard_caps_and_shrinks_the_roll():
    v = [20.0, 0.0, -6.0]
    at_cap = _kick(v, [60.0, 100.0, 0.0], mode="coulomb", roll_cap=60.0)
    beyond = _kick(v, [600.0, 100.0, 0.0], mode="coulomb", roll_cap=60.0)
    # same lateral slip, forward slip unchanged: the kick is the capped one
    assert beyond.impulse_mps == pytest.approx(at_cap.impulse_mps, rel=1e-12)
    assert beyond.roll_used == 60.0
    assert _kick(v, [600.0, 100.0, 0.0], mode="smooth", roll_shrink=0.0).impulse_mps == 0.0


def test_grazing_and_slow_balls_stay_finite_and_vanish_with_the_normal_impulse():
    w = [200.0, 50.0, 0.0]
    kicks = [
        _kick([20.0, 0.0, -vz], w, mode=m).impulse_mps
        for vz in (1e-1, 1e-3, 1e-6)
        for m in ("coulomb", "smooth")
    ]
    assert all(math.isfinite(k) for k in kicks)
    assert abs(_kick([20.0, 0.0, -1e-6], w, mode="smooth").impulse_mps) < 1e-6
    # a slow, steep ball: the kick is bounded by the grip impulse in m/s (degrees are meaningless)
    slow = _kick([0.3, 0.0, -3.0], [100.0, 0.0, 0.0], mode="coulomb")
    assert abs(slow.impulse_mps) <= GRIP * R * 100.0 + 1e-12


def test_malformed_inputs_are_rejected():
    good = dict(restitution=0.8, surface="hard", params=bl.LateralParams(mode="smooth"))
    z = np.zeros(3)
    with pytest.raises(ValueError):
        bl.apply([1.0, 0.0, 1.0], z, z, z, **good)  # ascending
    with pytest.raises(ValueError):
        bl.apply([0.0, 0.0, -3.0], z, z, z, **good)  # no heading
    with pytest.raises(ValueError):
        bl.apply([np.nan, 0.0, -3.0], z, z, z, **good)
    for bad in (
        dict(mode="iso"),
        dict(roll_shrink=1.5),
        dict(roll_cap=float("nan")),
        dict(lateral_friction_ratio=-1),
    ):
        with pytest.raises(ValueError):
            bl.LateralParams(**bad)


def test_smooth_cap_is_soft_and_bounded():
    v = [20.0, 0.0, -6.0]
    rolls = np.linspace(-400.0, 400.0, 8001)
    used = np.array(
        [_kick(v, [r, 100.0, 0.0], mode="smooth", roll_cap=60.0).roll_used for r in rolls]
    )
    assert np.all(np.abs(used) < 60.0)
    assert np.max(np.abs(np.diff(used, 2))) < 1e-2  # no kink at the cap
    small = _kick(v, [1.0, 100.0, 0.0], mode="smooth", roll_cap=60.0).roll_used
    assert small == pytest.approx(1.0, rel=1e-3)  # identity for small roll
