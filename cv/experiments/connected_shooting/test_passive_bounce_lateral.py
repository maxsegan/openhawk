"""The default-off lateral_kick response: every ground, measured law plus a guarded roll kick."""

import numpy as np
import pytest

from cv.experiments.connected_shooting import measured_dynamics as measured
from cv.experiments.connected_shooting import passive_bounce as passive
from physics import bounce_lateral

# court-frame start, velocity (m/s), spin in the pipeline basis (top, side, rifle) / 100
NO_SPIN = np.array([0.0, -11.0, 1.0, 0.5, 25.0, 1.0, 0.0, 0.0, 0.0])
RIFLE = np.array([0.0, -11.0, 1.0, 0.5, 25.0, 1.0, 1.5, 0.0, 1.2])
FRAMES = np.arange(1.0, 60.0)


def _run(mode, theta):
    with passive.using(mode):
        return measured.simulate(theta, 0, FRAMES, 50, "hard")


def test_without_roll_spin_lateral_kick_is_exactly_the_measured_law():
    off, on = _run("off", NO_SPIN), _run("lateral_kick", NO_SPIN)
    for a, b in zip(off[:3], on[:3]):
        np.testing.assert_array_equal(a, b)
    assert on[3][0]["passive_bounce_response"] == "lateral_kick"
    assert on[3][0]["lateral_kick_mps"] == 0.0


def test_roll_spin_kicks_the_first_bounce_sideways_and_keeps_the_normal_channel():
    off, on = _run("off", RIFLE), _run("lateral_kick", RIFLE)
    b_off, b_on = off[3][0], on[3][0]
    np.testing.assert_array_equal(b_off["v_in"], b_on["v_in"])  # same incoming flight
    assert b_on["v_out"][2] == b_off["v_out"][2]
    assert bounce_lateral.deflection_deg(b_off["v_in"], b_off["v_out"]) == pytest.approx(
        0.0, abs=1e-9
    )
    kick = bounce_lateral.deflection_deg(b_on["v_in"], b_on["v_out"])
    assert abs(kick) > 0.1
    # the kick opposes the contact slip: positive roll -> slip to the left -> kick to the right
    assert np.sign(kick) == np.sign(b_on["lateral_roll_in"])
    assert abs(b_on["lateral_roll_used"]) < 70.0  # soft cap
    assert passive.active() == "off"


def test_mode_is_part_of_the_cache_identity_and_rejects_unknown_values():
    with passive.using("lateral_kick"):
        assert passive.cache_prefix()[0] == "lateral_kick_v1"
        assert passive.impact_capacity(8) == 8
    assert passive.cache_prefix() == ()
    with pytest.raises(ValueError):
        passive.validate("sidespin")
