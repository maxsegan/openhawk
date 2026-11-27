import numpy as np
import pytest

from cv.pipeline import s6_rifle_spin as rifle


class _Scene:
    contact_frames = np.array([0.0, 20.0, 45.0])
    parameterization = "shared_contact_states"  # no replay: anchored flights take the cap


def test_mode_default_and_validation(monkeypatch):
    monkeypatch.delenv(rifle.VARIABLE, raising=False)
    assert rifle.mode() == "free"
    monkeypatch.setenv(rifle.VARIABLE, "bogus")
    with pytest.raises(ValueError):
        rifle.mode()


def test_free_leaves_bounds_unchanged():
    lo, hi = np.full(10, -6.0), np.full(10, 6.0)
    initial = np.zeros(10)
    assert rifle.flight_bounds(_Scene(), initial, 3, "free") is None
    rifle.apply(lo, hi, initial, None, 3)
    assert (lo == -6).all() and (hi == 6).all()


def test_zero_narrows_rifle_only_and_projects_seed():
    n, offset = 2, 3 + 3 * 2
    lo = np.r_[[-10, -15, 0.03], [-75] * 6, [-6] * 6, [0.8, 0.8]]
    hi = np.r_[[21, 40, 12], [75] * 6, [6] * 6, [1.2, 1.2]]
    initial = np.r_[[0, 0, 1], [10] * 6, [1.0, 0.5, 6.0, -2.0, 0.0, -6.0], [1, 1]]
    record = rifle.flight_bounds(_Scene(), initial, offset, "zero")
    rifle.apply(lo, hi, initial, record, offset)
    for k in range(n):
        assert hi[offset + 3 * k + 2] == rifle.ZERO_BOUND
        assert lo[offset + 3 * k] == -6 and hi[offset + 3 * k + 1] == 6
    assert initial[offset + 2] == rifle.ZERO_BOUND and initial[offset + 5] == -rifle.ZERO_BOUND
    summary = rifle.summary(initial, record, offset)
    assert summary["at_bound"] == [True, True]
    assert summary["fitted_rifle_rad_s"] == [10.0, -10.0]


def test_racket_serve_and_unanchored_origins():
    initial = np.zeros(3 + 12 + 2)
    rifle.set_origin_role("unspecified")
    record = rifle.flight_bounds(_Scene(), initial, 9, "racket")
    assert record["bounds"][0] == rifle.ZERO_BOUND
    assert record["reasons"][1] == "racket_no_physical_state_cap"
    rifle.set_origin_role("unknown")
    record = rifle.flight_bounds(_Scene(), initial, 9, "racket")
    assert record["bounds"][0] == rifle.UNANCHORED_BOUND
    rifle.set_origin_role(None)


def test_racket_limit_groundstroke_is_small_and_serve_toss_is_zero():
    # A topspin groundstroke: incoming 18 m/s toward the hitter, outgoing 30 m/s back.
    limit = rifle.racket_rifle_limit([0.0, -18.0, -2.0], [0.0, 0.0, 0.0], [1.0, 30.0, 4.0])
    assert limit is not None and limit < 200.0
    # Serve: toss at rest, no spin in -> the racket adds spin only perpendicular to travel.
    serve = rifle.racket_rifle_limit([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 45.0, -3.0])
    assert serve is not None and serve < 1.0
    # Incoming spin about the face normal passes through: some rifle becomes reachable.
    spun = rifle.racket_rifle_limit([0.0, -18.0, -2.0], [0.0, -300.0, 0.0], [1.0, 30.0, 4.0])
    assert spun is not None and spun > limit


def test_decode_cap_free_is_identity_and_tied_caps_rifle(monkeypatch):
    theta = np.array([1.0, 2.0, 1.0, 5.0, 20.0, 3.0, 1.0, -0.5, 6.0])
    monkeypatch.delenv(rifle.VARIABLE, raising=False)
    assert rifle.effective(theta) is theta
    monkeypatch.setenv(rifle.VARIABLE, "racket")
    capped = rifle.effective(theta)
    assert capped[8] == rifle.RALLY_CAP and (capped[:8] == theta[:8]).all()
    assert theta[8] == 6.0  # the caller's vector is untouched
    monkeypatch.setenv(rifle.VARIABLE, "zero")
    assert rifle.effective(theta)[8] == rifle.ZERO_BOUND


def test_capped_rifle_has_no_effect_on_the_flight(monkeypatch):
    from cv.experiments.connected_shooting.measured_dynamics import simulate

    frames = np.arange(1.0, 20.0)
    monkeypatch.setenv(rifle.VARIABLE, "racket")
    a = simulate(
        np.array([5.0, 1.0, 1.0, 1.0, 25.0, 3.0, 1.0, 0.0, 2.0]), 0.0, frames, 25.0, "hard"
    )
    b = simulate(
        np.array([5.0, 1.0, 1.0, 1.0, 25.0, 3.0, 1.0, 0.0, 6.0]), 0.0, frames, 25.0, "hard"
    )
    assert np.allclose(a[0], b[0])


def test_result_record(monkeypatch):
    monkeypatch.setenv(rifle.VARIABLE, "racket")
    p = np.r_[[0, 0, 1], [10] * 6, [1.0, 0.0, 6.0, 1.0, 0.0, -0.5]]
    record = rifle.result_record(p, 2)
    assert record["effective_rifle_rad_s"] == [200.0, -50.0]
    assert record["parameter_beyond_cap"] == [True, False]
    monkeypatch.setenv(rifle.VARIABLE, "free")
    assert rifle.result_record(p, 2) is None


def test_per_flight_bound_by_launch_frame(monkeypatch):
    monkeypatch.setenv(rifle.VARIABLE, "racket")
    rifle.clear()
    rifle.register({"launch_frames": [10.0, 40.0], "bounds": [0.1, 0.9]})
    theta = np.array([1.0, 2.0, 1.0, 5.0, 20.0, 3.0, 1.0, -0.5, 6.0])
    assert rifle.effective(theta, 10.4)[8] == 0.1
    assert rifle.effective(theta, 41.0)[8] == 0.9
    assert rifle.effective(theta, 80.0)[8] == rifle.RALLY_CAP  # no flight launched near 80
    assert rifle.effective(theta)[8] == rifle.RALLY_CAP
    rifle.clear()
