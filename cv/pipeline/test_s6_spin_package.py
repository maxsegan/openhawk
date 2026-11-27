"""The spin package in the S6 flight model: rifle tie, spin tie and lateral_kick, alone and together.

Known answers for the racket plane, the decode and its records, the registry, and the composed
fitter modes on a two-flight rally (spin-integration lane, 2026-10-12).
"""

import contextvars
import itertools
import threading

import numpy as np
import pytest

from cv.experiments.connected_shooting import measured_dynamics as measured
from cv.experiments.connected_shooting import model
from cv.experiments.connected_shooting import passive_bounce as passive
from cv.experiments.connected_shooting.flight_cache import FlightCache
from cv.pipeline import s6_rifle_spin as rifle
from physics import bounce_lateral

FRAMES = (np.arange(1.0, 30.0), np.arange(31.0, 60.0))
# serve-side groundstroke from the near baseline, return from the far side after its bounce
PARAMETERS = np.r_[
    [4.0, 0.5, 1.0],
    [0.8, 24.0, 4.5],
    [-1.0, -24.0, 4.5],
    [2.5, 0.5, 0.4],
    [2.5, -0.5, 1.5],
    [1.0, 1.0],
]
SPIN_OFFSET = 9
SWITCHES = list(itertools.product(("free", "racket"), ("off", "racket"), ("off", "lateral_kick")))


def _scene():
    camera = np.array([[1000, 320, 0, 0], [0, 240, -1000, 10000], [0, 1, 0, 20]], float)
    return model.Scene(
        contact_frames=np.array([0.0, 30.0, 60.0]),
        observation_frames=FRAMES,
        cameras=tuple(np.repeat(camera[None], len(f), axis=0) for f in FRAMES),
        pixels=tuple(np.zeros((len(f), 2)) for f in FRAMES),
        spin_parameters=np.zeros((2, 3)),
        fps=25.0,
        surface="hard",
        dynamics="measured_240hz",
        rebound_mode="point_scales",
    )


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(rifle.VARIABLE, raising=False)
    monkeypatch.delenv(rifle.TIE_VARIABLE, raising=False)
    rifle.clear()
    rifle.set_origin_role("unspecified")
    yield
    rifle.clear()
    rifle.set_origin_role(None)


def _set(monkeypatch, rifle_mode, tie):
    monkeypatch.setenv(rifle.VARIABLE, rifle_mode)
    monkeypatch.setenv(rifle.TIE_VARIABLE, tie)


# ----------------------------------------------------------------------------- racket plane


def test_racket_spin_family_lies_on_a_plane_and_bounds_the_rifle():
    v_in, w_in, v_out = [0.5, -18.0, -2.0], [-150.0, 20.0, 40.0], [1.0, 30.0, 4.0]
    plane = rifle.racket_rifle_plane(v_in, w_in, v_out)
    assert plane is not None and plane["states"] >= rifle.PLANE_MIN_STATES
    assert plane["rms_rad_s"] < 2.0
    family = rifle.racket_spin_family(v_in, w_in, v_out)
    top, side, spin_about_travel = (family @ rifle.spin_axes(v_out).T).T
    a, b, c = plane["coefficients"]
    assert np.max(np.abs(a + b * top + c * side - spin_about_travel)) < 10.0
    limit = rifle.racket_rifle_limit(v_in, w_in, v_out)
    assert limit == pytest.approx(np.max(np.abs(spin_about_travel)))
    # the family spans more top and side spin than the +-600 rad/s fit box
    assert plane["top_range_rad_s"][1] - plane["top_range_rad_s"][0] > 1000.0


def test_still_toss_plane_is_zero():
    plane = rifle.racket_rifle_plane([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 45.0, -3.0])
    assert plane is not None
    assert np.allclose(plane["coefficients"], 0.0, atol=1e-9)


def test_no_physical_state_has_no_plane():
    # a "hit" that keeps the ball going the same way at the same speed: no impulse
    assert rifle.racket_rifle_plane([0.0, 20.0, 1.0], [0, 0, 0], [0.0, 20.0, 1.0]) is None


# ----------------------------------------------------------------------------- switches


def test_tie_raises_rifle_mode_and_conflicts_with_zero(monkeypatch):
    monkeypatch.setenv(rifle.TIE_VARIABLE, "racket")
    assert rifle.mode() == "racket"
    monkeypatch.setenv(rifle.VARIABLE, "zero")
    with pytest.raises(ValueError):
        rifle.mode()
    monkeypatch.setenv(rifle.TIE_VARIABLE, "bogus")
    with pytest.raises(ValueError):
        rifle.tie_mode()


def test_tied_decode_puts_rifle_on_the_plane_within_the_slack(monkeypatch):
    _set(monkeypatch, "free", "racket")
    rifle.register({"launch_frames": [10.0], "bounds": [1.5], "planes": [[0.3, 0.05, -0.02]]})
    theta = np.array([1.0, 2.0, 1.0, 5.0, 20.0, 3.0, 2.0, -1.0, 0.1])
    on_plane = 0.3 + 0.05 * 2.0 - 0.02 * -1.0
    assert rifle.effective(theta, 10.0)[8] == pytest.approx(on_plane + 0.1)
    theta[8] = 5.0  # the offset saturates at the slack
    assert rifle.effective(theta, 10.0)[8] == pytest.approx(on_plane + rifle.TIE_SLACK)
    assert rifle.flight_plane(80.0) is None  # no flight launched near 80: bound only
    assert rifle.effective(theta, 80.0)[8] == rifle.RALLY_CAP


def test_tied_value_is_clipped_to_the_flight_bound(monkeypatch):
    _set(monkeypatch, "racket", "racket")
    rifle.register({"launch_frames": [0.0], "bounds": [0.5], "planes": [[0.4, 0.1, 0.0]]})
    theta = np.array([1.0, 2.0, 1.0, 5.0, 20.0, 3.0, 4.0, 0.0, 0.25])
    assert rifle.effective(theta, 0.0)[8] == 0.5


def test_registry_replace_cache_token_and_launch_guard(monkeypatch):
    _set(monkeypatch, "racket", "off")
    rifle.register({"launch_frames": [10.0, 40.0], "bounds": [0.1, 0.9]})
    token = rifle.cache_token()
    rifle.register({"launch_frames": [70.0], "bounds": [0.3]}, replace=True)
    assert rifle.flight_cap(10.0) == rifle.RALLY_CAP and rifle.flight_cap(70.0) == 0.3
    assert rifle.cache_token() != token
    theta = np.array([1.0, 2.0, 1.0, 5.0, 20.0, 3.0, 1.0, 0.0, 6.0])
    with rifle.not_a_launch():
        assert rifle.effective(theta, 70.0) is theta
    assert rifle.effective(theta, 70.0)[8] == 0.3


def test_registry_is_per_context_for_cooperative_branches(monkeypatch):
    _set(monkeypatch, "racket", "off")
    rifle.register({"launch_frames": [10.0], "bounds": [0.5]})
    seen = {}

    def branch(name, bound):
        rifle.register({"launch_frames": [10.0], "bounds": [bound]})
        seen[name] = rifle.flight_cap(10.0)

    threads = [
        threading.Thread(target=contextvars.copy_context().run, args=(branch, name, bound))
        for name, bound in (("a", 0.2), ("b", 0.7))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert seen == {"a": 0.2, "b": 0.7}
    assert rifle.flight_cap(10.0) == 0.5  # the caller's registration is untouched


def test_result_record_uses_each_flights_own_cap(monkeypatch):
    _set(monkeypatch, "racket", "off")
    rifle.register({"launch_frames": [0.0, 30.0], "bounds": [0.1, 0.8]})
    p = np.r_[[0, 0, 1], [10] * 6, [1.0, 0.0, 1.5, 1.0, 0.0, -0.5]]
    record = rifle.result_record(p, 2, [0.0, 30.0])
    assert record["effective_rifle_rad_s"] == [10.0, -50.0]
    assert record["parameter_beyond_cap"] == [True, False]
    assert record["flight_cap_rad_s"] == [10.0, 80.0]


# ----------------------------------------------------------------------------- refine boxes


def test_flight_bounds_planes_and_projection(monkeypatch):
    _set(monkeypatch, "free", "racket")
    scene = _scene()
    record = rifle.flight_bounds(scene, PARAMETERS, SPIN_OFFSET)
    assert record["reasons"][0] == "serve_toss_at_rest"
    assert record["planes"][0] == [0.0, 0.0, 0.0]
    assert record["reasons"][1] == "racket_contact" and record["planes"][1] is not None
    assert record["plane_fits"][1]["rms_rad_s"] < rifle.PLANE_MAX_RMS
    lo, hi = np.full(17, -6.0), np.full(17, 6.0)
    initial = PARAMETERS.copy()
    rifle.apply(lo, hi, initial, record, SPIN_OFFSET)
    a, b, c = record["planes"][1]
    # the tied parameter is the offset from the plane, kept as near the seed's rifle as allowed
    want = np.clip(PARAMETERS[14] - (a + b * PARAMETERS[12] + c * PARAMETERS[13]), -0.25, 0.25)
    assert initial[14] == pytest.approx(want)
    assert hi[14] == min(record["bounds"][1], rifle.TIE_SLACK)
    assert hi[11] == rifle.ZERO_BOUND
    summary = rifle.summary(initial, record, SPIN_OFFSET)
    decoded = rifle.effective(np.r_[np.zeros(6), initial[12:15]], 30.0)[8]
    assert summary["effective_rifle_rad_s"][1] == pytest.approx(100 * decoded, abs=0.01)


def test_flight_bounds_ignore_stale_registrations(monkeypatch):
    _set(monkeypatch, "racket", "off")
    scene = _scene()
    clean = rifle.flight_bounds(scene, PARAMETERS, SPIN_OFFSET)
    rifle.clear()
    rifle.register({"launch_frames": [0.5, 29.0], "bounds": [2.0, 0.1]})  # another candidate
    again = rifle.flight_bounds(scene, PARAMETERS, SPIN_OFFSET)
    assert again["bounds"] == clean["bounds"]
    assert again["seed_allowed_rad_s"] == clean["seed_allowed_rad_s"]


# ----------------------------------------------------------------------------- composed modes


def _chain(monkeypatch, rifle_mode, tie, bounce):
    _set(monkeypatch, rifle_mode, tie)
    scene = _scene()
    rifle.clear()
    rifle.flight_bounds(scene, PARAMETERS, SPIN_OFFSET)
    with passive.using(bounce):
        return model.chain(scene, PARAMETERS)


@pytest.mark.parametrize("rifle_mode,tie,bounce", SWITCHES)
def test_every_combination_records_and_decodes_consistently(monkeypatch, rifle_mode, tie, bounce):
    flights = _chain(monkeypatch, rifle_mode, tie, bounce)
    package = rifle_mode != "free" or tie != "off" or bounce != "off"
    for k, flight in enumerate(flights):
        assert ("launch_spin" in flight) is package
        bounces = flight["bounces"]
        assert bounces, "both flights bounce"
        assert ("lateral_kick_mps" in bounces[0]) is (bounce == "lateral_kick")
        if not package:
            continue
        spin = flight["launch_spin"]
        raw = PARAMETERS[SPIN_OFFSET + 3 * k : SPIN_OFFSET + 3 * k + 3]
        assert spin["top_side_rifle_rad_s"][:2] == pytest.approx(100 * raw[:2])
        if rifle_mode == "free" and tie == "off":
            assert spin["top_side_rifle_rad_s"][2] == pytest.approx(100 * raw[2])
        else:
            assert abs(spin["top_side_rifle_rad_s"][2]) <= spin["rifle_cap_rad_s"] + 1e-9
        assert spin["spin_tie"] is (tie == "racket")
    if tie == "racket":
        assert flights[0]["launch_spin"]["top_side_rifle_rad_s"][2] == pytest.approx(0.0, abs=10)


def test_off_is_the_free_fit_exactly(monkeypatch):
    base = _chain(monkeypatch, "free", "off", "off")
    again = _chain(monkeypatch, "free", "off", "off")
    for a, b in zip(base, again, strict=True):
        assert a.keys() == b.keys() and "launch_spin" not in a
        np.testing.assert_array_equal(a["positions"], b["positions"])


def test_lateral_kick_bounces_every_ground_with_the_decoded_roll(monkeypatch):
    flights = _chain(monkeypatch, "racket", "racket", "lateral_kick")
    for flight in flights:
        for bounce in flight["bounces"]:
            v_in, v_out = np.asarray(bounce["v_in"]), np.asarray(bounce["v_out"])
            heading = np.r_[v_in[:2], 0.0] / np.linalg.norm(v_in[:2])
            assert bounce["lateral_roll_in"] == pytest.approx(float(bounce["w_in"] @ heading))
            assert abs(bounce["lateral_roll_used"]) < 70.0
            assert bounce["lateral_deflection_deg"] == pytest.approx(
                bounce_lateral.deflection_deg(v_in, v_out)
            )
            # never creates energy: translation + spin (solid-sphere-like inertia) after <= before
            alpha = bounce_lateral.impact.ALPHA * bounce_lateral.impact.R_BALL**2
            before = v_in @ v_in + alpha * np.asarray(bounce["w_in"]) @ bounce["w_in"]
            after = v_out @ v_out + alpha * np.asarray(bounce["w_out"]) @ bounce["w_out"]
            assert after <= before * (1 + 1e-9)


def _kick_scan(monkeypatch, params):
    monkeypatch.setattr(passive, "LATERAL_KICK", params)
    frames = np.arange(1.0, 40.0)
    values = np.linspace(-6.0, 6.0, 241)
    lateral = []
    with passive.using("lateral_kick"):
        for value in values:
            theta = np.r_[PARAMETERS[:6], 2.5, 0.5, value]
            lateral.append(
                measured.simulate(theta, 0, frames, 25, "hard")[3][0]["lateral_kick_mps"]
            )
    slope = np.diff(lateral) / np.diff(values)
    return np.asarray(lateral), np.max(np.abs(np.diff(slope)))


def test_lateral_kick_is_smooth_in_the_launch_spin(monkeypatch):
    """No grip/slide kink: the first bounce's kick is C1 in the rifle parameter (0.05 steps).
    The sharp Coulomb form shows its kink in the same scan (slope jump ~0.86 m/s per 100 rad/s,
    the smooth form's largest slope change is ~0.06)."""
    _set(monkeypatch, "free", "off")
    lateral, smooth_jump = _kick_scan(monkeypatch, passive.LATERAL_KICK)
    assert smooth_jump < 0.15
    assert np.max(np.abs(lateral)) < 0.9  # the soft roll cap bounds the kick (m/s)
    _, sharp_jump = _kick_scan(monkeypatch, bounce_lateral.LateralParams(mode="coulomb"))
    assert sharp_jump > 0.5


def test_flight_cache_key_follows_the_registry(monkeypatch):
    _set(monkeypatch, "racket", "off")
    cache = FlightCache()
    theta = np.r_[PARAMETERS[:6], 2.5, 0.5, 1.5]
    frames = np.arange(1.0, 30.0)
    rifle.register({"launch_frames": [0.0], "bounds": [1.5]}, replace=True)
    wide = cache.simulate(0, measured.simulate, theta, 0.0, frames, 25.0, "hard")
    rifle.register({"launch_frames": [0.0], "bounds": [0.1]}, replace=True)
    narrow = cache.simulate(0, measured.simulate, theta, 0.0, frames, 25.0, "hard")
    assert cache.misses == 2
    assert not np.allclose(wide[0], narrow[0])


def test_gpu_fit_takes_the_ported_package_and_refuses_it_on_rollback(monkeypatch):
    from cv.experiments.gpu_fit import gpu_fit

    scene = _scene()
    monkeypatch.setenv(rifle.VARIABLE, "racket")
    gpu_fit._check_scene(scene, {})  # ported: no refusal
    with passive.using("lateral_kick"):
        gpu_fit._check_scene(scene, {})
    monkeypatch.setenv(gpu_fit.SPIN_PACKAGE_ENV, "off")
    with pytest.raises(gpu_fit.Unsupported):
        gpu_fit._check_scene(scene, {})
    monkeypatch.setenv(rifle.VARIABLE, "free")
    with passive.using("lateral_kick"), pytest.raises(gpu_fit.Unsupported):
        gpu_fit._check_scene(scene, {})
    with passive.using("coupled_slip"), pytest.raises(gpu_fit.Unsupported):
        monkeypatch.delenv(gpu_fit.SPIN_PACKAGE_ENV)
        gpu_fit._check_scene(scene, {})  # never ported


def test_candidate_bounds_replays_a_candidate_under_its_own_record_only():
    rifle.clear()
    rifle.register({"launch_frames": [10.0], "bounds": [0.5], "planes": [None]})
    record = {"launch_frames": [20.0], "bounds": [0.3], "planes": [(0.1, 0.2, 0.3)]}
    with rifle.candidate_bounds(record):
        assert rifle._REGISTRY.get() == ({20.0: 0.3}, {20.0: (0.1, 0.2, 0.3)})
    assert rifle._REGISTRY.get() == ({10.0: 0.5}, {})
    with rifle.candidate_bounds(None):
        assert rifle._REGISTRY.get() == ({10.0: 0.5}, {})
    rifle.clear()
