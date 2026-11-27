"""Rifle-spin limit for the S6 whole-point fit (``TENNIS_S6_RIFLE_SPIN``).

S6 fits every flight with three launch spin components ``[top, side, rifle]`` (hundreds of
rad/s, box +-6). Rifle spin (about the direction of travel) makes no Magnus force at launch, so
the pictures barely identify it, and the free fit parks it at its +-600 rad/s bound on 32-58% of
flights. A racket hit cannot make much of it: under the Cross 2005 impact model (3D isotropic
extension, ``cv/experiments/racket_impact``) spin about the face normal passes through and the
string-bed adds spin only perpendicular to the normal, so the largest rifle spin any physical
racket state allows is ~83 rad/s for the median groundstroke (p90 154) and 0 for a serve from a
still toss. Tying rifle to the racket costs +0.05 px held out and moves nothing against Hawk-Eye
(racket impact lane, 2026-10-12).

Modes (one switch; ``free`` is today's fit and the rollback):

* ``free``: box +-6 on every component (unchanged).
* ``zero``: rifle box +-``ZERO_BOUND`` on every flight. Not fixed exactly at 0 because several
  seeds clip to ``lower + 1e-5`` and a degenerate box rejects them; 10 rad/s is negligible.
* ``racket``: per flight, the racket-implied bound where a fitted contact anchors the launch:
  - serve (first flight, serve origin): toss at rest, so the racket allows no rifle spin:
    ``ZERO_BOUND``;
  - a flight launched at a fitted racket contact: the largest |rifle| over physical racket states
    mapping the seed's incoming ball (velocity and spin arriving at the contact) to its outgoing
    velocity, plus ``SEED_MARGIN`` for the seed-to-fit drift, within
    ``[ZERO_BOUND, RALLY_CAP]``;
  - a first flight from a rally or unknown origin (its incoming ball is not fitted):
    ``UNANCHORED_BOUND`` = 150 rad/s, the 90th percentile racket allowance on 13,516
    groundstrokes.

The bound is computed once from the refine initializer, so every restart, the GPU fit and the
certifying solve see the same box. The initializer's rifle is projected into it.

The later shared-refinement stages build their own local spin boxes. So that none of them can
reintroduce a large rifle spin, the flight model itself caps the EFFECTIVE rifle component where
it decodes a launch (``effective``): each flight's own bound, looked up by its launch frame
(``register``: the main refine registers its per-flight bounds, and the stage re-registers the
selected search fit's bounds before refinement), else ``RALLY_CAP`` in racket mode and
``ZERO_BOUND`` in zero mode. Beyond the cap the parameter has no effect. Results report the
effective value (``result_record``).

Ball-only physical spin tie (``TENNIS_S6_SPIN_TIE=racket``, default ``off``; swing-spin lane
2026-10-12, ``cv/experiments/spin_integration/REPORT.md``): the rifle bound above keeps only the
largest rifle spin a racket allows. Over the physical racket states that map one contact's
incoming ball to its outgoing velocity, the outgoing spins lie on a plane in [top, side, rifle]
(rms 0.1-0.5 rad/s off it on 300 Hawk-Eye-matched groundstrokes): the racket fixes the rifle
spin once the top and side spin are known. With the tie on, a flight launched at a fitted racket
contact decodes ``rifle = a + b*top + c*side + clip(parameter, +-TIE_SLACK)``, the plane taken
from the same seed replay as the bound and the slack (25 rad/s, the bound's seed margin) leaving
room for the seed-to-fit drift of the outgoing velocity (~6 rad/s per m/s). A serve from a still
toss has the plane 0 (rifle exactly 0 for any face). A first flight from a rally or unknown
origin has no fitted incoming ball and keeps the bound only. The tie implies the racket bounds
(it cannot combine with ``zero``) and its effective rifle is still clipped to them. Top and side
stay free: the racket family spans about +-780 rad/s in each, wider than the +-600 box.
"""

from __future__ import annotations

import math
import os
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

VARIABLE = "TENNIS_S6_RIFLE_SPIN"
MODES = ("free", "zero", "racket")
VERSION = "s6_rifle_spin_v1"
SPIN_BOUND = 6.0  # the free box, hundreds of rad/s
ZERO_BOUND = 0.1  # 10 rad/s
UNANCHORED_BOUND = 1.5  # 150 rad/s
SEED_MARGIN = 0.25  # 25 rad/s
RALLY_CAP = 2.0  # 200 rad/s

# Cross 2005 direct fits (Yavetz eqs 5-7) and the apparent hand-held COR, as physics.impact.
_NORMALS = 1500
MAX_INCIDENCE_DEG = 60.0
MAX_BRUSH_DEG = 70.0
MAX_RACKET_SPEED = 48.0
MIN_FORWARD_SPEED = -2.0

TIE_VARIABLE = "TENNIS_S6_SPIN_TIE"
TIE_MODES = ("off", "racket")
TIE_VERSION = "s6_spin_tie_v1"
TIE_SLACK = 0.25  # 25 rad/s about the racket plane

_ORIGIN = {"role": "unspecified"}
# Per-flight registrations, (bounds, planes), replaced (never mutated) on every change, in a
# context variable so threads started with ``copy_context`` (the cooperative GPU branches) keep
# their own: bounds map launch frame -> rifle bound (hundreds of rad/s); planes map launch frame
# -> racket plane (a, b, c), rifle = a + b*top + c*side, all in hundreds of rad/s.
_REGISTRY: ContextVar[tuple[dict, dict]] = ContextVar("s6_rifle_registry", default=({}, {}))
# False while a caller relaunches a flight from a bounce (not a racket launch): no decode.
_LAUNCH_DECODE: ContextVar[bool] = ContextVar("s6_rifle_launch_decode", default=True)
FRAME_TOLERANCE = 3.0


def tie_mode() -> str:
    value = os.environ.get(TIE_VARIABLE, "off")
    if value not in TIE_MODES:
        raise ValueError(f"{TIE_VARIABLE} must be one of {TIE_MODES}, got {value!r}")
    return value


def mode() -> str:
    """The rifle mode in force: ``TENNIS_S6_RIFLE_SPIN``, raised to ``racket`` by the spin tie."""
    value = os.environ.get(VARIABLE, "free")
    if value not in MODES:
        raise ValueError(f"{VARIABLE} must be one of {MODES}, got {value!r}")
    if tie_mode() != "off":
        if value == "zero":
            raise ValueError(
                f"{TIE_VARIABLE}=racket ties rifle to the racket; {VARIABLE}=zero conflicts"
            )
        return "racket"
    return value


def decode_cap() -> float | None:
    """Cap on the effective rifle parameter at decode (hundreds of rad/s); None when free."""
    current = mode()
    return None if current == "free" else (ZERO_BOUND if current == "zero" else RALLY_CAP)


def clear() -> None:
    """Forget every registered per-flight bound and plane (a new fit's bounds replace them)."""
    _REGISTRY.set(({}, {}))


def register(record: dict | None, *, replace: bool = False) -> None:
    """Per-flight bounds (and racket planes) of a ``flight_bounds`` record, keyed by launch frame,
    for ``effective``. ``replace`` first drops every earlier registration (other candidates')."""
    if not record or "launch_frames" not in record:
        return
    bounds, planes_by_frame = ({}, {}) if replace else (dict(x) for x in _REGISTRY.get())
    planes = record.get("planes") or [None] * len(record["bounds"])
    for frame, bound, plane in zip(record["launch_frames"], record["bounds"], planes, strict=True):
        key = round(float(frame), 3)
        bounds[key] = float(bound)
        if plane is None:
            planes_by_frame.pop(key, None)
        else:
            planes_by_frame[key] = tuple(float(x) for x in plane)
    _REGISTRY.set((bounds, planes_by_frame))


@contextmanager
def candidate_bounds(record: dict | None):
    """Replay a recorded candidate under its own per-flight bounds and planes only (its fit's
    ``rifle_spin`` record), as it was fitted; no record leaves the registry unchanged."""
    if not record or "launch_frames" not in record:
        yield
        return
    token = _REGISTRY.set(({}, {}))
    try:
        register(record)
        yield
    finally:
        _REGISTRY.reset(token)


@contextmanager
def not_a_launch():
    """Simulations started inside are relaunches from a bounce, not racket launches: their spin
    is the bounce's physical output, so no rifle cap or racket plane applies."""
    token = _LAUNCH_DECODE.set(False)
    try:
        yield
    finally:
        _LAUNCH_DECODE.reset(token)


def cache_token() -> tuple:
    """Everything ``effective`` reads beyond theta, for caches keyed on the raw parameters."""
    current = mode()
    if current == "free":
        return ()
    return (
        "s6_rifle_spin",
        current,
        tie_mode(),
        _LAUNCH_DECODE.get(),
        tuple(sorted(_REGISTRY.get()[0].items())),
        tuple(sorted(_REGISTRY.get()[1].items())),
    )


def _nearest(registry: dict, f0: float | None):
    if f0 is None or not registry:
        return None
    frame = min(registry, key=lambda f: abs(f - float(f0)))
    return frame if abs(frame - float(f0)) <= FRAME_TOLERANCE else None


def flight_cap(f0: float | None) -> float | None:
    cap = decode_cap()
    if cap is None:
        return cap
    bounds = _REGISTRY.get()[0]
    frame = _nearest(bounds, f0)
    return cap if frame is None else min(cap, bounds[frame])


def flight_plane(f0: float | None) -> tuple[float, float, float] | None:
    """The tied flight's racket plane (hundreds of rad/s), or None (tie off, or no plane)."""
    if tie_mode() == "off":
        return None
    planes = _REGISTRY.get()[1]
    frame = _nearest(planes, f0)
    return None if frame is None else planes[frame]


def effective_rifle(theta, f0: float | None = None) -> float:
    """The rifle component (hundreds of rad/s) the flight model decodes from ``theta``."""
    value = float(theta[8])
    cap = flight_cap(f0)
    if cap is None:
        return value
    plane = flight_plane(f0)
    if plane is not None:
        a, b, c = plane
        value = (
            a + b * float(theta[6]) + c * float(theta[7]) + min(max(value, -TIE_SLACK), TIE_SLACK)
        )
    return min(max(value, -cap), cap)


def effective(theta, f0: float | None = None):
    """``theta`` with its rifle parameter (index 8) replaced by the decoded rifle: capped at the
    flight's bound (by launch frame ``f0``) or ``decode_cap``, and on the racket plane when the
    spin tie is on. Unchanged when free or already equal (the same object is returned)."""
    if len(theta) < 9 or decode_cap() is None or not _LAUNCH_DECODE.get():
        return theta
    value = effective_rifle(theta, f0)
    if value == float(theta[8]):
        return theta
    capped = np.array(theta, float)
    capped[8] = value
    return capped


def records_on() -> bool:
    """Whether fitted flights carry a ``launch_spin`` record: any package switch is on (with
    every switch off the outputs stay byte-identical to the free fit's)."""
    from cv.experiments.connected_shooting import passive_bounce

    return decode_cap() is not None or passive_bounce.active() == "lateral_kick"


def launch_record(theta, f0: float | None) -> dict:
    """The launch spin a flight model decodes from ``theta`` (rad/s): [top, side, rifle] in the
    velocity-aligned basis, the court-frame vector, and the rifle parameter it came from."""
    from cv.pipeline.rich_ball_physics import spin_vector

    theta = np.asarray(theta, float)
    decoded = np.asarray(effective(theta, f0), float)
    cap = flight_cap(f0)
    return {
        "top_side_rifle_rad_s": [round(100.0 * float(x), 3) for x in decoded[6:9]],
        "xyz_rad_s": [round(float(x), 3) for x in spin_vector(decoded)],
        "rifle_parameter_rad_s": round(100.0 * float(theta[8]), 3),
        "rifle_mode": mode(),
        "rifle_cap_rad_s": None if cap is None else round(100.0 * cap, 2),
        "spin_tie": flight_plane(f0) is not None,
    }


def result_record(parameters, flights: int, launch_frames=None) -> dict | None:
    """Per-flight effective rifle spin (rad/s) of a single-shooting parameter vector, decoded with
    each flight's own bound (and plane) when ``launch_frames`` are given."""
    cap = decode_cap()
    if cap is None:
        return None
    p = np.asarray(parameters, float)
    if flights < 1 or len(p) < 3 + 6 * flights:
        return None
    frames = list(launch_frames) if launch_frames is not None else [None] * flights
    if len(frames) != flights:
        frames = [None] * flights
    spins = [p[3 + 3 * flights + 3 * k : 6 + 3 * flights + 3 * k] for k in range(flights)]
    decoded = [
        effective_rifle(np.r_[np.zeros(6), spin], frame) for spin, frame in zip(spins, frames)
    ]
    caps = [flight_cap(frame) for frame in frames]
    record = {
        "mode": mode(),
        "version": VERSION,
        "decode_cap_rad_s": round(100.0 * cap, 2),
        "flight_cap_rad_s": [round(100.0 * float(c), 2) for c in caps],
        "effective_rifle_rad_s": [round(100.0 * v, 2) for v in decoded],
        "parameter_beyond_cap": [
            bool(abs(float(s[2])) > c + 1e-9) for s, c in zip(spins, caps, strict=True)
        ],
    }
    if tie_mode() != "off":
        planes = [flight_plane(frame) for frame in frames]
        record["spin_tie"] = {
            "mode": tie_mode(),
            "version": TIE_VERSION,
            "slack_rad_s": round(100.0 * TIE_SLACK, 2),
            "tied": [plane is not None for plane in planes],
            "plane_hundreds": [
                None if plane is None else [round(x, 6) for x in plane] for plane in planes
            ],
        }
    return record


def set_origin_role(role: str | None) -> None:
    """The first contact's role for this process's fits (``s6_first_contact_role``):
    ``unspecified`` is a serve; ``rally`` and ``unknown`` have no fitted incoming ball."""
    _ORIGIN["role"] = role or "unspecified"


def origin_role() -> str:
    return _ORIGIN["role"]


def spin_axes(velocity) -> np.ndarray:
    """Rows: topspin, sidespin, rifle axes as in ``physics_events.spin_vector``."""
    travel = np.asarray(velocity, float) / max(float(np.linalg.norm(velocity)), 1e-9)
    top = np.cross([0.0, 0.0, 1.0], travel)
    norm = np.linalg.norm(top)
    top = top / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0])
    side = np.cross(travel, top)
    return np.vstack([top, side / np.linalg.norm(side), travel])


def _hemisphere(direction: np.ndarray, count: int) -> np.ndarray:
    direction = direction / np.linalg.norm(direction)
    i = np.arange(count) + 0.5
    cos_max = math.cos(math.radians(89.0))
    cos_t = 1.0 - (1.0 - cos_max) * i / count
    sin_t = np.sqrt(1.0 - cos_t**2)
    phi = np.pi * (1.0 + 5**0.5) * i
    helper = np.array([1.0, 0.0, 0.0]) if abs(direction[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(direction, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(direction, e1)
    return (
        (sin_t * np.cos(phi))[:, None] * e1
        + (sin_t * np.sin(phi))[:, None] * e2
        + cos_t[:, None] * direction
    )


def racket_rifle_limit(v_in, w_in, v_out) -> float | None:
    """Largest |rifle| (rad/s) of the outgoing spin over physical racket states mapping
    (v_in, w_in) to v_out; None when no physical state exists."""
    family = racket_spin_family(v_in, w_in, v_out)
    if family is None:
        return None
    travel = np.asarray(v_out, float) / np.linalg.norm(v_out)
    return float(np.max(np.abs(family @ travel)))


PLANE_MIN_STATES = 12
PLANE_MAX_RMS = 5.0  # rad/s off the fitted plane; beyond it the contact keeps the bound only


def racket_rifle_plane(v_in, w_in, v_out) -> dict | None:
    """The plane ``rifle = a + b*top + c*side`` (rad/s; ``spin_axes(v_out)`` components) through
    the outgoing spins of every physical racket state mapping (v_in, w_in) to v_out, by least
    squares, with its rms and the family's top/side ranges; None without enough states."""
    family = racket_spin_family(v_in, w_in, v_out)
    if family is None or len(family) < PLANE_MIN_STATES:
        return None
    top, side, rifle = (family @ spin_axes(v_out).T).T
    design = np.c_[np.ones_like(top), top, side]
    coefficients, *_ = np.linalg.lstsq(design, rifle, rcond=None)
    rms = float(np.sqrt(np.mean((rifle - design @ coefficients) ** 2)))
    return {
        "coefficients": [float(x) for x in coefficients],
        "rms_rad_s": rms,
        "states": int(len(family)),
        "top_range_rad_s": [float(top.min()), float(top.max())],
        "side_range_rad_s": [float(side.min()), float(side.max())],
    }


def racket_spin_family(v_in, w_in, v_out) -> np.ndarray | None:
    """Outgoing spins (rad/s, court frame) of the physical racket states mapping (v_in, w_in) to
    v_out over the Fibonacci face scan (Cross 2005, 3D isotropic); None when there is none."""
    from physics import impact

    a, b, c, d = impact.RA, impact.RB, impact.RC, impact.RD
    e_a, radius = impact.E_N_RACKET, impact.R_BALL
    v_in, w_in, v_out = (np.asarray(x, float) for x in (v_in, w_in, v_out))
    impulse = v_out - v_in
    if not np.isfinite(np.r_[v_in, w_in, v_out]).all() or np.linalg.norm(impulse) < 1e-6:
        return None
    n = _hemisphere(impulse, _NORMALS)
    q = radius * np.cross(w_in, n)
    vin_n = n @ v_in
    vout_n = n @ v_out
    q_t = q - np.sum(q * n, axis=1, keepdims=True) * n
    V = ((vout_n + e_a * vin_n) / (1.0 + e_a))[:, None] * n + (
        (v_out - vout_n[:, None] * n) - a * (v_in - vin_n[:, None] * n) - b * q_t
    ) / (1.0 - a)
    u = v_in - V
    un = np.sum(u * n, axis=1)
    speed = np.linalg.norm(V, axis=1)
    cos_inc = -un / np.maximum(np.linalg.norm(u, axis=1), 1e-9)
    cos_brush = np.sum(V * n, axis=1) / np.maximum(speed, 1e-9)
    feasible = (
        (un < 0)
        & (cos_inc >= math.cos(math.radians(MAX_INCIDENCE_DEG)))
        & (speed <= MAX_RACKET_SPEED)
        & ((speed <= 3.0) | (cos_brush >= math.cos(math.radians(MAX_BRUSH_DEG))))
        & (np.sum(V * n, axis=1) >= MIN_FORWARD_SPEED)
    )
    if not feasible.any():
        return None
    n, q, u, un = n[feasible], q[feasible], u[feasible], un[feasible]
    u_t = u - un[:, None] * n
    q2 = c * q + d * u_t
    return np.sum(w_in * n, axis=1, keepdims=True) * n + np.cross(n, q2) / radius


def _arriving_spin(flight: dict, launch_spin: np.ndarray, decay_per_m: float) -> np.ndarray:
    """Spin arriving at the flight's end: after its last bounce, decayed along the path."""
    positions = np.asarray(flight["positions"], float)
    spin = launch_spin
    tail = np.vstack([np.asarray(flight["start_xyz"], float)[None], positions])
    bounces = flight.get("bounces") or []
    if bounces:
        last = bounces[-1]
        w_out = last.get("w_out") if isinstance(last, dict) else None
        if w_out is None:
            return np.zeros(3)
        spin = np.asarray(w_out, float)
        x = np.asarray(last.get("x", tail[0]), float)
        tail = tail[int(np.argmin(np.linalg.norm(tail - x, axis=1))) :]
    tail = np.vstack([tail, np.asarray(flight["end_xyz"], float)[None]])
    length = float(np.linalg.norm(np.diff(tail, axis=0), axis=1).sum())
    return spin * math.exp(decay_per_m * length)


def flight_bounds(scene, initial, spin_offset: int, current: str | None = None) -> dict | None:
    """Per-flight rifle bounds (hundreds of rad/s), their reasons and, with the spin tie, the
    racket planes; None when free. Registers the record for ``effective``.

    The seed is replayed flight by flight with only this record's own earlier flights
    registered, so each contact's incoming spin is the one the flight model will decode, and no
    other candidate's registration can leak into it."""
    current = current or mode()
    if current == "free":
        return None
    n = len(scene.contact_frames) - 1
    initial = np.asarray(initial, float)
    launch_frames = [round(float(f), 3) for f in scene.contact_frames[:-1]]
    if current == "zero":
        record = {
            "mode": current,
            "version": VERSION,
            "bounds": [ZERO_BOUND] * n,
            "reasons": ["zero"] * n,
            "launch_frames": launch_frames,
        }
        register(record)
        return record
    tie = tie_mode() != "off"
    role = origin_role()
    bounds, reasons, allowed, planes, plane_fits = [], [], [], [], []
    try:
        from cv.experiments.connected_shooting import model
        from cv.experiments.connected_shooting.fast_flight import SPIN_DECAY

        replayable = scene.parameterization == "single_shooting"
        size = 3 + 6 * n + (2 if scene.rebound_mode == "point_scales" else 0)
        decay = float(SPIN_DECAY)
    except Exception:  # noqa: BLE001 - an unreplayable seed falls back to the anchored cap
        replayable, decay = False, 0.0
    saved = _REGISTRY.get()
    try:
        for k in range(n):
            if k == 0:
                if role == "unspecified":
                    bounds.append(ZERO_BOUND)
                    reasons.append("serve_toss_at_rest")
                    planes.append((0.0, 0.0, 0.0) if tie else None)
                else:
                    bounds.append(UNANCHORED_BOUND)
                    reasons.append(f"unanchored_{role}_origin")
                    planes.append(None)
                allowed.append(None)
                plane_fits.append(None)
                continue
            limit = plane = None
            if replayable:
                clear()
                register({"launch_frames": launch_frames[:k], "bounds": bounds, "planes": planes})
                try:
                    flights = model.chain(scene, initial[:size])
                except Exception:  # noqa: BLE001 - as above
                    flights = None
                if flights is not None:
                    prev = flights[k - 1]
                    v_in = np.asarray(prev["velocities"][-1], float)
                    spins = initial[spin_offset : spin_offset + 3 * n].reshape(n, 3)
                    v_prev = initial[3 + 3 * (k - 1) : 6 + 3 * (k - 1)]
                    decoded = np.r_[np.zeros(3), v_prev, spins[k - 1]]
                    decoded = effective(decoded, launch_frames[k - 1])
                    w_launch = 100.0 * np.asarray(decoded[6:9]) @ spin_axes(v_prev)
                    w_in = _arriving_spin(prev, w_launch, decay)
                    v_out = initial[3 + 3 * k : 6 + 3 * k]
                    limit = racket_rifle_limit(v_in, w_in, v_out)
                    if tie and limit is not None:
                        plane = racket_rifle_plane(v_in, w_in, v_out)
            allowed.append(None if limit is None else round(limit, 2))
            if limit is None:
                bounds.append(RALLY_CAP)
                reasons.append("racket_no_physical_state_cap")
            else:
                bounds.append(float(np.clip(limit / 100.0 + SEED_MARGIN, ZERO_BOUND, RALLY_CAP)))
                reasons.append("racket_contact")
            if plane is not None and plane["rms_rad_s"] <= PLANE_MAX_RMS:
                a, b, c = plane["coefficients"]
                planes.append((a / 100.0, b, c))
            else:
                planes.append(None)
            plane_fits.append(
                None
                if plane is None
                else {
                    "rms_rad_s": round(plane["rms_rad_s"], 3),
                    "states": plane["states"],
                    "top_range_rad_s": [round(x, 1) for x in plane["top_range_rad_s"]],
                    "side_range_rad_s": [round(x, 1) for x in plane["side_range_rad_s"]],
                }
            )
    finally:
        _REGISTRY.set(saved)
    record = {
        "mode": current,
        "version": VERSION,
        "origin_role": role,
        "bounds": [round(b, 4) for b in bounds],
        "reasons": reasons,
        "seed_allowed_rad_s": allowed,
        "launch_frames": launch_frames,
    }
    if tie:
        record["spin_tie"] = TIE_VERSION
        record["planes"] = [
            None if plane is None else [float(x) for x in plane] for plane in planes
        ]
        record["plane_fits"] = plane_fits
        record["tie_slack"] = TIE_SLACK
    register(record)
    return record


def apply(lo, hi, initial, record: dict | None, spin_offset: int) -> None:
    """Narrow the rifle entries of ``lo``/``hi`` in place and project ``initial`` into them."""
    if record is None:
        return
    planes = record.get("planes") or [None] * len(record["bounds"])
    for k, (bound, plane) in enumerate(zip(record["bounds"], planes, strict=True)):
        index = spin_offset + 3 * k + 2
        # A tied flight's parameter is its offset from the racket plane: box +-TIE_SLACK.
        width = bound if plane is None else min(bound, TIE_SLACK)
        lo[index] = max(lo[index], -width)
        hi[index] = min(hi[index], width)
        if plane is not None:
            # keep the seed's rifle as nearly as the tie allows
            a, b, c = plane
            top, side = float(initial[index - 2]), float(initial[index - 1])
            initial[index] = float(initial[index]) - (a + b * top + c * side)
        initial[index] = float(np.clip(initial[index], lo[index], hi[index]))


def summary(parameters, record: dict | None, spin_offset: int) -> dict | None:
    """Per-flight record for the result: bound, reason and the fitted rifle (rad/s)."""
    if record is None:
        return None
    p = np.asarray(parameters, float)
    fitted = [
        round(100.0 * float(p[spin_offset + 3 * k + 2]), 2) for k in range(len(record["bounds"]))
    ]
    at_bound = [
        bool(abs(f) >= 100.0 * b - 0.01) for f, b in zip(fitted, record["bounds"], strict=True)
    ]
    out = record | {"fitted_rifle_rad_s": fitted, "at_bound": at_bound}
    if record.get("planes") is not None:
        # with the tie the parameter is the offset from the plane; report the decoded rifle too
        decoded = []
        for k, (bound, plane) in enumerate(zip(record["bounds"], record["planes"], strict=True)):
            top, side, offset = (float(x) for x in p[spin_offset + 3 * k : spin_offset + 3 * k + 3])
            value = offset if plane is None else plane[0] + plane[1] * top + plane[2] * side
            if plane is not None:
                value += min(max(offset, -TIE_SLACK), TIE_SLACK)
            decoded.append(round(100.0 * min(max(value, -bound), bound), 2))
        out["effective_rifle_rad_s"] = decoded
    return out
