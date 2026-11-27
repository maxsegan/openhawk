"""Sideways kick at a court bounce from spin about the ball's horizontal heading ("roll").

Research add-on to the measured, heading-preserving bounce law
(``physics.bounce_reference.court_bounce``). That law keeps the incoming horizontal heading and
calibrates the forward and vertical channels on Hawk-Eye; it discards roll spin. A point
contact under friction cannot do that: spin about the heading slides the bottom of the ball
sideways, and friction pushes the ball the other way. Spin about the court normal (vertical
side spin) leaves the contact point still and gives no kick; topspin and backspin act along
the heading and are what the measured law already covers.

The kick here is one lateral friction impulse, per unit mass, in the heading frame::

    Jn = (1 + e_y) * v_down                    normal impulse (the measured law's e_y)
    s_f = v_h - R * w_top                      forward slip of the contact point
    s_l = R * w_roll_used                      lateral slip (v_l = 0 by frame choice)
    G   = a/(1+a) * (1 + e_x)                  grip: reverses s_l by e_x (a = J/(m R^2))
    B   = lateral_friction_ratio * mu * Jn     friction budget available to the slip
    j_l = -s_l * min(G, B / |s|)               "coulomb": isotropic sliding direction, sharp
    j_l = -s_l * G / sqrt(1 + (G |s| / B)^2)   "smooth":  same limits, no kink at grip/slide

with ``|s| = hypot(s_f, s_l)``: while the ball slides, friction points along the total slip,
so a large forward slip leaves only a share ``s_l/|s|`` of the budget to the side. The roll
spin takes the matching angular impulse ``w_roll += j_l / (a R)``. Both forms are energy
non-increasing in the lateral channel for ``e_x <= 1`` (the impulse never exceeds
``2a/(1+a) |s_l|``). ``lateral_friction_ratio`` (anisotropy) and the roll guard are the only
knobs; at ratio 1 with no guard the "coulomb" form equals the lateral channel of
``physics.impact.court_bounce_vector`` in its sliding regime.

Guard (``roll_cap``, ``roll_shrink``): the roll spin a fitter reports is weakly identified
(free flight only sees it through the descent angle), and spin parked at a bound becomes a
large false kick. ``w_roll_used = roll_shrink * clip(w_roll, -roll_cap, roll_cap)`` in the
"coulomb" form and ``roll_shrink * roll_cap * tanh(w_roll / roll_cap)`` in the "smooth" form
(no kink, so finite-difference Jacobians in a fitter stay well behaved). The
default guard is the one recommended in ``cv/experiments/bounce_sidespin/REPORT.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from physics import impact

MODES = ("off", "coulomb", "smooth")


@dataclass(frozen=True)
class LateralParams:
    mode: str = "off"
    lateral_friction_ratio: float = 1.0
    roll_cap: float = math.inf  # rad/s
    roll_shrink: float = 1.0
    tangential_restitution: float = impact.E_X_COURT

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not (math.isfinite(self.lateral_friction_ratio) and self.lateral_friction_ratio >= 0):
            raise ValueError("lateral_friction_ratio must be finite and >= 0")
        if not (self.roll_cap >= 0):  # inf allowed, NaN rejected
            raise ValueError("roll_cap must be >= 0")
        if not (math.isfinite(self.roll_shrink) and 0 <= self.roll_shrink <= 1):
            raise ValueError("roll_shrink must be in [0, 1]")
        if not (0 <= self.tangential_restitution <= 1):
            raise ValueError("tangential_restitution must be in [0, 1]")


@dataclass(frozen=True)
class LateralKick:
    velocity: np.ndarray  # outgoing velocity with the kick added
    spin: np.ndarray  # outgoing spin with the roll impulse applied
    impulse_mps: float  # signed lateral velocity change along the left-of-heading axis
    # (positive impulse = kick to the LEFT = negative ``deflection_deg``)
    roll_in: float
    roll_used: float
    regime: str  # "off", "grip", "slide" (sharp form), "smooth"


def heading_frame(velocity) -> tuple[np.ndarray, np.ndarray]:
    """Unit horizontal heading and its left-hand lateral axis (= the topspin axis)."""
    h = np.array([velocity[0], velocity[1], 0.0], float)
    n = float(np.linalg.norm(h))
    if not n > 0.0:
        raise ValueError("lateral kick needs horizontal travel")
    h /= n
    return h, np.array([-h[1], h[0], 0.0])


def guarded_roll(roll: float, params: LateralParams) -> float:
    """Roll spin after the cap: hard clip ("coulomb") or soft tanh cap ("smooth")."""
    cap = params.roll_cap
    if math.isinf(cap):
        return float(roll)
    if params.mode == "smooth":
        return cap * math.tanh(roll / cap) if cap > 0 else 0.0
    return float(min(max(roll, -cap), cap))


def lateral_impulse(
    forward_slip: float,
    lateral_slip: float,
    normal_impulse: float,
    mu: float,
    params: LateralParams,
) -> tuple[float, str]:
    """Signed lateral impulse per unit mass for the given slips (scalar core, GPU-portable)."""
    if params.mode == "off" or lateral_slip == 0.0:
        return 0.0, "off" if params.mode == "off" else params.mode
    grip = impact.ALPHA / (1.0 + impact.ALPHA) * (1.0 + params.tangential_restitution)
    budget = params.lateral_friction_ratio * mu * max(normal_impulse, 0.0)
    slip = math.hypot(forward_slip, lateral_slip)
    if params.mode == "coulomb":
        if grip * slip <= budget:
            return -grip * lateral_slip, "grip"
        return -lateral_slip * budget / slip, "slide"
    if budget <= 0.0:
        return 0.0, "smooth"
    return -grip * lateral_slip / math.sqrt(1.0 + (grip * slip / budget) ** 2), "smooth"


def apply(
    velocity_in,
    spin_in,
    velocity_out,
    spin_out,
    *,
    restitution: float,
    surface: str,
    params: LateralParams,
) -> LateralKick:
    """Add the lateral kick to an already-computed heading-preserving rebound.

    ``velocity_in``/``spin_in`` are the incoming court-frame state; ``velocity_out``/``spin_out``
    the base law's outgoing state (its horizontal heading equals the incoming one). The base
    vertical and forward channels are returned unchanged.
    """
    v_in = np.asarray(velocity_in, float)
    w_in = np.asarray(spin_in, float)
    v_out = np.array(velocity_out, float)
    w_out = np.array(spin_out, float)
    for name, x in (
        ("velocity_in", v_in),
        ("spin_in", w_in),
        ("velocity_out", v_out),
        ("spin_out", w_out),
    ):
        if x.shape != (3,) or not np.isfinite(x).all():
            raise ValueError(f"{name} must be a finite three-vector")
    if not v_in[2] < 0.0:
        raise ValueError("lateral kick needs a descending ball")
    heading, lateral = heading_frame(v_in)
    roll_in = float(w_in @ heading)
    if params.mode == "off":
        return LateralKick(v_out, w_out, 0.0, roll_in, 0.0, "off")
    roll_used = params.roll_shrink * guarded_roll(roll_in, params)
    radius = impact.R_BALL
    forward_slip = float(v_in[:2] @ heading[:2]) - radius * float(w_in @ lateral)
    lateral_slip = radius * roll_used
    mu = impact.SURFACES[surface][1]
    normal_impulse = (1.0 + float(restitution)) * -float(v_in[2])
    j, regime = lateral_impulse(forward_slip, lateral_slip, normal_impulse, mu, params)
    v_out = v_out + j * lateral
    # The roll channel exchanges momentum with the lateral impulse; only the part of the roll
    # the guard let through is spun down, so a guarded-away roll is carried unchanged.
    w_out = (
        w_out - float(w_out @ heading) * heading + (roll_in + j / (impact.ALPHA * radius)) * heading
    )
    return LateralKick(v_out, w_out, j, roll_in, roll_used, regime)


def deflection_deg(velocity_in, velocity_out) -> float:
    """Signed heading change across the bounce, positive clockwise seen from above (to the
    right of travel): the convention of ``cv.validation.hawkeye_bounce_model.measure_pair``."""
    heading, lateral = heading_frame(velocity_in)
    return math.degrees(math.atan2(-float(velocity_out @ lateral), float(velocity_out @ heading)))
