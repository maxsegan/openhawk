"""3D racket impact (Cross 2005 coefficients, isotropic extension) and its inversion.

Question: given a fitted incoming ball state and a fitted outgoing one, which racket states
(face normal ``n``, racket velocity ``V`` at the impact point, apparent normal COR ``e_A``)
explain the contact, and which of them agree with the hitter's fitted 3D pose?

Model (racket frame, ``n`` = unit face normal pointing from the strings toward the ball side
the ball leaves on; ``u = v_in - V`` is the incoming velocity relative to the moving racket):

    normal:      u_n' = -e_A * u_n                       (Cross e_n, "apparent" hand-held COR)
    tangential:  u_t' = a u_t + b q,   q' = c q + d u_t   (Cross 2005 direct fits, Yavetz eqs 5-7)
    where q = R (w x n) is the in-plane "rolling" velocity of the ball's contact point, so the
    contact slip is u_t - q exactly as in the scalar model (v_t - R w). Spin about the face
    normal is unchanged (point contact). Outgoing spin: w' = (w.n) n + (n x q') / R.

This is a 3D isotropic extension of a planar model (the planar case reproduces
``physics.impact.racket_impact`` exactly). Cross assumes incidence within ~45 deg of the normal;
we flag incidence beyond ``MAX_INCIDENCE_DEG``. Racket angular velocity does not enter the ball
map directly: only the velocity of the impact point matters, and racket recoil/rotation is
folded into the apparent coefficients. Angular velocity enters through the pose check, where
the head velocity must equal the wrist velocity plus a rigid rotation about the wrist.

Key property used throughout: for ANY face normal ``n`` (with the ball approaching the face)
there is exactly one racket velocity ``V(n)`` that maps ``v_in`` to ``v_out``:

    V_n = (v_out.n + e_A v_in.n) / (1 + e_A)
    V_t = (v_out_t - a v_in_t - b q_t) / (1 - a)

So velocities alone never identify the face; the solution family is two-dimensional (the
face normal). Outgoing spin, or the pose (face perpendicular to the shaft, head velocity tied
to the wrist), is what selects a member.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from physics import impact

R_BALL = impact.R_BALL
CROSS = (impact.RA, impact.RB, impact.RC, impact.RD)
E_A = impact.E_N_RACKET

MAX_INCIDENCE_DEG = 60.0  # Cross validated <= 45 deg; allow a margin before calling it unphysical
MAX_BRUSH_DEG = 70.0  # angle between racket velocity and face normal (pure brush = 90 deg)
MAX_SPEED = {"serve": 60.0, "rally": 48.0}  # racket impact-point speed bounds, m/s
MIN_FORWARD_SPEED = -2.0  # V.n: the face may not move backwards faster than a block's recoil


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def forward(v_in, w_in, n, V, e_a: float = E_A, coeffs=CROSS):
    """Outgoing ball velocity and spin for racket state (n, V). Arrays broadcast over n/V."""
    a, b, c, d = coeffs
    v_in = np.asarray(v_in, float)
    w_in = np.asarray(w_in, float)
    n = unit(n)
    V = np.asarray(V, float)
    u = v_in - V
    un = np.sum(u * n, axis=-1, keepdims=True)
    u_t = u - un * n
    q = R_BALL * np.cross(w_in, n)
    u_t2 = a * u_t + b * q
    q2 = c * q + d * u_t
    v_out = V + u_t2 - e_a * un * n
    w_n = np.sum(w_in * n, axis=-1, keepdims=True)
    w_out = w_n * n + np.cross(n, q2) / R_BALL
    return v_out, w_out


def velocity_for_normal(v_in, w_in, v_out, n, e_a: float = E_A, coeffs=CROSS) -> np.ndarray:
    """The unique racket velocity V(n) that maps v_in to v_out exactly (vectorised over n)."""
    a, b, _, _ = coeffs
    n = unit(n)
    v_in = np.asarray(v_in, float)
    v_out = np.asarray(v_out, float)
    q = R_BALL * np.cross(np.asarray(w_in, float), n)
    vin_n = np.sum(v_in * n, axis=-1, keepdims=True)
    vout_n = np.sum(v_out * n, axis=-1, keepdims=True)
    V_n = (vout_n + e_a * vin_n) / (1.0 + e_a)
    vin_t = v_in - vin_n * n
    vout_t = v_out - vout_n * n
    q_t = q - np.sum(q * n, axis=-1, keepdims=True) * n
    V_t = (vout_t - a * vin_t - b * q_t) / (1.0 - a)
    return V_n * n + V_t


def hemisphere(direction: np.ndarray, count: int = 4000, max_angle_deg: float = 89.0):
    """Fibonacci directions within ``max_angle_deg`` of ``direction``."""
    direction = unit(direction)
    i = np.arange(count) + 0.5
    cos_max = np.cos(np.radians(max_angle_deg))
    cos_t = 1.0 - (1.0 - cos_max) * i / count
    sin_t = np.sqrt(1.0 - cos_t**2)
    phi = np.pi * (1.0 + 5**0.5) * i
    local = np.column_stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t])
    helper = np.array([1.0, 0.0, 0.0]) if abs(direction[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = unit(np.cross(direction, helper))
    e2 = np.cross(direction, e1)
    return local[:, :1] * e1 + local[:, 1:2] * e2 + local[:, 2:3] * direction


def angle_deg(a, b) -> np.ndarray:
    a = unit(a)
    b = unit(b)
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)))


@dataclass
class Family:
    normals: np.ndarray  # (N, 3) candidate face normals
    V: np.ndarray  # (N, 3) exact racket velocity per normal
    speed: np.ndarray
    incidence_deg: np.ndarray  # angle between -u and n
    brush_deg: np.ndarray  # angle between V and n
    feasible: np.ndarray  # physical bounds met
    spin_residual: np.ndarray | None  # rad/s, top+side components vs fitted outgoing spin


def solution_family(
    v_in,
    w_in,
    v_out,
    *,
    kind: str = "rally",
    w_out=None,
    e_a: float = E_A,
    count: int = 4000,
) -> Family:
    """Scan face normals in the outgoing hemisphere; V(n) is exact for each one.

    Normals are searched within 89 deg of the impulse direction (v_out - v_in): the normal
    impulse always points along +n, so normals beyond 90 deg cannot push the ball out.
    """
    v_in = np.asarray(v_in, float)
    v_out = np.asarray(v_out, float)
    w_in = np.zeros(3) if w_in is None else np.asarray(w_in, float)
    normals = hemisphere(v_out - v_in, count)
    V = velocity_for_normal(v_in, w_in, v_out, normals, e_a)
    u = v_in - V
    un = np.sum(u * normals, axis=1)
    speed = np.linalg.norm(V, axis=1)
    incidence = angle_deg(-u, normals)
    brush = np.where(speed > 3.0, angle_deg(V, normals), 0.0)
    vn = np.sum(V * normals, axis=1)
    feasible = (
        (un < 0)
        & (incidence <= MAX_INCIDENCE_DEG)
        & (speed <= MAX_SPEED["serve" if kind == "serve" else "rally"])
        & (brush <= MAX_BRUSH_DEG)
        & (vn >= MIN_FORWARD_SPEED)
    )
    spin_residual = None
    if w_out is not None and np.all(np.isfinite(w_out)):
        _, w_pred = forward(v_in, w_in, normals, V, e_a)
        spin_residual = spin_mismatch(w_pred, np.asarray(w_out, float), v_out)
    return Family(normals, V, speed, incidence, brush, feasible, spin_residual)


def spin_frame(v_out) -> tuple[np.ndarray, np.ndarray]:
    """Unit axes for topspin and sidespin of a ball leaving along v_out.

    Topspin axis: horizontal, perpendicular to travel, signed so that +topspin dips the ball
    (Magnus w x v points down). Sidespin axis: perpendicular to travel and the topspin axis.
    """
    d = unit(v_out)
    top = np.cross(np.array([0.0, 0.0, 1.0]), d)
    top = top / max(np.linalg.norm(top), 1e-9)
    side = np.cross(top, d)
    return top, side


def spin_components(w, v_out) -> tuple[float, float, float]:
    top, side = spin_frame(v_out)
    d = unit(v_out)
    w = np.asarray(w, float)
    return float(w @ top), float(w @ side), float(w @ d)


def spin_mismatch(w_pred: np.ndarray, w_fit: np.ndarray, v_out) -> np.ndarray:
    """Top+side spin mismatch (rad/s); rifle spin is ignored (poorly identified in the fit)."""
    top, side = spin_frame(v_out)
    dw = w_pred - w_fit
    return np.hypot(dw @ top, dw @ side)


def pose_consistency(family: Family, ball_xyz, wrist_xyz, wrist_velocity):
    """Two pose constraints on each family member.

    - The face normal is perpendicular to the racket shaft (wrist -> impact point): |n.r|.
    - Rigid racket: the impact point and the wrist share their velocity along the shaft:
      (V - W).r = 0 (the racket cannot stretch). Units m/s.
    Returns (|n.r|, (V-W).r, implied |omega_perp| rad/s, shaft length m).
    """
    r = np.asarray(ball_xyz, float) - np.asarray(wrist_xyz, float)
    length = float(np.linalg.norm(r))
    r_hat = r / max(length, 1e-9)
    n_dot_r = np.abs(family.normals @ r_hat)
    rel = family.V - np.asarray(wrist_velocity, float)
    stretch = rel @ r_hat
    omega = np.linalg.norm(np.cross(r_hat, rel), axis=1) / max(length, 1e-9)
    return n_dot_r, stretch, omega, length
